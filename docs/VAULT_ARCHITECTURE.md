# Vault Architecture

## Purpose

This document describes the encrypted vault system for Face Gallery's hosted portal. It is intended as both a design spec and an implementation guide for an LLM or developer picking up this work.

## Problem

Face Gallery has a platform operator (the person running the server) and event owners (the people whose photos and Drive accounts are involved). The operator hosts the search/claim portal, but should not have access to the owner's Google Drive credentials or folder structure.

Today, Drive folder mappings and OAuth tokens sit in `portal_config.json` as plain text on the server. Any operator with SSH access can read them.

## Solution

Encrypt the owner's Drive secrets into a vault file (`vault.enc`) using a password only the owner knows. The vault is stored in the bundle alongside the FAISS index and thumbnails. The operator can deploy it but cannot open it. When the owner visits the admin page and enters their vault password, the portal decrypts the vault in memory and can perform Drive sharing on the owner's behalf.

## What goes in the vault

The vault is a single encrypted blob containing:

```json
{
  "folder_mapping": {
    "person_000": "google_drive_folder_id_abc",
    "person_001": "google_drive_folder_id_def"
  },
  "drive_token": {
    "token": "ya29.xxx",
    "refresh_token": "1//xxx",
    "token_uri": "https://oauth2.googleapis.com/token",
    "client_id": "...",
    "client_secret": "...",
    "scopes": ["https://www.googleapis.com/auth/drive.file"]
  }
}
```

- `folder_mapping` comes from the owner's local `shares.json`, produced during the existing Drive upload workflow.
- `drive_token` comes from the owner's local `token.json` and `credentials.json`, produced during the existing OAuth flow.

These are the only secrets that need protection. Everything else in the bundle (FAISS index, metadata.db, thumbnails, labels) is non-sensitive.

## What stays outside the vault

`portal_config.json` continues to hold non-sensitive config:

```json
{
  "event_name": "Family Reunion 2026",
  "event_date": "2026-04-12",
  "collection_id": "image_sorter",
  "admin_email": "owner@example.com",
  "smtp": {
    "host": "smtp.gmail.com",
    "port": 587,
    "username": "platform-mailer@gmail.com",
    "password": "app-password",
    "from_address": "Face Gallery <platform-mailer@gmail.com>",
    "use_tls": true
  }
}
```

Note: SMTP credentials belong to the **platform operator**, not the event owner. The operator controls outbound email. The `admin_email` field is the owner's email address where claim notifications are sent.

The `drive` block that currently lives in `portal_config.json` moves entirely into the vault. `portal_config.json` should no longer contain any `drive` key when the vault is in use.

## Encryption scheme

### Key derivation

Use scrypt (or PBKDF2 with high iteration count) to derive a 32-byte key from:

- the owner's plaintext password
- a random 16-byte salt (generated once at vault creation, stored alongside the ciphertext)

scrypt is preferred because it is memory-hard and resistant to GPU brute-force. Python's `cryptography` library provides `Scrypt` in `cryptography.hazmat.primitives.kdf.scrypt`.

### Encryption

Use Fernet from Python's `cryptography` library. Fernet uses AES-128-CBC with HMAC-SHA256 for authenticated encryption. It is a high-level recipe that is hard to misuse.

The flow:

1. Generate a random 16-byte salt
2. Derive a 32-byte key from password + salt using scrypt
3. Base64-encode the first 32 bytes of the derived key to produce a Fernet key
4. Encrypt the JSON plaintext with Fernet
5. Write salt + Fernet ciphertext to `vault.enc`

### File format for vault.enc

```
[16 bytes salt][rest is Fernet token bytes]
```

Or, for simplicity, store as JSON:

```json
{
  "salt": "<base64-encoded 16-byte salt>",
  "ciphertext": "<Fernet token string>"
}
```

The JSON format is easier to debug and parse. Either approach works. Pick one and document it in code.

### Decryption

1. Read salt and ciphertext from `vault.enc`
2. Derive the key from password + salt using the same scrypt parameters
3. Decrypt with Fernet
4. Parse the resulting JSON
5. If decryption fails (wrong password), Fernet raises `InvalidToken`

### Wrong password handling

Fernet's authenticated encryption means a wrong password produces `cryptography.fernet.InvalidToken`, not garbage output. The portal should catch this and return a clear error: "Wrong vault password."

## Trust model

This design is **encrypted at rest with server-side decryption**. It is not zero-knowledge.

What it protects against:

- The operator browsing files on disk
- Backups or snapshots leaking Drive credentials
- Server compromise when no admin session is active
- Unauthorized access from other users on the server

What it does not protect against:

- A malicious operator who modifies the server code to log the password
- Server compromise during an active admin session (decrypted secrets are in memory)
- The operator intercepting the password in transit (they control the TLS termination)

This trust model is appropriate for good-faith hosting where the operator wants to establish a clear privacy boundary. It is comparable to how Ansible Vault or SOPS protect secrets in deployment pipelines. For true zero-knowledge, decryption would need to move to the browser using Web Crypto API, which is out of scope for this iteration.

## Implementation plan

### New module: portal/vault.py

This module provides three functions:

```python
def create_vault(plaintext_dict: dict, password: str) -> bytes:
    """Encrypt a dict into vault bytes (salt + ciphertext)."""

def open_vault(vault_bytes: bytes, password: str) -> dict:
    """Decrypt vault bytes with the password. Raises on wrong password."""

def load_vault_file(vault_path: Path, password: str) -> dict:
    """Read vault.enc from disk and decrypt it."""
```

Dependencies: `cryptography` (already commonly available; add to portal requirements if not present).

### Changes to the publish CLI

The `face-gallery publish` command currently produces:

```
bundle/
├── index.faiss
├── metadata.db
├── labels.json
├── portal_config.json
└── thumbnails/
```

Add an optional `--vault` flag:

```bash
face-gallery publish <sorted_folder> <bundle_output> \
  --event-name "Family Reunion 2026" \
  --vault
```

When `--vault` is passed, the publish step:

1. Reads `shares.json` from the sorted folder to get folder_mapping
2. Reads `token.json` and `credentials.json` from the local config to get Drive token material
3. Prompts the owner for a vault password (interactive, not echoed)
4. Calls `create_vault()` with the combined Drive secrets
5. Writes `vault.enc` to the bundle output
6. Omits the `drive` block from `portal_config.json`

If `--vault` is not passed, the current behavior is preserved (Drive config goes into portal_config.json as plaintext). This keeps backwards compatibility for self-hosted users who are their own operator.

### Changes to portal/app.py

#### New state: vault session

Add a server-side session mechanism to hold the decrypted vault contents. Use Flask's built-in `session` with a secret key, or a simple in-memory dict keyed by a session token.

The decrypted vault should be held in memory with a TTL (default 30 minutes). After the TTL expires, the vault is cleared and the owner must re-enter the password.

#### New route: POST /api/admin/vault/unlock

```
POST /api/admin/vault/unlock
Headers: X-Admin-Token: <admin-token>
Body: { "vault_password": "owner-chosen-password" }

Success: 200 { "status": "unlocked", "expires_in": 1800 }
Failure: 401 { "error": "Wrong vault password" }
```

This route:

1. Validates the admin token (existing mechanism)
2. Reads `vault.enc` from the bundle directory
3. Calls `open_vault()` with the provided password
4. Stores the decrypted dict in the session with a 30-minute TTL
5. Returns success

If `vault.enc` does not exist in the bundle, return 404 with a message indicating the event was not published with vault encryption.

#### Changes to the approve route

The existing `POST /api/admin/claims/<id>/approve` route currently reads Drive config from `portal_config.json`. Change it to:

1. Check if a decrypted vault session exists and is not expired
2. If yes, build the `GoogleDriveSharingService` from the vault contents
3. If no, and `vault.enc` exists, return 403 with `"error": "Vault is locked. Enter the vault password first."`
4. If no vault.enc exists, fall back to current behavior (read Drive config from portal_config.json, or use NullDriveSharingService)

This preserves backwards compatibility: bundles without a vault work exactly as before.

#### Vault session cleanup

Use a simple approach: store the decrypted vault dict and an expiry timestamp in a module-level dict (or Flask `g` / session). On each admin request, check if the vault session has expired and clear it if so. Do not persist the decrypted vault to disk under any circumstances.

### Changes to the admin frontend

The admin page needs a new step before approve/reject becomes available:

1. Owner enters admin token (existing)
2. Claims load (existing)
3. If vault.enc exists, show a "Unlock vault" password field
4. Owner enters vault password, hits Unlock
5. On success, approve/reject buttons become active
6. Show a "Vault unlocked — expires in N minutes" indicator
7. When the session expires, grey out approve/reject and prompt for password again

If no vault.enc exists (self-hosted mode), skip steps 3-7 entirely. The admin flow works as it does today.

### Changes to portal_config.json detection

Add a helper in `config.py`:

```python
@property
def has_vault(self) -> bool:
    return (self.bundle_dir / "vault.enc").is_file()
```

Expose this in the `/api/config` and `/api/health` responses so the frontend knows whether to show the vault unlock UI.

## File layout after implementation

```
portal/
├── app.py              (modified: vault session, unlock route, approve uses vault)
├── config.py           (modified: has_vault property)
├── drive_sharing.py    (unchanged)
├── email_service.py    (unchanged)
├── models.py           (unchanged)
├── search.py           (unchanged)
├── vault.py            (new: create_vault, open_vault, load_vault_file)
└── static/
    ├── index.html      (modified or new admin.html: vault unlock UI)
    ├── portal.js       (modified: vault unlock flow)
    └── portal.css      (minor additions for vault UI)
```

## Bundle layout with vault

```
bundle/
├── index.faiss
├── metadata.db
├── labels.json
├── portal_config.json    (no drive block)
├── vault.enc             (encrypted Drive secrets)
├── claims.db
└── thumbnails/
    ├── person_000.webp
    ├── person_001.webp
    └── ...
```

## End-to-end workflow

### Owner (local machine)

1. Sort photos with Face Gallery
2. Upload sorted gallery to Google Drive (existing flow, creates shares.json)
3. Run `face-gallery publish --vault`, enter a vault password
4. Send the resulting bundle to the platform operator

### Operator (server)

5. Drop the bundle into the portal's bundle directory
6. Start/restart the portal
7. Confirm the portal loads (search works, claims work, vault shows as locked)

### Guest

8. Visit the portal
9. Upload a selfie, get matches
10. Submit a claim with name + email

### Owner (approval)

11. Receive claim notification email
12. Visit the admin page, enter admin token
13. Enter vault password to unlock
14. Approve or reject claims (Drive sharing happens automatically on approve)
15. Vault auto-locks after 30 minutes of inactivity

## Edge cases to handle

### vault.enc missing but portal_config.json has drive block

Backwards-compatible self-hosted mode. No vault UI shown. Drive sharing uses portal_config.json directly. No behavior change from current system.

### vault.enc present but owner enters wrong password

`open_vault` raises `InvalidToken`. Return a clear error. Do not store anything in the session. Let the owner retry.

### Drive token inside vault has expired

Google OAuth refresh tokens can expire after extended inactivity (typically 6 months). If the Drive API call fails with an auth error during approval, surface the error clearly: "Drive token has expired. Please re-publish the bundle with a fresh token from your local machine." The owner would need to re-auth locally, re-run publish with --vault, and send the updated bundle.

### Owner wants to change vault password

Re-run `face-gallery publish --vault` locally with a new password. Send the updated bundle. The old vault.enc is replaced. No migration needed.

### Multiple concurrent admin sessions

If two people know the admin token and vault password (unlikely for single-event, but possible), the in-memory vault state should be shared. Use a module-level store rather than per-request state. The TTL resets on each admin action.

## Dependencies

- `cryptography` Python package (for Fernet + scrypt)
- No new frontend dependencies
- No database schema changes

## What this does NOT cover

- Multi-event / multi-tenant routing (separate initiative, see PM_INPUTS.md item 7)
- True zero-knowledge with browser-side decryption (future v2 if needed)
- Automated vault re-encryption on token refresh
- Guest-facing changes (the vault is invisible to guests)
