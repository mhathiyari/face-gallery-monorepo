# Auth Model

## Purpose

This document defines the authentication split between:

1. the **local machine** that performs face sorting and optional Google Drive upload
2. the **hosted portal/VPS** that serves thumbnails, processes claims, sends email, and shares Drive folders

The key design rule is:

- **raw photos and heavy processing stay local**
- **the portal only gets the minimum credentials needed for guest-facing workflows**

## Two Separate Auth Contexts

### 1. Local Sorting + Upload Context

This is the laptop or workstation running Face Gallery against local files or an SSD-mounted photo library.

Responsibilities:

- read local photo files
- run face detection and clustering
- generate sorted output
- optionally upload sorted results to Google Drive

Credentials used here:

- **Google Drive OAuth desktop client** (`credentials.json`)
- **Google Drive user token** (`token.json`)

Why a Desktop OAuth client is correct here:

- the app is run by a real user on their own machine
- the user signs in interactively in a browser
- the app needs access to that user's Drive for upload operations

This is the current repo behavior for Drive upload.

### 2. Hosted Portal / VPS Context

This is the future deployed service that exposes search, claims, and approval flows for guests.

Responsibilities:

- serve thumbnails and claim UI
- process claim approvals/rejections
- send transactional email
- update Google Drive folder permissions for approved guests

Credentials used here:

- **SMTP credentials** for outbound email
- **Google Drive token with refresh capability** for folder sharing
- **admin token / portal auth secret** for owner-only actions

Important:

- the portal should **not** need access to the full photo library
- the portal should **not** run the raw sorting pipeline
- the portal should usually share already-created Drive folders rather than upload full-resolution photos itself

## Current Repo State

Today, the repo already supports the local auth model:

- local sorting
- local Drive upload
- local OAuth browser flow that writes `token.json`

The portal auth model is only partially implemented/documented:

- SMTP config shape is defined
- Drive sharing model is defined
- full hosted portal deployment is still being built out

## Credential Inventory

### Local machine

Files/secrets:

- `config/config.json`
- `config/portal.local.json`
- `credentials.json`
- `token.json`

Recommended usage:

- keep Google Drive upload credentials local to the machine that performs upload
- keep SMTP credentials local for testing only unless the local app truly needs to send mail

### VPS / portal

Files/secrets:

- `portal_config.json`
- `token.json` or equivalent Drive refresh token material
- SMTP secret
- admin auth secret/token

Recommended usage:

- store these as deployment secrets, not in git
- scope Drive access to sharing operations where possible
- avoid placing raw photo directories on the VPS

## Which Google Account Should Be Used

### Short-term / testing

Using a single dedicated Gmail account for both:

- SMTP sending
- Google Drive upload / sharing

is acceptable and simplifies setup.

This is the easiest path while the product is still evolving.

### Longer-term / production

Prefer separating responsibilities:

- **mailer account** for SMTP / notifications
- **owner content account** or dedicated service account strategy for Drive ownership/sharing

Reasons:

- easier credential rotation
- less blast radius if one secret leaks
- clearer ownership of uploaded event photos

If only one account is used in production, it should still be a dedicated operational account, not a personal mailbox.

## Recommended Flow By Environment

### Local laptop flow

1. User runs sorting against local files or SSD-mounted files
2. User optionally uploads organized folders to Google Drive
3. OAuth is completed locally using Desktop App credentials
4. `token.json` remains on the local machine

### VPS portal flow

1. Local machine publishes a portal bundle
2. Bundle is deployed to VPS
3. VPS sends claim emails over SMTP
4. VPS updates Drive permissions for approved claimants
5. VPS never needs the original raw photos

## Why The Local Flow And VPS Flow Should Stay Separate

If the same auth model is reused everywhere, the portal becomes over-privileged.

That creates avoidable risk:

- VPS compromise could expose full photo-access capability
- deployment complexity increases
- the portal would depend on unnecessary local-machine behaviors

Keeping the auth models separate preserves the local-first design and limits what the public deployment can do.

## Practical Recommendations

- Use **Desktop OAuth** for the current local upload workflow
- Keep using the dedicated Gmail test account for both SMTP and Drive while testing
- Store secrets in local-only config such as `config/portal.local.json`
- When the portal is deployed, move SMTP and portal Drive credentials into VPS-managed secrets
- Do not redesign local sorting around the hosted portal

## Related Docs

- [GALLERY_PORTAL_ARCHITECTURE.md](./GALLERY_PORTAL_ARCHITECTURE.md)
