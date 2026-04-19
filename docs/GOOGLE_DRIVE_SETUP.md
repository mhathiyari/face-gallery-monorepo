# Google Drive Setup

## Purpose

This guide documents the current Google Drive setup flow for Face Gallery's sharing feature.

Today, the setup is functional but not lightweight. It requires:

- a Google account for testing or operations
- Google Cloud project setup
- OAuth client creation
- one-time local browser authorization

This doc captures the exact flow so future users can get through it reliably.

## What This Enables

Once configured, the current local app can:

- upload a sorted gallery to Google Drive
- upload each unique image once into an `all_images` folder
- create per-person folders
- create Drive shortcuts in those per-person folders
- save the resulting share links locally

This is the current sharing model implemented by the local Flask app.

## Prerequisites

Before starting:

- you have a sorted collection in Face Gallery
- you have a dedicated Google account for testing or operations
- you can run the local app at `http://localhost:5050`

Recommended:

- use a dedicated Gmail account rather than a personal mailbox
- keep `credentials.json` and `token.json` out of version control

## Files Used By This Flow

- `credentials.json`
  OAuth client downloaded from Google Cloud
- `token.json`
  created after the first successful local OAuth login
- `config/config.json`
  enables Drive integration and points to the credential files

## Step 1: Create a Gmail Account for Testing

Use a dedicated Gmail account for:

- Google Drive upload testing
- SMTP testing
- future portal experimentation

This avoids mixing personal Drive content and app credentials.

## Step 2: Enable 2-Step Verification

This is mainly needed if you also want Gmail SMTP app passwords.

In the Google account:

- open `Google Account` -> `Security`
- enable `2-Step Verification`

## Step 3: Create a Gmail App Password for SMTP

This is optional for Drive upload, but useful if you also want email testing.

In the same Google account:

- go to `Security`
- open `App passwords`
- create one for Face Gallery

Store it in a local-only config file such as:

- `config/portal.local.json`

Do not commit it to git.

## Step 4: Create a Google Cloud Project

In Google Cloud Console:

- create or select a project

Important:

- make sure the same project will be used for both the Drive API and the OAuth client

If multiple Google accounts are logged in, double-check the project owner/account context before continuing.

## Step 5: Enable the Google Drive API

In that same project:

- open `APIs & Services` -> `Library`
- search for `Google Drive API`
- click `Enable`

Important:

- if the API is enabled in the wrong project, OAuth can succeed but upload will still fail with a `403 accessNotConfigured`

## Step 6: Configure the OAuth Consent Screen

In the same Google Cloud project:

- open `Google Auth Platform` or `APIs & Services` -> `OAuth consent screen`
- create an app
- user type: `External`
- app name: something like `Face Gallery Test`
- use your test Gmail as support/developer contact email

Leave the app in `Testing` mode.

Do not publish it for this local workflow.

## Step 7: Add Yourself as a Test User

While the app is in `Testing`:

- add your Gmail test account under `Test users`

This is required for local authorization to succeed.

## Step 8: Create an OAuth Client ID for a Desktop App

Still in the same project:

- open `Clients` or `Credentials`
- click `Create client`
- choose `Desktop app`
- name it something like `Face Gallery Local Upload`
- create it
- download the client JSON

## Step 9: Save the OAuth Client as `credentials.json`

Put the downloaded JSON at the repo root:

- `credentials.json`

Current config assumes this path by default.

## Step 10: Enable Drive in App Config

Update `config/config.json`:

```json
{
  "drive": {
    "enabled": true,
    "credentials_path": "./credentials.json",
    "token_path": "./token.json"
  }
}
```

## Step 11: Start the Local App

From the repo root:

```bash
python frontend/app.py
```

Then open:

- `http://127.0.0.1:5050`

## Step 12: Add or Select a Sorted Collection

Before sharing, the app needs an active sorted collection.

That collection should contain:

- `person_###/` folders
- `collections/image_sorter/metadata.db`
- `collections/image_sorter/index.faiss`

## Step 13: Trigger the First Drive Upload

Go to the sharing page in the app and use one of:

- `Upload gallery (one link)`
- `Upload people (links per person)`

For the current per-person sharing workflow, `Upload people` is usually the more useful test.

## Step 14: Complete the OAuth Browser Flow

On first run:

- the app opens a browser for Google OAuth
- sign in with the Gmail test account
- approve access
- the app writes `token.json`

If your system opens the wrong browser:

- you can copy the full OAuth URL into another browser
- the local app must still be running
- the Google redirect must still come back to the localhost callback URL shown in the auth URL

After a successful redirect, `token.json` should appear in the repo root.

## Step 15: Verify Upload Completion

Expected behavior:

1. Face Gallery creates a root folder in Google Drive
2. It creates `all_images`
3. It uploads each unique image into `all_images`
4. It creates per-person folders
5. It creates shortcuts inside each person folder
6. It saves the resulting links in `shares.json`

So if you see files first appearing in `all_images`, that is expected.

The per-person shortcuts come after the unique image uploads complete.

## Files Created During Successful Setup

After a successful auth/upload flow, you should have:

- `credentials.json`
- `token.json`
- collection-level `shares.json`

## Common Failure Modes

### OAuth succeeds, upload fails with Drive `403 accessNotConfigured`

Cause:

- Google Drive API was not enabled in the same Cloud project as the OAuth client

Fix:

- enable Drive API in the correct project
- wait a few minutes for propagation
- retry upload

### Wrong Google account is used during setup

Cause:

- multiple Google accounts logged into the browser/console

Fix:

- confirm the project owner/account in Google Cloud
- confirm the OAuth test user account
- confirm the account chosen during the browser auth flow

### Browser opens in Safari but you want Chrome

Cause:

- local system default browser behavior

Fix:

- copy the full OAuth URL into Chrome
- do not restart the app mid-flow
- let Google redirect back to the localhost callback URL

### `token.json` is missing after auth

Cause:

- redirect flow did not complete
- auth was interrupted
- wrong localhost callback step was used

Fix:

- restart the upload flow
- finish the login/consent in one pass
- verify the browser reaches the localhost callback

## Current Friction Points

The setup works, but it is still rough:

- too many manual Google Cloud steps
- easy to enable the API in the wrong project
- browser/account confusion is common
- no built-in “test Drive connection” flow before full upload
- limited error guidance in the UI

## Follow-Up To-Do

We should simplify this later. Good candidates:

- add a dedicated `Test Google Drive` button before the full upload starts
- detect missing/disabled Drive API and surface a cleaner UI error
- surface the active Google Cloud project/client details in logs or UI
- add a one-page setup wizard for `credentials.json`, `token.json`, and Drive enablement
- allow explicit browser selection or show the OAuth URL in the UI
- document the expected `all_images` -> shortcuts upload sequence in the app itself

## Related Docs

- [AUTH_MODEL.md](./AUTH_MODEL.md)
- [GALLERY_PORTAL_ARCHITECTURE.md](./GALLERY_PORTAL_ARCHITECTURE.md)
