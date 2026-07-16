# Session Handoff

## Current State

As of April 21, 2026, the hosted portal is no longer in "basic VPS setup" state. It is live and functionally usable on the public VM IP:

```text
http://34.169.91.30/
```

The active event currently deployed is:

- `Sath Payari Ghat`
- event date shown in portal: `2025-10-12`

The public portal now supports:

- guest photo upload
- guest face search
- fallback manual gallery selection when search fails or finds no confident match
- claim submission in-browser
- admin claim review in-browser
- pending / approved / rejected / all claim filters
- thumbnail preview in admin approval cards
- approval / rejection from the website itself

## What Was Done

### VPS / app runtime

- VM is running on Google Compute Engine
- SSH alias in local `~/.ssh/config`:

```text
face-gallery-portal.us-west1-b.face-search-viewer-493817
```

- VM public IP:

```text
34.169.91.30
```

- systemd service is in use:

```text
face-gallery-portal
```

- nginx is proxying public port `80` to gunicorn on `127.0.0.1:5060`

### Real bundle deployment

A real event bundle was built and deployed, not the earlier stub config.

Source sorted folder used locally:

```text
/Users/mustafahathiyari/Downloads/Sath_payari_ghat_sorted002
```

Important note:

- that sorted folder was missing `index.faiss`
- the FAISS index was rebuilt locally from `metadata.db`
- then `face-gallery publish ...` was used to generate the portal bundle

Deployed VPS bundle path:

```text
/opt/face-gallery/bundle
```

Bundle contents on VPS include:

- `index.faiss`
- `metadata.db`
- `labels.json`
- `portal_config.json`
- `thumbnails/`
- `claims.db`
- `credentials.json`
- `token.json`

### SMTP / Drive wiring

The deployed `portal_config.json` was updated with:

- Gmail SMTP config from local `config/portal.local.json`
- Drive folder mappings derived from:

```text
/Users/mustafahathiyari/Downloads/Sath_payari_ghat_sorted002/shares.json
```

- absolute bundle-local credential paths:
  - `/opt/face-gallery/bundle/credentials.json`
  - `/opt/face-gallery/bundle/token.json`

### Search model install

The live search endpoint initially failed because the VPS did not have the InsightFace ONNX model pack in the repo path the portal expected.

This was fixed by placing the `buffalo_l` model files under:

```text
/opt/face-gallery/face-gallery-monorepo/portal/models/buffalo_l
```

After that, live `/api/search` succeeded publicly.

## Live Verification Already Completed

Public / live checks that already passed:

- homepage loads from `http://34.169.91.30/`
- `GET /api/health`
- `GET /api/config`
- `GET /api/event`
- public `POST /api/search`
- public `POST /api/claims`
- admin `GET /api/admin/claims`
- admin approve flow
- admin reject flow
- Gmail-backed email path during approval testing
- Google Drive auto-share path during approval testing

There are live test claims in the deployed `claims.db` from smoke testing.

## Frontend State

The original portal frontend was only a placeholder shell. That is no longer true locally.

Local uncommitted frontend changes now implement:

- upload form
- search button
- match cards
- manual full-gallery fallback
- claim submission form
- admin token form
- admin claim moderation UI
- admin status filters
- admin thumbnail previews

Files changed locally:

- [portal/static/index.html](/Users/mustafahathiyari/gitworkspace/face-gallery-monorepo/portal/static/index.html)
- [portal/static/portal.js](/Users/mustafahathiyari/gitworkspace/face-gallery-monorepo/portal/static/portal.js)
- [portal/static/portal.css](/Users/mustafahathiyari/gitworkspace/face-gallery-monorepo/portal/static/portal.css)

These same static files were copied to the VPS, so the public site is already using them.

## Security / Ops Notes

### Admin token

- the admin token is provided via VPS environment variable `FACE_GALLERY_PORTAL_ADMIN_TOKEN`
- it is not currently found in the local repo config files
- it has been exposed in interactive testing/chat and should be rotated before broader usage

### Transport security

The portal is still served over plain HTTP on the IP address:

```text
http://34.169.91.30/
```

This is the main remaining deployment gap.

## Open Decision: HTTPS Strategy

The user has **not chosen a domain/subdomain yet**.

The current decision under discussion is:

1. keep the current VPS-hosted app and add HTTPS directly
2. introduce a Vercel-hosted lightweight frontend in front of the VPS
3. wait for a real domain/subdomain and do standard nginx + Let's Encrypt

### Recommendation

Current recommendation is:

- do **not** add Vercel right now
- keep the portal frontend on the VPS
- add HTTPS directly on the current deployment
- ideally move to a real domain/subdomain when the name is chosen

Reasoning:

- the current frontend is not a clean separate SPA or Next.js product
- it is tightly coupled to same-origin portal APIs
- adding Vercel now would add cross-origin and proxy complexity without solving the core deployment problem

### Short-term HTTPS option

Because the app is currently live only on an IP, one short-term option is:

- use an IP-address TLS certificate for `34.169.91.30`

This is viable now, but it is not the ideal long-term route. A normal domain/subdomain is cleaner.

## Recommended Next Steps

### If the goal is "usable now"

1. add HTTPS directly to the current live endpoint
2. rotate the admin token
3. optionally clear smoke-test claims from `claims.db`

### If the goal is "production-ish"

1. pick a domain or subdomain
2. point DNS at `34.169.91.30`
3. update nginx `server_name`
4. issue Let's Encrypt certificate
5. force `http -> https`
6. rotate admin token

## Useful Paths

Local repo:

```text
/Users/mustafahathiyari/gitworkspace/face-gallery-monorepo
```

VM paths:

```text
/opt/face-gallery
/opt/face-gallery/face-gallery-monorepo
/opt/face-gallery/bundle
/opt/face-gallery/run/portal.env
/etc/nginx/sites-available/face-gallery-portal
```

## Useful Commands

SSH to VM:

```bash
ssh face-gallery-portal.us-west1-b.face-search-viewer-493817
```

Restart portal:

```bash
ssh face-gallery-portal.us-west1-b.face-search-viewer-493817 sudo systemctl restart face-gallery-portal
```

Check live health from VM:

```bash
ssh face-gallery-portal.us-west1-b.face-search-viewer-493817 curl -s http://127.0.0.1:5060/api/health
```

Check public event endpoint:

```bash
curl -s http://34.169.91.30/api/event
```

## For Another LLM

Do **not** spend time on:

- basic VPS setup
- bundle publishing architecture
- whether the portal concept works

Those parts are already validated.

The live decision point is:

- how to finish HTTPS/domain hardening cleanly
- whether to stay single-origin on the VPS or add extra hosting layers

The recommended answer is still:

- stay single-origin on the VPS
- add HTTPS
- choose a real domain when available
