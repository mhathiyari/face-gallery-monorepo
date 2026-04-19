# Gallery Portal Status

## Implemented

- `face-gallery publish` command
- portal bundle generation
- representative thumbnail export
- standalone portal Flask app
- event summary and thumbnail APIs
- ONNX-backed guest selfie search
- FAISS + SQLite result aggregation
- guest claim submission
- admin approval and rejection flow
- SMTP integration boundary
- Google Drive sharing integration boundary
- local live verification for:
  - portal startup
  - health/config/event endpoints
  - positive search result
  - claim submission
  - admin approval with manual share URL fallback

## Verified Local APIs

- `GET /api/health`
- `GET /api/config`
- `GET /api/event`
- `GET /api/thumbnails/<person_id>`
- `POST /api/search`
- `POST /api/claims`
- `GET /api/admin/claims`
- `POST /api/admin/claims/<id>/approve`
- `POST /api/admin/claims/<id>/reject`

## Current Constraints

- SMTP is wired but requires real provider credentials to send live mail
- Google Drive sharing is wired but requires real OAuth credentials plus folder mappings
- Admin auth currently uses a single token header, not a full auth system
- Portal UI is still a minimal shell and does not yet expose the full claim/admin workflow in-browser
- Deployment scripts for VPS setup are not yet formalized

## Recommended Next Work

1. Add a documented production deploy path for VPS hosting.
2. Add real Gmail SMTP config and verify live email delivery.
3. Add real Google Drive OAuth credentials and verify auto-sharing on approval.
4. Build the guest claim UI and admin moderation UI into the portal frontend.
5. Replace dev-server deployment with a production WSGI/ASGI setup behind a reverse proxy.
