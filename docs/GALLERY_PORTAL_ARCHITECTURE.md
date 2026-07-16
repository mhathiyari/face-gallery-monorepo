# Gallery Portal Architecture

## Purpose

Face Gallery now has two layers:

1. The **local sorting layer** that detects faces, clusters them, and writes per-person folders.
2. The **public portal layer** that can be deployed separately and only exposes the minimum data required for guest search and claim handling.

The portal is designed so that full-resolution event photos do **not** need to live on the portal server.

For the credential and deployment split between the local machine and the hosted portal, see [AUTH_MODEL.md](./AUTH_MODEL.md).
For a shorter high-level system diagram and workflow summary, see [PORTAL_SYSTEM_OVERVIEW.md](./PORTAL_SYSTEM_OVERVIEW.md).

## Current Architecture

### Local Sorting Layer

The local application still owns:

- photo ingestion
- face detection and clustering
- person folder generation
- representative face selection
- local owner browsing and editing

The local sorted output contains:

- `person_###/` folders
- `.representative.json` files
- `collections/image_sorter/index.faiss`
- `collections/image_sorter/metadata.db`
- `labels.json`

### Publish Layer

The new CLI command:

```bash
face-gallery publish <sorted_folder> <bundle_output> --event-name "..." [--event-date YYYY-MM-DD]
```

creates a **portal bundle** with:

- `index.faiss`
- `metadata.db`
- `labels.json`
- `portal_config.json`
- `thumbnails/person_###.webp`

Representative thumbnails are generated from `.representative.json` and cropped from the original source image with padding.

### Portal Layer

The standalone portal lives under `portal/` and is intentionally separate from the existing local frontend.

Key components:

- `portal/app.py`
  Guest APIs, admin APIs, and app bootstrap
- `portal/search.py`
  Portal search engine backed by ONNX face inference, FAISS, and metadata lookup
- `portal/models.py`
  Claim persistence in `claims.db`
- `portal/email_service.py`
  SMTP integration boundary
- `portal/drive_sharing.py`
  Google Drive sharing integration boundary
- `portal/static/`
  Guest-facing shell

## Search Flow

The guest selfie search path is now:

1. Guest uploads image to `POST /api/search`
2. Portal runs local ONNX-based face detection and recognition
3. Query embedding is searched against the published `index.faiss`
4. Hits are mapped back to faces in `metadata.db`
5. Hits are aggregated by `cluster_id`
6. Portal returns ranked `person_###` matches and representative thumbnails

The default portal inference path uses the locally downloaded InsightFace `buffalo_l` model pack from:

- `portal/models/buffalo_l/det_10g.onnx`
- `portal/models/buffalo_l/w600k_r50.onnx`

## Claim Flow

### Guest side

- `POST /api/claims`

Guests submit:

- `person_id`
- `name`
- `email`
- optional `message`

Claims are stored in `bundle/claims.db`.

### Admin side

- `GET /api/admin/claims`
- `POST /api/admin/claims/<id>/approve`
- `POST /api/admin/claims/<id>/reject`

Admin access is currently protected by `FACE_GALLERY_PORTAL_ADMIN_TOKEN`.

## Email and Drive Handoff

The approval flow now supports:

- owner notification email on claim submission
- guest approval email
- guest rejection email
- automatic Google Drive folder sharing when a Drive folder mapping exists
- manual `share_url` fallback when Drive is not configured

Configuration is driven from `portal_config.json`.

## Config Shape

Representative portal config fields:

```json
{
  "event_name": "Family Reunion 2026",
  "event_date": "2026-04-12",
  "collection_id": "image_sorter",
  "admin_email": "owner@example.com",
  "drive": {
    "credentials_path": "./credentials.json",
    "token_path": "./token.json",
    "folder_mapping": {
      "person_000": "google_drive_folder_id"
    }
  },
  "smtp": {
    "host": "smtp.gmail.com",
    "port": 587,
    "username": "yourgmail@gmail.com",
    "password": "gmail-app-password",
    "from_address": "Face Gallery <yourgmail@gmail.com>",
    "use_tls": true
  }
}
```

## Security Boundary

The portal is intentionally limited to:

- published FAISS index
- published metadata database
- representative thumbnails
- claims database
- ONNX model files
- optional SMTP and Drive credentials

It should not require raw event photos to be present.

## Deployment Direction

Target deployment model:

1. Local machine performs sort and publish
2. Bundle is copied to VPS
3. Portal serves guest search and claims
4. Approved guests receive Drive access instead of direct photo hosting

This keeps the public deployment lightweight and reduces privacy exposure.
