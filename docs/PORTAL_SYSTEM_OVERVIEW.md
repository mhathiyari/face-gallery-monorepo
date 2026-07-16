# Portal System Overview

## Purpose

This document pulls together the high-level system diagrams and workflow summaries for Face Gallery's local-to-portal architecture.

It is intended to be the fast orientation doc for:

- product planning
- architecture reviews
- future feature ideation
- PM-style analysis by humans or other LLMs

## System Summary

Face Gallery has two major operating environments:

1. the **local machine**
2. the **hosted guest portal**

The local machine remains responsible for:

- photo access
- face detection
- clustering
- sorted output generation
- optional Google Drive upload

The hosted portal remains responsible for:

- thumbnail-level guest experience
- selfie search against the published bundle
- claim handling
- approval workflows
- outbound email
- Google Drive folder sharing

The portal is intentionally designed so that full-resolution event photos do not need to live on the server.

## High-Level Architecture

```text
Local Machine / SSD                           Hosted Portal / VPS                     Google Drive
┌───────────────────────────┐                ┌────────────────────────────┐          ┌──────────────────────────┐
│ Face Gallery local app    │  publish       │ Gallery Portal             │  share   │ Event folder             │
│                           │ ────────────►  │                            │ ───────► │ ├── all_images/          │
│ • source photos           │  bundle        │ • index.faiss              │          │ ├── person_000/          │
│ • sorting + clustering    │                │ • metadata.db              │          │ │   ├── imgA (shortcut)  │
│ • labels + representatives│                │ • thumbnails/              │          │ │   └── imgB (shortcut)  │
│ • optional Drive upload   │                │ • claims.db                │          │ ├── person_001/          │
│ • OAuth credentials       │                │ • portal_config.json       │          │ └── ...                  │
│                           │                │ • SMTP + Drive credentials │          └──────────────────────────┘
└───────────────────────────┘                └────────────────────────────┘
          ▲                                              ▲
          │                                              │
          │ local owner workflow                         │ guest-facing workflow
          │                                              │
          ▼                                              ▼
   Sort / browse / upload                         Search / claim / approve
```

## Local Sharing Workflow

Current Google Drive behavior in the local app:

1. Owner sorts photos locally
2. Owner opens the sharing page
3. Face Gallery uploads each unique image once into `all_images`
4. Face Gallery creates one Drive folder per person
5. Face Gallery creates shortcuts in person folders
6. Face Gallery stores resulting links in `shares.json`

Important implication:

- seeing `all_images` populate first is expected
- per-person shortcuts are created after the unique image upload phase

## Publish Workflow

The publish step converts a local sorted collection into a lightweight portal bundle.

```text
sorted collection
├── person_###/
├── labels.json
└── collections/image_sorter/
    ├── index.faiss
    └── metadata.db

          │
          ▼

face-gallery publish

          │
          ▼

bundle/
├── index.faiss
├── metadata.db
├── labels.json
├── portal_config.json
└── thumbnails/
```

This keeps the hosted environment small and avoids deploying the original photo library.

## Guest Search And Claim Workflow

```text
Guest selfie upload
        │
        ▼
Portal face detection + embedding
        │
        ▼
FAISS search against published bundle
        │
        ▼
Match aggregated by person / cluster
        │
        ▼
Guest submits claim
        │
        ▼
Owner reviews claim
        │
        ├── reject ──► rejection email
        │
        └── approve ─► Drive folder shared ─► approval email
```

## Integration Points

These are the most important system boundaries:

```text
Local sort output ──produces──► published bundle
published bundle ──consumed by──► hosted portal
local Drive upload ──produces──► Drive folder/share structure
portal approval flow ──depends on──► Drive folder mapping
portal approval flow ──triggers──► SMTP delivery
```

## Current Working Model

Today, the most practical end-to-end workflow is:

1. Keep event photos local or mirrored to an SSD
2. Run Face Gallery locally
3. Upload the organized result to Google Drive from the local app
4. Publish a lightweight bundle for the portal
5. Deploy the bundle and portal to a VPS
6. Use the portal for guest search and claim handling
7. Deliver actual photos through Drive sharing, not portal-hosted originals

## Product Constraints

These constraints matter when brainstorming new features:

- local-first sorting should remain intact
- raw event photos should not be required on the portal server
- Drive currently acts as the delivery backend
- current local sorted folders are symlink-based
- current cloud-native batch-download/delete processing is not implemented

## High-Leverage Future Ideas

These are strong candidates for product/UX simplification:

- Drive setup wizard with API/project validation before first upload
- explicit `Test Google Drive` flow before full upload
- built-in explanation of the `all_images` then shortcuts upload sequence
- safer handling of multi-account Google Cloud confusion
- clearer portal config/folder-mapping sync after local upload
- better transition from local upload to published portal bundle

## Related Docs

- [GOOGLE_DRIVE_SETUP.md](./GOOGLE_DRIVE_SETUP.md)
- [AUTH_MODEL.md](./AUTH_MODEL.md)
- [GALLERY_PORTAL_ARCHITECTURE.md](./GALLERY_PORTAL_ARCHITECTURE.md)
- [GALLERY_PORTAL_STATUS.md](./GALLERY_PORTAL_STATUS.md)
