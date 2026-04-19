# Face Gallery — Product Brief

> Use this document with Claude to brainstorm product improvements, prioritize features, and plan the next phase of development.

---

## What Is Face Gallery?

Face Gallery is a **privacy-first, self-hosted photo organizer** that uses face recognition to automatically sort photos by the people in them. Everything runs locally — no cloud, no telemetry, no data leaves the user's machine.

**Tagline:** Sort your photos by the people in them — entirely on your own machine.

**Current version:** 0.1.0 (Alpha)
**License:** MIT
**Repo:** https://github.com/mhathiyari/face-gallery-monorepo

---

## Target Users

- **Privacy-conscious families** who want Google Photos-style organization without the cloud
- **Photographers** organizing event/portrait shoots
- **Tech-savvy home server users** (Synology, Raspberry Pi, etc.)
- Anyone with large photo collections (trips, gatherings) who wants per-person folders

---

## Core Capabilities (What Works Today)

### 1. Face Detection & Clustering
- Uses InsightFace (ArcFace) for state-of-the-art face embeddings (512-dim vectors)
- DBSCAN clustering groups faces by identity automatically
- Configurable parameters: `eps` (strictness, 0.3–0.8), `min_samples` (minimum faces per cluster)
- Representative photo auto-selected per person (frontal, high-confidence)
- Hardware: CUDA GPU (800–1200 faces/sec), Apple MPS (200–400), CPU fallback (50–100)

### 2. Photo Sorting Pipeline
- Point at a folder of photos → get per-person output folders
- Uses symlinks (not copies) to save disk space
- Handles duplicates via file hashing and perceptual hashing
- Available via CLI (`face-gallery sort`) or web UI
- Async job execution with live log streaming in the UI

### 3. Web UI (Flask + Vanilla JS)
- **People view:** Grid of person cards with face thumbnails, click to expand
- **Person detail drawer:** All photos of one person, toggle cropped face vs. full image
- **Collections:** Add/remove photo collections, set active collection
- **Search by photo:** Upload an image, find matching people across the collection
- **Owner mode:** Toggle to access admin features (sort jobs, labeling, sharing)
- **Sort job panel:** Configure input/output folders (native OS folder picker), start sort, monitor logs
- **Sharing panel:** Upload to Google Drive with shareable links

### 4. Google Drive Integration (Optional)
- OAuth-based authentication
- Two sharing modes: single gallery link, or per-person individual links
- Recent optimization: uploads each unique image once, creates Drive shortcuts in per-person folders (avoids duplicate uploads when same photo appears in multiple person folders)

### 5. CLI Tool
```bash
face-gallery init              # Create ~/.face-gallery/ with default config
face-gallery serve             # Start web UI
face-gallery sort <in> <out>   # Sort photos by person (headless)
face-gallery version           # Print version
```

### 6. Deployment Options
- `pip install -e .[cpu]` or `.[gpu]` — direct install
- Docker Compose (GPU and CPU variants)
- Dev mode from repo root

---

## Tech Stack

| Layer | Technology |
|-------|-----------|
| Face detection | InsightFace (buffalo_l model, ArcFace embeddings) |
| Vector search | FAISS (Flat index, L2/cosine distance) |
| Clustering | scikit-learn DBSCAN |
| Backend | Python 3.11+, Flask |
| Frontend | Vanilla HTML/CSS/JS (no framework) |
| Database | SQLite (via SQLAlchemy) for face metadata |
| Image processing | OpenCV, Pillow |
| Deep learning | PyTorch (CUDA, MPS, CPU) |
| CLI | Click |
| Config | JSON files + environment variable overrides |
| Packaging | pyproject.toml, pip-installable |
| Containers | Docker multi-stage builds |

---

## Architecture Overview

```
User's Browser
    │
    ▼
Flask Web Server (frontend/app.py)
    │
    ├── Serves SPA (index.html + app.js + styles.css)
    ├── REST API endpoints (/api/*)
    ├── Media serving (/media/*, /face/*, /face-rep/*)
    └── Job runner (subprocess for sort jobs)
          │
          ▼
    Backend Engine (backend/src/face_search/)
          │
          ├── InsightFace Model → face detection + embeddings
          ├── BatchIndexer → process image folders
          ├── DBSCAN Clustering → group by identity
          ├── FAISS Index → vector similarity search
          ├── SQLite DB → face metadata storage
          └── Deduplication → file hash + perceptual hash
```

### Key API Endpoints

| Endpoint | Method | Purpose |
|----------|--------|---------|
| `/api/collections` | GET/POST/DELETE | Manage photo collections |
| `/api/people` | GET | List people in active collection |
| `/api/person/<id>` | GET | Get all photos of a person |
| `/api/person/<id>/label` | POST | Rename a person |
| `/api/person/<id>/representative` | POST | Change representative photo |
| `/api/search` | POST | Upload image, find matching people |
| `/api/jobs/sort` | POST | Start async sort job |
| `/api/jobs/<id>` | GET | Get job status + logs |
| `/api/drive/upload` | POST | Upload to Google Drive |
| `/api/pick-folder` | POST | Native OS folder picker |
| `/api/shares` | GET | Get current share links |

### Data Storage

- **FAISS index** (`index.faiss`): 512-dim face embeddings for similarity search
- **SQLite** (`metadata.db`): face_id, image_path, bbox, confidence, pose angles, cluster_id
- **JSON state files**: `collections.json`, `settings.json` (UI state)
- **Config**: `~/.face-gallery/config.json` or `config/config.json`

---

## Current Limitations & Known Issues

### Functional Gaps
1. **No incremental indexing** — Adding new photos requires re-processing the entire collection
2. **No cluster editing** — Can't merge two clusters (same person split) or split one cluster (two people merged)
3. **No video support** — Only processes image files (jpg, png, webp, etc.)
4. **No named people library** — Can't save known identities to auto-sort future imports
5. **No timeline/chronological view** — Photos aren't organized by date
6. **Single-user only** — No authentication, no per-user collections

### UX Gaps
7. **Not mobile-responsive** — UI doesn't adapt well to phone/tablet screens
8. **No drag-and-drop** — Can't drag photos between clusters to fix mistakes
9. **No batch operations** — Can't select multiple photos/people for bulk actions
10. **No undo** — Renaming, changing representative, etc. have no undo
11. **Limited feedback during sort** — Log streaming works but no progress bar or ETA

### Technical Gaps
12. **FAISS Flat index** — O(n) search; won't scale past ~1M faces without IVF
13. **No API auth** — Anyone on the network can access if bound to 0.0.0.0
14. **No face quality filtering in UI** — Low-quality detections shown alongside good ones
15. **Model loading delay** — 5–10 second cold start on first face operation
16. **Large dependency footprint** — PyTorch + InsightFace = ~500MB+ install

---

## Existing Roadmap (from README)

These are features the developer has already identified as desired:

1. **Video support** — Extract faces from video files
2. **Incremental indexing** — Add photos without re-processing everything
3. **Merge/split clusters** — UI to fix clustering mistakes
4. **Named people library** — Save identities for auto-sorting new photos
5. **Timeline view** — Chronological photo browsing per person
6. **Mobile-friendly UI** — Responsive design
7. **NAS integration** — Synology/QNAP one-click packages
8. **Multi-user support** — Separate collections and permissions
9. **Export as album** — PDF, static site, or zip export
10. **Face quality scoring** — Surface best photos, filter low-quality

---

## Recent Development Activity (Last 5 Commits)

1. Symlink-based sorted folders (save disk space)
2. Native OS folder picker for sort job and collection paths
3. Sidebar UI redesign (navigation layout overhaul)
4. pip-installable `face-gallery` CLI package
5. Google Drive upload deduplication (WIP, uncommitted)

---

## Codebase Size

| Component | Lines (approx) |
|-----------|----------------|
| Backend core (`face_search/`) | ~3,500 |
| Frontend (`app.py` + `app.js` + `styles.css` + `index.html`) | ~3,000 |
| Tests | ~2,000 |
| Config/docs/scripts | ~1,500 |
| **Total** | **~10,000** |

---

## Questions to Explore with Claude

Here are some directions you might want to brainstorm:

### Product Strategy
- What's the most impactful next feature to build?
- How should incremental indexing work? (Append to existing FAISS index? Rebuild?)
- What's the right UX for merge/split cluster operations?
- Should there be a "review" step where the user confirms clusters before finalizing?

### Architecture
- When should FAISS Flat be upgraded to IVF? What's the migration path?
- Should the frontend move to a JS framework (React, Svelte) or stay vanilla?
- How to handle collections with 100k+ photos efficiently?
- What's the right approach for video frame extraction?

### UX / Design
- What would a mobile-first redesign look like?
- How should the "named people library" work in the UI?
- What export formats matter most? (Zip, PDF album, static website?)
- How to show face quality scores meaningfully?

### Distribution / Growth
- Is a desktop app (Electron/Tauri) worth building?
- How to package for NAS devices (Synology DSM, TrueNAS)?
- What would a "Face Gallery Cloud" hosted version look like (while staying privacy-first)?
- Plugin/extension system for custom integrations?

### Privacy & Security
- Should there be an API authentication layer?
- How to handle multi-user access control?
- What about encrypted storage for face embeddings?
- GDPR-style "right to delete" — purge a person from all indexes?
