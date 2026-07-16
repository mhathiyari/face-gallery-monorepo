# Face Gallery

> Sort your photos by the people in them — entirely on your own machine.

![License](https://img.shields.io/badge/license-MIT-blue.svg)
![Python](https://img.shields.io/badge/python-3.11%2B-blue.svg)
![Docker](https://img.shields.io/badge/docker-ready-brightgreen.svg)

## Why This Exists

Every time I came back from a family trip or a gathering with friends, I'd have hundreds of photos and no good way to organize them. Google Photos does it — but I didn't want my family's faces sitting on someone else's servers, training someone else's models.

I wanted something simple: point it at a folder of photos, let it figure out who's who, and give me a nice way to browse the results. No cloud, no subscriptions, no "we updated our privacy policy" emails. Just my photos, my hardware, my rules.

So I built Face Gallery. It uses the same caliber of face recognition models that power commercial services (InsightFace/ArcFace), but everything runs locally — on your GPU, your laptop, your home server. Your photos never leave your machine.

## What It Does

1. **Scans your photos** and detects every face
2. **Clusters faces by identity** — figures out which faces belong to the same person
3. **Organizes everything into folders** — one folder per person, automatically
4. **Gives you a web UI** to browse, label people, and search by photo
5. **Picks the best representative photo** for each person (frontal, clear, high-confidence)

## Features

- **Smart Face Recognition** — Powered by InsightFace (ArcFace) and FAISS
- **Automatic Clustering** — No manual tagging needed, it figures out who's who
- **Web Interface** — Clean UI to browse collections organized by person
- **GPU Accelerated** — CUDA, Apple Silicon (MPS), or CPU — it adapts to your hardware
- **Privacy First** — Zero network calls, zero telemetry, zero data collection
- **Search by Photo** — Upload a face, find every photo of that person
- **Google Drive Sharing** — Optionally share organized albums with family

> **New here?** [docs/workflow.html](docs/workflow.html) is a prettier, illustrated version of this guide — open it in a browser for step-by-step diagrams of the whole pipeline (sorting, browsing, Drive sharing, and the guest portal).

## Quick Start

### Option 1: pip install (Recommended)

```bash
pip install -e .[cpu]       # CPU-only (or .[gpu] for CUDA)
face-gallery init            # creates ~/.face-gallery/ with default config
face-gallery serve           # starts the web UI on http://localhost:5050
```

### Option 2: Docker

**With GPU (fastest):**
```bash
git clone https://github.com/mhathiyari/face-gallery-monorepo.git
cd face-gallery-monorepo
cp .env.example .env
# Edit .env to set your photo paths
docker compose up
```

**CPU only:**
```bash
docker compose -f docker-compose.cpu.yml up
```

Open http://localhost:5050 in your browser.

### Option 3: Dev mode (from repo root)

**Requirements:** Python 3.11+, NVIDIA GPU with CUDA or Apple Silicon (optional but recommended)

```bash
git clone https://github.com/mhathiyari/face-gallery-monorepo.git
cd face-gallery-monorepo
make install       # pip install -e .[cpu,dev]
make run           # python frontend/app.py
```

Open http://localhost:5050 in your browser.

### Sort Your First Folder

Once installed (any option above), turning a folder of photos into one folder per person is two commands:

```bash
face-gallery sort ~/Photos/party ~/Photos/sorted   # scan, detect faces, cluster by person
face-gallery serve                                 # browse the result at http://localhost:5050
```

- First argument: the folder of raw, unsorted photos.
- Second argument: where the sorted `person_000/`, `person_001/`, ... folders get created (as symlinks back to the originals — no extra disk space used).
- Open the web UI, click **Add Collection**, and point it at the sorted folder to browse.

**Don't want to touch the web UI or any settings at all?** You only need the first command:

```bash
face-gallery sort ~/Photos/messy-album ~/Photos/sorted
```

When it finishes, just open `~/Photos/sorted` in Finder/Explorer — each `person_###` folder already contains shortcuts to that person's photos. No config file, no account, no browser required.

If people get merged or split incorrectly, adjust `--eps` (lower = stricter matching, higher = looser) — see [Configuration](#configuration) below, or the illustrated version of this walkthrough in [docs/workflow.html](docs/workflow.html).

## CLI Usage

```bash
face-gallery version                           # print installed version
face-gallery init                              # create ~/.face-gallery/ with default config
face-gallery serve [--host 0.0.0.0] [--port 5050] [--debug]   # start the web UI
face-gallery sort /path/to/photos /path/to/output [--eps 0.5] [--min-samples 2]
face-gallery publish /path/to/sorted /path/to/bundle --event-name "Family Reunion"
```

## Usage

### 1. Sort Photos by Person

**Via CLI:**
```bash
face-gallery sort ~/Photos/party ~/Photos/sorted
```

**Via legacy script (dev mode):**
```bash
python backend/examples/sort_images_by_person.py \
  /path/to/photos \
  /path/to/output
```

**Via web UI:**
- Toggle "Owner Mode" on
- Set input and output folder paths
- Click "Start Sorting"

### Working From an External SSD

Face Gallery can process photos directly from an external SSD. In the current implementation, this works best if:

- The source photos live on the SSD
- The sorted output also lives on the SSD
- The SSD stays mounted at a stable path while you browse the collection later
- The SSD uses a filesystem that supports symlinks well

This matters because the current sorter creates person folders using symlinks back to the original images instead of copying every file. If the drive is unplugged or the mount path changes, those links will break until the same drive is mounted again.

### Working From Google Drive Without Filling Internal Disk

The most practical setup today is:

1. Keep the original event photos in Google Drive
2. Use Google Drive for Desktop to mirror that event folder onto an external SSD
3. Run Face Gallery against the mirrored folder on the SSD
4. Write the sorted output to the SSD as well

That gives you a local filesystem path for processing, keeps heavy storage off your laptop's internal disk, and works with the current local-first architecture without any special changes.

Recommended example:

```bash
face-gallery sort "/Volumes/EventSSD/Google Drive/My Drive/Event Photos" \
                  "/Volumes/EventSSD/FaceGallery/Event Photos Sorted"
```

Notes:

- Prefer a symlink-friendly filesystem on the SSD. `exFAT` is not a good fit for the current symlink-based output.
- If you need offline browsing later, keep the SSD attached or copy/export the final results elsewhere.
- Native cloud-only processing from Drive objects is not implemented yet; the mirrored-local-folder workflow is the supported workaround for now.

### 2. Browse Results

- Open http://localhost:5050
- Click "Add Collection" and enter the path to your sorted folder
- Browse people cards with face thumbnails
- Click a person to see all their photos
- Toggle between cropped faces and full images

### 3. Search by Photo

- Upload a photo of a person
- View all matching photos across the collection

### 4. Share Through Google Drive

- Open the sharing page in the local app
- Use `Upload gallery (one link)` for a single collection link
- Use `Upload people (links per person)` for per-person links
- On first use, complete the local Google OAuth flow to create `token.json`

For the full Google Drive setup, troubleshooting, and first-run OAuth flow, see [docs/GOOGLE_DRIVE_SETUP.md](docs/GOOGLE_DRIVE_SETUP.md).

### 5. Publish a Guest Portal Bundle

After you sort a collection, you can export a lightweight bundle for the separate guest-facing portal:

```bash
face-gallery publish ~/Photos/sorted ~/FaceGallery/bundles/family-reunion \
  --event-name "Family Reunion 2026" \
  --event-date 2026-04-12
```

That bundle contains:

- `index.faiss`
- `metadata.db`
- `labels.json`
- `portal_config.json`
- `thumbnails/person_###.webp`

See [docs/GALLERY_PORTAL_ARCHITECTURE.md](docs/GALLERY_PORTAL_ARCHITECTURE.md) for the portal design and [docs/GALLERY_PORTAL_STATUS.md](docs/GALLERY_PORTAL_STATUS.md) for the current implementation status.
For Google Cloud VM deployment, see [docs/GCP_PORTAL_DEPLOY.md](docs/GCP_PORTAL_DEPLOY.md).

### 6. Run the Portal Locally

The guest-facing portal is now a separate Flask app under `portal/`.

```bash
FACE_GALLERY_PORTAL_BUNDLE=/absolute/path/to/bundle \
PYTHONPATH=$PWD:$PWD/backend/src \
python -m portal.app
```

Then open `http://localhost:5060`.

The portal supports:

- guest selfie search against the published FAISS bundle
- representative thumbnail browsing
- claim submission
- admin approval and rejection
- SMTP notification hooks
- Google Drive sharing hooks

To provision a VPS more repeatably, use:

```bash
bash scripts/setup_portal_vps.sh
bash scripts/verify_portal_vps.sh
```

## Project Structure

```
face-gallery-monorepo/
├── backend/                # Face detection & recognition engine
│   ├── src/face_search/    # Core library (models, search, storage)
│   ├── examples/           # CLI scripts (sort_images_by_person.py)
│   ├── tests/              # Unit & integration tests
│   └── pyproject.toml      # Backend package config
├── frontend/               # Web UI (Flask)
│   ├── app.py              # Main application
│   ├── config_loader.py    # Configuration system
│   ├── static/             # HTML / CSS / JS
│   └── requirements.txt    # Frontend dependencies
├── portal/                 # Standalone guest-facing portal
│   ├── app.py              # Portal Flask app
│   ├── search.py           # ONNX + FAISS guest search
│   ├── models.py           # claims.db persistence
│   ├── email_service.py    # SMTP integration
│   ├── drive_sharing.py    # Google Drive sharing integration
│   └── static/             # Portal shell assets
├── config/                 # Configuration
│   ├── config.example.json # Example config (copy to config.json)
│   └── README.md           # Config documentation
├── docker/                 # Docker images
│   ├── Dockerfile          # GPU-enabled image
│   └── Dockerfile.cpu      # CPU-only image
├── scripts/                # Automation
│   ├── install.sh          # One-command installer
│   ├── run.sh              # Start the application
│   └── verify.sh           # Verify installation
├── tests/                  # Root-level integration tests
│   └── test_frontend_smoke.py
├── docs/                   # Setup & installation guides
├── data/                   # Runtime data (gitignored)
│   ├── photos/
│   ├── collections/
│   └── uploads/
├── Makefile                # Dev workflow targets
├── requirements-dev.txt    # Dev dependencies (pytest, ruff, black, mypy)
├── docker-compose.yml      # GPU Docker Compose
└── docker-compose.cpu.yml  # CPU Docker Compose
```

## Configuration

Copy the example config and customize:

```bash
cp config/config.example.json config/config.json
```

Key settings:

```json
{
  "paths": {
    "photos_dir": "./data/photos",
    "collections_dir": "./data/collections"
  },
  "server": { "port": 5050 },
  "model": { "device": "auto" },
  "clustering": { "eps": 0.6, "min_samples": 2 }
}
```

- **`model.device`**: `"auto"` (detects GPU/MPS), `"cuda"`, `"mps"`, or `"cpu"`
- **`clustering.eps`**: Lower (0.4) = stricter matching, higher (0.8) = looser
- **`security.root_dir`**: Root directory for file access (default `"~"`)

See [config/README.md](config/README.md) for all options.

## Documentation

- [docs/workflow.html](docs/workflow.html) — **prettier, illustrated walkthrough** — open in a browser for diagrams of the full pipeline (recommended starting point)
- [docs/README.md](docs/README.md) — docs index
- [docs/GOOGLE_DRIVE_SETUP.md](docs/GOOGLE_DRIVE_SETUP.md) — current Drive setup and upload workflow
- [docs/AUTH_MODEL.md](docs/AUTH_MODEL.md) — local vs VPS credential model
- [docs/PORTAL_SYSTEM_OVERVIEW.md](docs/PORTAL_SYSTEM_OVERVIEW.md) — high-level architecture and workflow diagrams
- [docs/GALLERY_PORTAL_ARCHITECTURE.md](docs/GALLERY_PORTAL_ARCHITECTURE.md) — portal architecture details
- [docs/GALLERY_PORTAL_STATUS.md](docs/GALLERY_PORTAL_STATUS.md) — implemented vs pending portal work

## Performance

| Hardware | Processing Speed | Recommended Batch Size |
|----------|-----------------|------------------------|
| NVIDIA RTX 3060+ | 800–1200 faces/sec | 64 |
| Apple M1/M2 (MPS) | 200–400 faces/sec | 32 |
| CPU (8 cores) | 50–100 faces/sec | 16 |

## Architecture

- **Backend**: InsightFace (ArcFace embeddings) + FAISS (vector similarity search)
- **Frontend**: Flask web app with vanilla HTML/CSS/JS
- **Portal**: Separate Flask app for guest search and claim handling
- **Storage**: SQLite for metadata, FAISS indexes for embeddings
- **Clustering**: DBSCAN for grouping faces by identity
- **Representative Selection**: Automatic best-face selection using pose filtering and confidence scoring

## Development

### Makefile Targets

```bash
make install         # pip install -e .[cpu,dev]
make install-dev     # same as install
make test            # Run all tests
make test-backend    # Backend unit tests only
make test-frontend   # Frontend smoke tests only
make lint            # Run ruff + black checks
make run             # Start the Flask server (dev mode)
make docker-gpu      # Build & run GPU Docker image
make docker-cpu      # Build & run CPU Docker image
```

### Running Tests

```bash
# All tests
make test

# Backend unit tests
cd backend && python -m pytest tests/unit/ -v

# Frontend smoke tests
python -m pytest tests/test_frontend_smoke.py -v
```

### Local Development

```bash
# Install in editable mode (includes both backend and frontend)
pip install -e .[cpu,dev]

# Run the server (either way works)
face-gallery serve
python frontend/app.py
```

## Troubleshooting

**GPU not detected:** Check NVIDIA Container Toolkit is installed, or that MPS is available on Apple Silicon.

**Out of memory:** Lower `indexing.batch_size` to 16 in config.

**Too many/few clusters:** Adjust `clustering.eps` — increase to merge more, decrease to split.

## Privacy & Security

This project exists *because* of privacy. There are no analytics, no tracking pixels, no "anonymous usage data." The app makes zero network requests unless you explicitly enable Google Drive sharing. Your photos stay on your disk. Period.

## Roadmap

Here's where I'd like to take this:

- **Video support** — Extract faces from video files, not just photos
- **Incremental indexing** — Add new photos to an existing collection without re-processing everything
- **Merge/split clusters** — UI controls to fix clustering mistakes (merge two clusters that are the same person, split one that mixed two people)
- **Named people library** — Save known identities so new photos auto-sort into existing people
- **Timeline view** — See a person's photos arranged chronologically
- **Mobile-friendly UI** — Responsive design for browsing on phones/tablets
- **NAS integration** — First-class support for Synology/QNAP with a one-click package
- **Multi-user support** — Separate collections and permissions for family members
- **Export as album** — Generate shareable photo albums (PDF, static site, zip)
- **Face quality scoring** — Surface the best photos of each person, not just all of them

If any of these resonate with you, contributions are welcome — or just open an issue to bump priority.

## License

MIT License — see [LICENSE](LICENSE) for details.

## Credits

- [InsightFace](https://github.com/deepinsight/insightface) — Face recognition models
- [FAISS](https://github.com/facebookresearch/faiss) — Vector similarity search
- [Flask](https://flask.palletsprojects.com/) — Web framework

---

Built for people who believe their family photos belong to them, not to a cloud provider.
