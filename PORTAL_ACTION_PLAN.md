    # Face Gallery Portal — Technical Action Plan

> A step-by-step implementation plan for adding a public-facing "Gallery Portal" to Face Gallery.
> Designed to be split across ~8 parallel Claude Code agents.

---

## Context & Goal

Face Gallery currently runs locally: import photos, detect faces, cluster by person, sort into folders. The goal is to add a **sharing layer** so that after sorting, the owner can publish a portal where event guests can:

1. Visit a URL
2. Upload a selfie to find their photos (reverse face search)
3. Submit a claim request (name + email)
4. Receive a Google Drive share link after the owner approves

**Key constraints:**
- Full-resolution photos NEVER touch the portal server
- Portal only stores: FAISS index, SQLite metadata, representative thumbnails, ONNX model
- Google Drive handles photo delivery (existing shortcut-based dedup stays)
- Owner retains manual approval control over every claim
- Local-first workflow is unchanged

---

## Architecture Overview

```
Portal VPS ($5/mo)                         Google Drive (Owner's account)
┌────────────────────────────┐          ┌──────────────────────────┐
│  Gallery Portal (Flask)     │          │  Event Folder/           │
│                             │          │  ├── _all_images/        │
│  Stored on VPS:             │  Share   │  ├── person_001/         │
│  • FAISS index (~5MB)       │ ───────► │  │   ├── img1 (shortcut) │
│  • metadata.db (~2MB)       │ (on      │  │   └── img2 (shortcut) │
│  • ONNX model (~50MB)       │ approve) │  ├── person_002/         │
│  • Rep. thumbnails (~20MB)  │          │  └── ...                 │
│  • claims.db (tiny)         │          └──────────────────────────┘
│  • Drive OAuth token        │                     │
│  • portal_config.json       │            Drive sends sharing
│                             │            email to guest
│  NO full-res photos here    │                     │
└────────────────────────────┘                     ▼
        ▲                                    ┌──────────┐
        │ selfie upload                      │  Guest   │
   ┌──────────┐                              │  Email   │
   │  Guest   │                              └──────────┘
   │  Browser │
   └──────────┘
```

---

## Workstream Breakdown (8 Agents)

### Agent 1: `publish` CLI Command & Data Export

**Goal:** Add a `face-gallery publish` command that packages a sorted collection into a portal-deployable bundle.

**Location:** `backend/src/face_search/cli/main.py` + new module `backend/src/face_search/publish.py`

**What it does:**

1. Takes a sorted output folder (the one with `person_XXX/` dirs and `collections/` subdir)
2. Resolves all symlinks to find unique source images (for Drive upload tracking only — images don't go in the bundle)
3. Copies the FAISS index (`collections/image_sorter/index.faiss`) into the bundle
4. Copies the metadata DB (`collections/image_sorter/metadata.db`) into the bundle
5. Generates representative thumbnails: for each person, reads `.representative.json`, crops the face from the source image (using bbox), resizes to 200x200px, saves as WebP into `bundle/thumbnails/person_XXX.webp`
6. Copies labels.json into the bundle
7. Generates a `portal_config.json` with: event name, event date, collection ID, person-to-Drive-folder mapping (empty until Drive upload happens), portal settings (CAPTCHA enabled, rate limits, etc.)
8. Outputs the bundle as a directory: `bundle/` containing all of the above

**CLI signature (follows existing Click patterns):**
```python
@cli.command()
@click.argument("sorted_folder")       # Path to sorted output
@click.argument("bundle_output")        # Where to write the bundle
@click.option("--event-name", prompt="Event name")
@click.option("--event-date", default=None, help="ISO date string")
@click.option("--thumbnail-size", default=200, type=int)
def publish(sorted_folder, bundle_output, event_name, event_date, thumbnail_size):
    """Package a sorted collection for portal deployment."""
```

**Bundle output structure:**
```
bundle/
├── index.faiss              # Pre-built face embeddings index
├── metadata.db              # Face metadata (paths, bboxes, cluster IDs)
├── labels.json              # Person labels from the owner
├── portal_config.json       # Event info, settings, Drive folder mappings
├── thumbnails/              # Small WebP crops, one per person
│   ├── person_001.webp
│   ├── person_002.webp
│   └── ...
└── onnx_model/              # (optional) bundled ONNX model files
    └── det_10g.onnx         # Face detection model only (not full buffalo_l)
```

**Key implementation notes:**
- Use `pathlib.Path.resolve()` to follow symlinks
- Use OpenCV to crop faces using bbox from `.representative.json`
- Use Pillow to resize and save as WebP (quality=85)
- The ONNX model bundling is optional — the portal can also download it on first run
- Total bundle size target: ~80-120MB (mostly the ONNX model)

**Tests:**
- Test with a mock sorted folder containing symlinks
- Verify symlinks are resolved correctly
- Verify thumbnails are generated at correct size
- Verify portal_config.json structure
- Test with missing `.representative.json` (should skip gracefully)

---

### Agent 2: Portal Flask App (Core Server)

**Goal:** Create a new Flask app (`portal/app.py`) that serves the guest-facing portal. This is a separate, lightweight app — NOT the existing `frontend/app.py`.

**Location:** New top-level directory `portal/`

**Directory structure:**
```
portal/
├── app.py                  # Flask app (portal mode)
├── config.py               # Portal config loader
├── models.py               # SQLAlchemy models (claims, events)
├── auth.py                 # Signed URL generation/verification, admin auth
├── email_service.py        # Email sending (SMTP or SendGrid)
├── drive_sharing.py        # Google Drive folder sharing
├── search.py               # ONNX face detection + FAISS search
├── requirements.txt        # Lightweight deps (no torch, no insightface)
├── static/
│   ├── portal.js           # Guest-facing UI logic
│   ├── portal.css          # Guest-facing styles
│   └── index.html          # SPA template
├── templates/
│   ├── email_request.html  # Email to owner: new claim
│   ├── email_approved.html # Email to guest: your photos are ready
│   └── email_rejected.html # Email to guest: request declined
└── Dockerfile              # Lightweight portal container
```

**Flask app structure:**
```python
from flask import Flask, request, jsonify
from portal.config import load_portal_config
from portal.models import db, Claim, Event
from portal.auth import require_admin, generate_signed_url, verify_signed_url
from portal.search import FaceSearchEngine
from portal.email_service import send_email
from portal.drive_sharing import share_drive_folder

app = Flask(__name__, static_folder="static", static_url_path="")
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024  # 10MB selfie limit

# Initialize on startup
search_engine = None  # Lazy-loaded FaceSearchEngine
```

**Dependencies (requirements.txt) — intentionally minimal:**
```
flask>=2.3
sqlalchemy>=2.0
onnxruntime>=1.17.0       # CPU only, ~50MB (NOT torch, NOT insightface)
faiss-cpu>=1.7.4
numpy>=1.26.0
opencv-python-headless>=4.9.0   # headless = no GUI deps
pillow>=10.2.0
google-api-python-client>=2.120
google-auth-oauthlib>=1.2.0
itsdangerous>=2.1         # For signed URLs
python-dotenv>=1.0
```

**Note: No PyTorch, no InsightFace, no torchvision.** The portal uses ONNX Runtime directly to run the face detection model. This cuts the install from ~500MB+ to ~100MB.

**Configuration (`portal_config.json` loaded at startup):**
```json
{
  "event_name": "Family Reunion 2026",
  "event_date": "2026-04-10",
  "collection_id": "image_sorter",
  "data_dir": "./data",
  "admin_password_hash": "bcrypt_hash_here",
  "admin_email": "mustafa@example.com",
  "secret_key": "random-secret-for-signed-urls",
  "smtp": {
    "host": "smtp.gmail.com",
    "port": 587,
    "username": "your-email@gmail.com",
    "password": "app-password",
    "from_address": "Face Gallery <your-email@gmail.com>"
  },
  "drive": {
    "credentials_path": "./credentials.json",
    "token_path": "./token.json",
    "folder_mapping": {
      "person_001": "1xABCfolder_id_on_drive",
      "person_002": "1xDEFfolder_id_on_drive"
    }
  },
  "rate_limit": {
    "searches_per_ip_per_hour": 10,
    "claims_per_ip_per_hour": 3
  }
}
```

---

### Agent 3: Guest Face Search Engine (ONNX + FAISS)

**Goal:** Build a lightweight face search module that runs on the portal server WITHOUT PyTorch or InsightFace. Uses ONNX Runtime directly.

**Location:** `portal/search.py`

**What it does:**
1. Loads the ONNX face detection model (det_10g.onnx from InsightFace's buffalo_l)
2. Loads the ONNX face recognition model (w600k_r50.onnx — the ArcFace embedding model)
3. Loads the pre-built FAISS index from the bundle
4. Loads the metadata DB to map FAISS results back to person/cluster IDs
5. When a guest uploads a selfie:
   a. Preprocess image (resize, normalize) per InsightFace's expected input format
   b. Run face detection ONNX model → get bounding boxes
   c. Crop the largest/most-confident face
   d. Align the face using landmarks (standard InsightFace alignment: 5-point to 112x112)
   e. Run face recognition ONNX model → get 512-dim embedding
   f. Query FAISS index with the embedding → get top-K nearest faces
   g. Aggregate by cluster_id (person) → return best matching person(s) with confidence

**Class design:**
```python
class FaceSearchEngine:
    def __init__(self, bundle_dir: Path):
        """Load ONNX models and FAISS index from bundle directory."""
        self.det_session = ort.InferenceSession(str(bundle_dir / "onnx_model" / "det_10g.onnx"))
        self.rec_session = ort.InferenceSession(str(bundle_dir / "onnx_model" / "w600k_r50.onnx"))
        self.index = faiss.read_index(str(bundle_dir / "index.faiss"))
        self.metadata = self._load_metadata(bundle_dir / "metadata.db")
    
    def search(self, image_bytes: bytes, top_k: int = 20) -> List[PersonMatch]:
        """Detect face in image and search for matches."""
        # Returns list of PersonMatch(person_id, confidence, photo_count)
    
    def _detect_face(self, image: np.ndarray) -> Optional[DetectedFace]:
        """Run ONNX face detection, return largest face."""
    
    def _get_embedding(self, aligned_face: np.ndarray) -> np.ndarray:
        """Run ONNX recognition model, return 512-dim embedding."""
    
    def _align_face(self, image: np.ndarray, landmarks: np.ndarray) -> np.ndarray:
        """Standard InsightFace 5-point alignment to 112x112."""
```

**Critical implementation detail — ONNX model input format:**
- The InsightFace det_10g model expects: `(1, 3, 640, 640)` float32 tensor, BGR, mean-subtracted (127.5), scaled (/128.0)
- The ArcFace w600k_r50 model expects: `(1, 3, 112, 112)` float32 tensor, BGR, normalized same way
- Face alignment uses a standard reference set of 5 landmarks (left eye, right eye, nose, left mouth, right mouth) mapped to fixed positions on the 112x112 canvas
- Use `cv2.estimateAffinePartial2D()` or `skimage.transform.SimilarityTransform` for the alignment

**Where to get the ONNX models:**
- They're already downloaded by InsightFace during the local `sort` step
- Stored in `~/.insightface/models/buffalo_l/`
- Files: `det_10g.onnx` (~16MB), `w600k_r50.onnx` (~166MB)
- The `publish` command (Agent 1) should copy these into the bundle

**Performance expectations (CPU, single request):**
- Face detection: ~50-150ms
- Face alignment + embedding: ~20-50ms
- FAISS search (10K faces, Flat index): <1ms
- Total: ~100-200ms per search. Very fast.

**Tests:**
- Unit test with a known face image against a known FAISS index
- Test with image containing no face (should return empty results)
- Test with image containing multiple faces (should pick largest)
- Test embedding normalization matches what the local pipeline produces
- Benchmark: search latency on 10K, 50K, 100K face indexes

---

### Agent 4: Claims Database & API

**Goal:** Build the claims system — the database model and REST API endpoints for guests to submit and owners to manage photo claims.

**Location:** `portal/models.py` + routes in `portal/app.py`

**Database model (SQLAlchemy, SQLite):**
```python
class Event(db.Model):
    """Represents a published event/collection on the portal."""
    __tablename__ = "events"
    
    id = Column(String(36), primary_key=True, default=lambda: str(uuid4()))
    slug = Column(String(64), unique=True, nullable=False)  # URL slug: "reunion-2026"
    name = Column(String(256), nullable=False)
    event_date = Column(Date, nullable=True)
    collection_id = Column(String(256), nullable=False)
    bundle_path = Column(String(512), nullable=False)
    is_active = Column(Boolean, default=True)
    created_at = Column(DateTime, default=datetime.utcnow)
    pin_hash = Column(String(256), nullable=True)  # Optional PIN protection


class Claim(db.Model):
    """A guest's request to receive their photos."""
    __tablename__ = "claims"
    
    id = Column(String(36), primary_key=True, default=lambda: str(uuid4()))
    event_id = Column(String(36), ForeignKey("events.id"), nullable=False)
    person_id = Column(String(64), nullable=False)       # e.g., "person_001"
    person_label = Column(String(256), nullable=True)     # Owner's label if set
    guest_name = Column(String(256), nullable=False)
    guest_email = Column(String(256), nullable=False)
    match_confidence = Column(Float, nullable=False)
    photo_count = Column(Integer, nullable=False)
    status = Column(String(20), default="pending")        # pending | approved | rejected
    created_at = Column(DateTime, default=datetime.utcnow)
    reviewed_at = Column(DateTime, nullable=True)
    drive_link = Column(String(512), nullable=True)       # Populated after Drive sharing
    token = Column(String(128), nullable=False)           # For signed approve/reject URLs


class SearchLog(db.Model):
    """Rate limiting and audit log for searches."""
    __tablename__ = "search_logs"
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    event_id = Column(String(36), ForeignKey("events.id"), nullable=False)
    ip_address = Column(String(45), nullable=False)
    searched_at = Column(DateTime, default=datetime.utcnow)
    matched_person_id = Column(String(64), nullable=True)
    match_confidence = Column(Float, nullable=True)
```

**API endpoints:**

```
GUEST ENDPOINTS (public, rate-limited):
POST /api/events/<slug>/search        — Upload selfie, get matched person(s)
POST /api/events/<slug>/claim         — Submit claim (name, email, person_id)
GET  /api/events/<slug>/info          — Event name, date, photo count (no sensitive data)

ADMIN ENDPOINTS (signed URL or password-protected):
GET  /api/admin/claims                — List all pending claims
POST /api/admin/claims/<id>/approve   — Approve a claim (triggers Drive share + email)
POST /api/admin/claims/<id>/reject    — Reject a claim (sends rejection email)
GET  /api/admin/claims/<id>           — Claim detail
GET  /api/admin/stats                 — Dashboard: total claims, approved, pending, etc.

SIGNED URL ENDPOINTS (from email links):
GET  /approve/<claim_id>?token=<signed_token>  — One-click approve from email
GET  /reject/<claim_id>?token=<signed_token>   — One-click reject from email
```

**Search endpoint detail:**
```python
@app.route("/api/events/<slug>/search", methods=["POST"])
@rate_limit(max_per_hour=10)
def search_event(slug):
    """
    Accepts: multipart/form-data with 'selfie' file field
    Returns: {
        "matches": [
            {
                "person_id": "person_003",
                "label": "Sarah",           # null if unlabeled
                "confidence": 0.94,
                "photo_count": 47,
                "thumbnail_url": "/thumbnails/person_003.webp"
            }
        ]
    }
    Only returns matches above min_similarity threshold (0.6).
    If multiple matches, returns top 3 for guest to pick.
    """
```

**Claim endpoint detail:**
```python
@app.route("/api/events/<slug>/claim", methods=["POST"])
@rate_limit(max_per_hour=3)
def submit_claim(slug):
    """
    Accepts: JSON {"person_id": "person_003", "name": "Sarah Jones", "email": "sarah@gmail.com"}
    Validates: person_id exists, email format valid, no duplicate claim for same person+email
    Creates: Claim record with status="pending"
    Triggers: Email notification to owner with approve/reject links
    Returns: {"message": "Request submitted. You'll receive an email once the host reviews it.",
              "claim_id": "uuid"}
    """
```

**Rate limiting implementation:**
```python
def rate_limit(max_per_hour):
    """Decorator that checks SearchLog table for IP-based rate limiting."""
    def decorator(f):
        @wraps(f)
        def wrapper(*args, **kwargs):
            ip = request.remote_addr
            one_hour_ago = datetime.utcnow() - timedelta(hours=1)
            count = SearchLog.query.filter(
                SearchLog.ip_address == ip,
                SearchLog.searched_at > one_hour_ago
            ).count()
            if count >= max_per_hour:
                return jsonify({"error": "Rate limit exceeded. Try again later."}), 429
            return f(*args, **kwargs)
        return wrapper
    return decorator
```

---

### Agent 5: Approval Flow & Signed URLs

**Goal:** Build the owner notification and one-click approval system.

**Location:** `portal/auth.py` + approval routes in `portal/app.py`

**Signed URL generation (using itsdangerous):**
```python
from itsdangerous import URLSafeTimedSerializer

class TokenManager:
    def __init__(self, secret_key: str):
        self.serializer = URLSafeTimedSerializer(secret_key)
    
    def generate_approval_token(self, claim_id: str, action: str) -> str:
        """Generate a signed token for approve/reject actions. Expires in 7 days."""
        return self.serializer.dumps({"claim_id": claim_id, "action": action}, salt="claim-approval")
    
    def verify_approval_token(self, token: str, max_age: int = 604800) -> dict:
        """Verify and decode a signed token. Raises SignatureExpired or BadSignature."""
        return self.serializer.loads(token, salt="claim-approval", max_age=max_age)
```

**Approval flow (what happens when owner clicks "Approve" in email):**

```python
@app.route("/approve/<claim_id>", methods=["GET"])
def approve_claim_via_email(claim_id):
    """
    1. Verify the signed token from query param
    2. Load the claim from DB
    3. Check claim is still pending (not already approved/rejected)
    4. Call drive_sharing.share_folder_with_email(person_id, guest_email)
    5. Update claim: status="approved", drive_link=<shared_link>, reviewed_at=now
    6. Send approval email to guest with the Drive link
    7. Return a simple HTML page: "Approved! Sarah will receive her photos at sarah@gmail.com"
    """
    token = request.args.get("token")
    try:
        data = token_manager.verify_approval_token(token)
    except (SignatureExpired, BadSignature):
        return "This link has expired or is invalid.", 403
    
    claim = Claim.query.get(claim_id)
    if not claim or claim.status != "pending":
        return "This claim has already been processed.", 400
    
    # Trigger Drive sharing
    drive_link = share_drive_folder(claim.person_id, claim.guest_email)
    
    # Update claim
    claim.status = "approved"
    claim.drive_link = drive_link
    claim.reviewed_at = datetime.utcnow()
    db.session.commit()
    
    # Email guest
    send_approval_email(claim.guest_email, claim.guest_name, drive_link, event.name)
    
    return render_template("approved.html", claim=claim)
```

**Admin dashboard (optional, password-protected):**
```python
@app.route("/admin")
@require_admin  # checks session cookie or basic auth
def admin_dashboard():
    """
    Simple HTML page showing:
    - Pending claims (with approve/reject buttons)
    - Recently approved claims
    - Recently rejected claims
    - Basic stats (total searches, total claims, approval rate)
    """

@app.route("/admin/login", methods=["POST"])
def admin_login():
    """Password-based login. Sets a session cookie."""
```

**Admin auth (`require_admin` decorator):**
```python
def require_admin(f):
    """Check for valid admin session. Redirects to login page if not authenticated."""
    @wraps(f)
    def wrapper(*args, **kwargs):
        if not session.get("is_admin"):
            return redirect("/admin/login")
        return f(*args, **kwargs)
    return wrapper
```

---

### Agent 6: Google Drive Sharing Integration

**Goal:** When a claim is approved, share the matching person's Google Drive folder with the guest's email address.

**Location:** `portal/drive_sharing.py`

**This builds on the existing Drive integration in `frontend/app.py` but simplified for the portal's needs.** The portal doesn't upload photos — it only shares already-uploaded folders.

**Prerequisites (set up during publish/deploy):**
- Photos already uploaded to Drive via existing `face-gallery` workflow
- Drive folder IDs for each person stored in `portal_config.json` under `drive.folder_mapping`
- OAuth token (token.json) deployed to portal with Drive API access

**Implementation:**
```python
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from google.auth.transport.requests import Request
from googleapiclient.discovery import build

SCOPES = ["https://www.googleapis.com/auth/drive"]

class DriveSharer:
    def __init__(self, config: dict):
        self.folder_mapping = config["drive"]["folder_mapping"]
        self.creds = self._load_credentials(config)
        self.service = build("drive", "v3", credentials=self.creds)
    
    def _load_credentials(self, config) -> Credentials:
        """Load and refresh OAuth credentials from token.json."""
        token_path = config["drive"]["token_path"]
        creds = Credentials.from_authorized_user_file(token_path, SCOPES)
        if creds.expired and creds.refresh_token:
            creds.refresh(Request())
            # Save refreshed token
            with open(token_path, "w") as f:
                f.write(creds.to_json())
        return creds
    
    def share_folder_with_email(self, person_id: str, email: str) -> str:
        """
        Share the person's Drive folder with the given email as 'reader'.
        Returns the shareable web link.
        """
        folder_id = self.folder_mapping.get(person_id)
        if not folder_id:
            raise ValueError(f"No Drive folder mapped for {person_id}")
        
        # Create permission for the specific email
        permission = {
            "type": "user",
            "role": "reader",
            "emailAddress": email
        }
        self.service.permissions().create(
            fileId=folder_id,
            body=permission,
            sendNotificationEmail=False  # We send our own email
        ).execute()
        
        # Get the web view link
        folder = self.service.files().get(
            fileId=folder_id,
            fields="webViewLink"
        ).execute()
        
        return folder["webViewLink"]
    
    def revoke_access(self, person_id: str, email: str) -> None:
        """Revoke a guest's access to a person folder (for rejection or expiry)."""
        folder_id = self.folder_mapping.get(person_id)
        permissions = self.service.permissions().list(fileId=folder_id).execute()
        for perm in permissions.get("permissions", []):
            if perm.get("emailAddress") == email:
                self.service.permissions().delete(
                    fileId=folder_id,
                    permissionId=perm["id"]
                ).execute()
```

**Important: Updating `portal_config.json` with Drive folder IDs.**

After the owner uploads to Drive (using the existing frontend), the system needs to record which Drive folder ID maps to which person. Two approaches:

**Approach A (recommended):** Modify the existing Drive upload code in `frontend/app.py` to also write a `drive_mapping.json` file alongside `shares.json`. The `publish` command (Agent 1) then reads this file and includes the mapping in `portal_config.json`.

**Approach B:** Add a CLI command `face-gallery drive-map <sorted_folder>` that reads the existing `shares.json` and extracts folder IDs from the share URLs.

---

### Agent 7: Email Service

**Goal:** Send transactional emails for claim notifications and approvals.

**Location:** `portal/email_service.py` + `portal/templates/`

**Three email types:**

**Email 1: New claim notification (to owner)**
- Subject: "[Face Gallery] New photo request: Sarah Jones — Reunion 2026"
- Body: Guest name, email, matched person label, confidence score, photo count, representative thumbnail (inline image or link), and two buttons: [Approve] [Reject] (signed URLs)

**Email 2: Claim approved (to guest)**
- Subject: "Your photos from Reunion 2026 are ready!"
- Body: Friendly message, link to Google Drive folder, count of photos, note about how long the link will be active

**Email 3: Claim rejected (to guest)**
- Subject: "Update on your photo request from Reunion 2026"
- Body: Polite message saying the host was unable to match photos to the request, suggestion to try again with a clearer selfie

**Implementation (SMTP-based, works with Gmail app passwords):**
```python
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from jinja2 import Environment, FileSystemLoader

class EmailService:
    def __init__(self, config: dict):
        self.smtp_host = config["smtp"]["host"]
        self.smtp_port = config["smtp"]["port"]
        self.smtp_user = config["smtp"]["username"]
        self.smtp_pass = config["smtp"]["password"]
        self.from_addr = config["smtp"]["from_address"]
        self.templates = Environment(loader=FileSystemLoader("templates"))
    
    def send(self, to: str, subject: str, template_name: str, **context) -> None:
        """Render an HTML email template and send it."""
        template = self.templates.get_template(template_name)
        html_body = template.render(**context)
        
        msg = MIMEMultipart("alternative")
        msg["From"] = self.from_addr
        msg["To"] = to
        msg["Subject"] = subject
        msg.attach(MIMEText(html_body, "html"))
        
        with smtplib.SMTP(self.smtp_host, self.smtp_port) as server:
            server.starttls()
            server.login(self.smtp_user, self.smtp_pass)
            server.send_message(msg)
    
    def send_claim_notification(self, claim: Claim, event: Event, 
                                 approve_url: str, reject_url: str) -> None:
        self.send(
            to=event.admin_email,
            subject=f"[Face Gallery] New photo request: {claim.guest_name} — {event.name}",
            template_name="email_request.html",
            claim=claim, event=event,
            approve_url=approve_url, reject_url=reject_url
        )
    
    def send_approval(self, claim: Claim, event: Event, drive_link: str) -> None:
        self.send(
            to=claim.guest_email,
            subject=f"Your photos from {event.name} are ready!",
            template_name="email_approved.html",
            claim=claim, event=event, drive_link=drive_link
        )
    
    def send_rejection(self, claim: Claim, event: Event) -> None:
        self.send(
            to=claim.guest_email,
            subject=f"Update on your photo request from {event.name}",
            template_name="email_rejected.html",
            claim=claim, event=event
        )
```

**Gmail app password setup (document in README):**
1. Go to Google Account → Security → 2-Step Verification → App passwords
2. Generate an app password for "Mail"
3. Use that 16-char password in `portal_config.json`

**Alternative: SendGrid free tier (100 emails/day)**
- More reliable deliverability than SMTP
- Free tier is plenty for event-scale usage
- Implementation is a drop-in replacement (sendgrid-python library)

---

### Agent 8: Deployment & Infrastructure

**Goal:** Containerize the portal, write deployment scripts, document the full deployment process.

**Location:** `portal/Dockerfile` + `portal/docker-compose.yml` + `portal/deploy/` + `docs/deployment.md`

**Portal Dockerfile (lightweight, no PyTorch):**
```dockerfile
FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1-mesa-glx libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8080
CMD ["gunicorn", "--bind", "0.0.0.0:8080", "--workers", "2", "--timeout", "120", "app:app"]
```

**Expected image size: ~300-400MB** (vs ~2GB+ for the main app with PyTorch)

**docker-compose.yml:**
```yaml
version: "3.8"
services:
  portal:
    build: .
    ports:
      - "8080:8080"
    volumes:
      - ./data:/app/data          # Bundle data (FAISS index, metadata, thumbnails)
      - ./config:/app/config      # portal_config.json, credentials.json, token.json
    environment:
      - PORTAL_SECRET_KEY=${PORTAL_SECRET_KEY}
      - PORTAL_ADMIN_PASSWORD=${PORTAL_ADMIN_PASSWORD}
    restart: unless-stopped
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:8080/health"]
      interval: 30s
      timeout: 10s
      retries: 3

  nginx:
    image: nginx:alpine
    ports:
      - "80:80"
      - "443:443"
    volumes:
      - ./deploy/nginx.conf:/etc/nginx/conf.d/default.conf
      - ./deploy/certbot/conf:/etc/letsencrypt
      - ./deploy/certbot/www:/var/www/certbot
    depends_on:
      - portal

  certbot:
    image: certbot/certbot
    volumes:
      - ./deploy/certbot/conf:/etc/letsencrypt
      - ./deploy/certbot/www:/var/www/certbot
    entrypoint: "/bin/sh -c 'trap exit TERM; while :; do certbot renew; sleep 12h; done'"
```

**Nginx config (deploy/nginx.conf):**
```nginx
server {
    listen 80;
    server_name your-domain.com;

    location /.well-known/acme-challenge/ {
        root /var/www/certbot;
    }
    location / {
        return 301 https://$host$request_uri;
    }
}

server {
    listen 443 ssl;
    server_name your-domain.com;

    ssl_certificate /etc/letsencrypt/live/your-domain.com/fullchain.pem;
    ssl_certificate_key /etc/letsencrypt/live/your-domain.com/privkey.pem;

    client_max_body_size 10M;

    location / {
        proxy_pass http://portal:8080;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;
    }

    # Cache thumbnails aggressively
    location /thumbnails/ {
        proxy_pass http://portal:8080;
        expires 30d;
        add_header Cache-Control "public, immutable";
    }
}
```

**Deployment script (deploy/setup.sh):**
```bash
#!/bin/bash
# Run on a fresh VPS (Ubuntu 22.04)

set -e

# 1. Install Docker
curl -fsSL https://get.docker.com | sh
sudo usermod -aG docker $USER

# 2. Install Docker Compose
sudo apt-get install -y docker-compose-plugin

# 3. Set up directory structure
mkdir -p /opt/face-gallery-portal/{data,config,deploy}

# 4. Copy files (run from local machine)
# scp -r bundle/* user@vps:/opt/face-gallery-portal/data/
# scp portal_config.json credentials.json token.json user@vps:/opt/face-gallery-portal/config/

# 5. Set environment variables
echo "PORTAL_SECRET_KEY=$(openssl rand -hex 32)" > .env
echo "PORTAL_ADMIN_PASSWORD=your-chosen-password" >> .env

# 6. Get SSL certificate (first time)
# docker compose run --rm certbot certonly --webroot -w /var/www/certbot -d your-domain.com

# 7. Start everything
docker compose up -d

# 8. Verify
curl -f http://localhost:8080/health
```

**Deployment documentation (docs/deployment.md) should cover:**
1. VPS provider recommendations (DigitalOcean, Hetzner, Linode)
2. Domain setup (A record pointing to VPS IP)
3. Step-by-step deployment from zero
4. How to upload a new event bundle
5. How to rotate Drive OAuth tokens
6. Monitoring and logs (`docker compose logs -f portal`)
7. Backup strategy (just the claims.db — everything else is reproducible)
8. Teardown / cleanup after an event

---

## Integration Points (Cross-Agent Dependencies)

These are the connections between workstreams that agents need to be aware of:

```
Agent 1 (publish) ──produces──► bundle/ directory ──consumed by──► Agent 2 (portal core)
                                                                    Agent 3 (search engine)

Agent 3 (search) ──imported by──► Agent 4 (claims API, calls search in route handler)

Agent 4 (claims) ──triggers──► Agent 5 (approval, signed URLs for each claim)
                  ──triggers──► Agent 7 (email, notification on new claim)

Agent 5 (approval) ──triggers──► Agent 6 (Drive sharing, on approve)
                    ──triggers──► Agent 7 (email, approval/rejection to guest)

Agent 6 (Drive sharing) ──depends on──► Agent 1 (publish must include folder_mapping)

Agent 8 (deployment) ──wraps──► Agent 2 (portal app in Docker)
```

**Suggested build order for minimal dependencies:**
1. **Parallel first:** Agents 1, 3, 6, 7, 8 (independent modules)
2. **Then:** Agents 2, 4 (depend on Agent 3 for search, Agent 7 for email)
3. **Finally:** Agent 5 (depends on Agents 4, 6, 7)

---

## Test Deployment Checklist

Once all agents have completed their work, follow this sequence for a test deployment:

### Local Testing (before any VPS)
- [ ] Run `face-gallery sort` on a test gallery of ~50 photos
- [ ] Run `face-gallery publish` to generate a bundle
- [ ] Upload to Google Drive using existing frontend
- [ ] Note the Drive folder IDs, update portal_config.json
- [ ] Start the portal locally: `cd portal && flask run --port 8080`
- [ ] Open `http://localhost:8080` — verify event page loads
- [ ] Upload a selfie — verify face search returns correct match
- [ ] Submit a claim — verify claim appears in admin dashboard
- [ ] Approve the claim — verify Drive folder is shared with test email
- [ ] Check that approval email arrives with correct Drive link

### VPS Test Deployment
- [ ] Provision a small VPS ($5 tier, Ubuntu 22.04, 1GB RAM)
- [ ] Point a domain or subdomain at the VPS IP
- [ ] SCP the bundle + config files to the VPS
- [ ] Run `deploy/setup.sh`
- [ ] Verify HTTPS works (Let's Encrypt certificate)
- [ ] Test the full guest flow from a phone (different network)
- [ ] Test rate limiting (submit >10 searches, verify 429 response)
- [ ] Test with invalid/no-face selfie (verify graceful error)
- [ ] Test duplicate claim (same person + same email, verify rejection)
- [ ] Load test: simulate 20 concurrent searches (should handle fine)

### Security Verification
- [ ] Verify no full-res photos are accessible from the portal
- [ ] Verify signed URLs expire after 7 days
- [ ] Verify admin dashboard requires authentication
- [ ] Verify rate limiting works per-IP
- [ ] Verify HTTPS is enforced (HTTP redirects to HTTPS)
- [ ] Verify no sensitive data in portal responses (no embeddings, no file paths)

---

## Files to Modify in Existing Codebase

These changes touch the existing codebase (not just new files):

1. **`backend/src/face_search/cli/main.py`** — Add `publish` command
2. **`backend/src/face_search/__init__.py`** — Export publish function
3. **`frontend/app.py`** — After Drive upload, write `drive_mapping.json` with folder IDs
4. **`pyproject.toml` (root)** — Add portal as optional dependency group
5. **`README.md`** — Add portal section to documentation
6. **`docker-compose.yml` (root)** — Add portal service option

---

## Future Enhancements (Not in This Sprint)

- **Cloudflare R2 delivery backend** — Replace Drive with signed R2 URLs for download
- **Auto-approve by confidence threshold** — Skip manual review for high-confidence matches
- **Guest invite list** — Pre-register guest emails, auto-approve if email matches
- **Multi-event support** — One portal instance, multiple events with different slugs
- **Analytics dashboard** — Track: searches, claims, approval rate, popular times
- **Expiring access** — Auto-revoke Drive permissions after N days
- **QR code generation** — Print QR codes linking to the portal for physical event signage
