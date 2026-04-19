"""Tests for guest claim submission and admin moderation endpoints."""

from __future__ import annotations

import io
import json
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image

_repo_root = Path(__file__).resolve().parent.parent
if str(_repo_root) not in sys.path:
    sys.path.insert(0, str(_repo_root))
_backend_src = _repo_root / "backend" / "src"
if str(_backend_src) not in sys.path:
    sys.path.insert(0, str(_backend_src))

import faiss

from face_search.publish import publish_collection
from face_search.storage.metadata_db import MetadataStore
from portal.app import create_app


class SolidColorEmbeddingProvider:
    def embed(self, image_bytes: bytes) -> np.ndarray:
        with Image.open(io.BytesIO(image_bytes)) as image:
            rgb = np.asarray(image.convert("RGB"), dtype=np.float32)
        vector = np.array([rgb.mean() / 255.0, 0.0, 0.0, 0.0], dtype=np.float32)
        return vector


class RecordingEmailService:
    def __init__(self) -> None:
        self.messages: list[dict[str, str]] = []

    def send(self, *, to_address: str, subject: str, text_body: str) -> None:
        self.messages.append(
            {"to_address": to_address, "subject": subject, "text_body": text_body}
        )


class RecordingDriveSharingService:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []

    def share_person_folder(self, person_id: str, guest_email: str) -> str:
        self.calls.append((person_id, guest_email))
        return f"https://drive.google.com/drive/folders/demo-{person_id}"


def _make_searchable_sorted_collection(tmp_path: Path) -> Path:
    sorted_dir = tmp_path / "sorted"
    collection_dir = sorted_dir / "collections" / "image_sorter"
    source_dir = tmp_path / "source"
    collection_dir.mkdir(parents=True)
    source_dir.mkdir(parents=True)

    person_dir = sorted_dir / "person_000"
    person_dir.mkdir(parents=True)
    image_path = source_dir / "ruby.jpg"
    Image.new("RGB", (220, 220), color=(250, 20, 20)).save(image_path)
    (person_dir / "ruby.jpg").symlink_to(image_path)
    bbox = {"x1": 40, "y1": 30, "x2": 160, "y2": 180}
    (person_dir / ".representative.json").write_text(
        json.dumps({"image_path": str(image_path), "bbox": bbox}),
        encoding="utf-8",
    )

    index = faiss.IndexFlatL2(4)
    embedding = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    index.add(embedding.reshape(1, -1))
    faiss.write_index(index, str(collection_dir / "index.faiss"))

    metadata = MetadataStore(str(collection_dir / "metadata.db"), collection_id="image_sorter")
    face_id = metadata.add_face(
        image_path=str(image_path),
        bbox=bbox,
        embedding=embedding,
        embedding_index=0,
        confidence=0.99,
    )
    metadata.update_cluster_assignments({face_id: 0})
    (sorted_dir / "labels.json").write_text(json.dumps({"person_000": "Ruby"}, indent=2), encoding="utf-8")
    return sorted_dir


def test_guest_claim_submission_and_admin_approval(tmp_path: Path) -> None:
    sorted_dir = _make_searchable_sorted_collection(tmp_path)
    bundle_dir = tmp_path / "bundle"
    publish_collection(sorted_dir, bundle_dir, event_name="Claim Test")

    previous_token = os.environ.get("FACE_GALLERY_PORTAL_ADMIN_TOKEN")
    os.environ["FACE_GALLERY_PORTAL_ADMIN_TOKEN"] = "secret-token"
    try:
        email_service = RecordingEmailService()
        drive_service = RecordingDriveSharingService()
        config_path = bundle_dir / "portal_config.json"
        config = json.loads(config_path.read_text(encoding="utf-8"))
        config["admin_email"] = "owner@example.com"
        config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")

        app = create_app(
            bundle_dir,
            embedding_provider=SolidColorEmbeddingProvider(),
            email_service=email_service,
            drive_sharing_service=drive_service,
        )
        app.config["TESTING"] = True

        with app.test_client() as client:
            claim_response = client.post(
                "/api/claims",
                json={
                    "person_id": "person_000",
                    "name": "Ada Guest",
                    "email": "ada@example.com",
                    "message": "Please share my photos",
                },
            )
            assert claim_response.status_code == 201
            claim_payload = claim_response.get_json()["claim"]
            assert claim_payload["status"] == "pending"
            assert claim_payload["person_id"] == "person_000"
            assert email_service.messages[0]["to_address"] == "owner@example.com"
            assert "New claim request" in email_service.messages[0]["subject"]

            unauthorized_response = client.get("/api/admin/claims")
            assert unauthorized_response.status_code == 401

            list_response = client.get(
                "/api/admin/claims",
                headers={"X-Admin-Token": "secret-token"},
            )
            assert list_response.status_code == 200
            claims = list_response.get_json()["claims"]
            assert len(claims) == 1
            assert claims[0]["email"] == "ada@example.com"

            approve_response = client.post(
                f"/api/admin/claims/{claim_payload['claim_id']}/approve",
                headers={"X-Admin-Token": "secret-token"},
                json={
                    "decision_note": "Manual approval",
                },
            )
            assert approve_response.status_code == 200
            approved_claim = approve_response.get_json()["claim"]
            assert approved_claim["status"] == "approved"
            assert approved_claim["share_url"] == "https://drive.google.com/drive/folders/demo-person_000"
            assert drive_service.calls == [("person_000", "ada@example.com")]
            assert email_service.messages[-1]["to_address"] == "ada@example.com"
            assert "photos are ready" in email_service.messages[-1]["subject"]

            pending_response = client.get(
                "/api/admin/claims?status=pending",
                headers={"X-Admin-Token": "secret-token"},
            )
            assert pending_response.status_code == 200
            assert pending_response.get_json()["claims"] == []
    finally:
        if previous_token is None:
            os.environ.pop("FACE_GALLERY_PORTAL_ADMIN_TOKEN", None)
        else:
            os.environ["FACE_GALLERY_PORTAL_ADMIN_TOKEN"] = previous_token


def test_claim_submission_rejects_invalid_input(tmp_path: Path) -> None:
    sorted_dir = _make_searchable_sorted_collection(tmp_path)
    bundle_dir = tmp_path / "bundle"
    publish_collection(sorted_dir, bundle_dir, event_name="Claim Test")

    app = create_app(bundle_dir, embedding_provider=SolidColorEmbeddingProvider())
    app.config["TESTING"] = True

    with app.test_client() as client:
        response = client.post(
            "/api/claims",
            json={"person_id": "person_999", "name": "", "email": "invalid"},
        )

    assert response.status_code == 400
    assert "person_id" in response.get_json()["error"] or "name" in response.get_json()["error"] or "email" in response.get_json()["error"]


def test_admin_rejection_sends_guest_email(tmp_path: Path) -> None:
    sorted_dir = _make_searchable_sorted_collection(tmp_path)
    bundle_dir = tmp_path / "bundle"
    publish_collection(sorted_dir, bundle_dir, event_name="Claim Test")

    previous_token = os.environ.get("FACE_GALLERY_PORTAL_ADMIN_TOKEN")
    os.environ["FACE_GALLERY_PORTAL_ADMIN_TOKEN"] = "secret-token"
    try:
        email_service = RecordingEmailService()
        app = create_app(
            bundle_dir,
            embedding_provider=SolidColorEmbeddingProvider(),
            email_service=email_service,
            drive_sharing_service=RecordingDriveSharingService(),
        )
        app.config["TESTING"] = True

        with app.test_client() as client:
            claim_response = client.post(
                "/api/claims",
                json={
                    "person_id": "person_000",
                    "name": "Ada Guest",
                    "email": "ada@example.com",
                },
            )
            claim_id = claim_response.get_json()["claim"]["claim_id"]
            reject_response = client.post(
                f"/api/admin/claims/{claim_id}/reject",
                headers={"X-Admin-Token": "secret-token"},
                json={"decision_note": "Could not confirm identity"},
            )

        assert reject_response.status_code == 200
        assert reject_response.get_json()["claim"]["status"] == "rejected"
        assert email_service.messages[-1]["to_address"] == "ada@example.com"
        assert "declined" in email_service.messages[-1]["text_body"]
    finally:
        if previous_token is None:
            os.environ.pop("FACE_GALLERY_PORTAL_ADMIN_TOKEN", None)
        else:
            os.environ["FACE_GALLERY_PORTAL_ADMIN_TOKEN"] = previous_token
