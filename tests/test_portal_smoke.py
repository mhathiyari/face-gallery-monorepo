"""Smoke tests for the standalone portal Flask application."""

from __future__ import annotations

import sys
from pathlib import Path

_repo_root = Path(__file__).resolve().parent.parent
if str(_repo_root) not in sys.path:
    sys.path.insert(0, str(_repo_root))
_backend_src = _repo_root / "backend" / "src"
if str(_backend_src) not in sys.path:
    sys.path.insert(0, str(_backend_src))

from face_search.publish import publish_collection
from portal.app import create_app


def _make_sorted_collection(tmp_path: Path) -> Path:
    from PIL import Image
    import json

    sorted_dir = tmp_path / "sorted"
    collection_dir = sorted_dir / "collections" / "image_sorter"
    source_dir = tmp_path / "source"

    collection_dir.mkdir(parents=True)
    source_dir.mkdir(parents=True)
    people = [
        ("person_000", "Guest", "guest.jpg", (90, 40, 140), {"x1": 40, "y1": 40, "x2": 160, "y2": 180}),
        ("person_001", "Host", "host.jpg", (40, 110, 90), {"x1": 30, "y1": 50, "x2": 170, "y2": 210}),
    ]
    labels = {}

    for person_id, label, filename, color, bbox in people:
        person_dir = sorted_dir / person_id
        person_dir.mkdir(parents=True)
        image_path = source_dir / filename
        Image.new("RGB", (240, 240), color=color).save(image_path)
        (person_dir / filename).symlink_to(image_path)
        (person_dir / ".representative.json").write_text(
            json.dumps(
                {
                    "image_path": str(image_path),
                    "bbox": bbox,
                }
            ),
            encoding="utf-8",
        )
        labels[person_id] = label

    (collection_dir / "index.faiss").write_bytes(b"faiss-index")
    (collection_dir / "metadata.db").write_bytes(b"sqlite-db")
    (sorted_dir / "labels.json").write_text(json.dumps(labels, indent=2), encoding="utf-8")
    return sorted_dir


def test_portal_app_serves_shell_and_bundle_summary(tmp_path: Path) -> None:
    sorted_dir = _make_sorted_collection(tmp_path)
    bundle_dir = tmp_path / "bundle"
    publish_collection(
        sorted_dir,
        bundle_dir,
        event_name="Spring Picnic",
        event_date="2026-04-12",
    )

    app = create_app(bundle_dir)
    app.config["TESTING"] = True

    with app.test_client() as client:
        index_response = client.get("/")
        assert index_response.status_code == 200
        assert b"Face Gallery Portal" in index_response.data
        assert b"Review claim requests" not in index_response.data
        assert b"Selected selfie preview" in index_response.data
        assert b"Your request is in review" in index_response.data

        admin_response = client.get("/admin")
        assert admin_response.status_code == 200
        assert b"Review claim requests" in admin_response.data
        assert b"Admin token" in admin_response.data

        health_response = client.get("/api/health")
        assert health_response.status_code == 200
        assert health_response.get_json()["status"] == "ok"

        config_response = client.get("/api/config")
        assert config_response.status_code == 200
        payload = config_response.get_json()
        assert payload["event_name"] == "Spring Picnic"
        assert payload["collection_id"] == "image_sorter"
        assert payload["has_labels"] is True

        event_response = client.get("/api/event")
        assert event_response.status_code == 200
        event_payload = event_response.get_json()
        assert event_payload["published_people_count"] == 2
        assert [person["label"] for person in event_payload["people"]] == ["Guest", "Host"]
        assert event_payload["people"][0]["thumbnail_url"] == "/api/thumbnails/person_000"

        thumbnail_response = client.get("/api/thumbnails/person_000")
        assert thumbnail_response.status_code == 200
        assert thumbnail_response.mimetype == "image/webp"

        missing_thumbnail_response = client.get("/api/thumbnails/person_999")
        assert missing_thumbnail_response.status_code == 404
