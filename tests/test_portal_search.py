"""Tests for the portal search API and bundle-backed FAISS lookup."""

from __future__ import annotations

import io
import json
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
        mean = rgb.mean(axis=(0, 1)) / 255.0
        vector = np.array([mean[0], mean[1], mean[2], 0.0], dtype=np.float32)
        norm = np.linalg.norm(vector)
        return vector if norm == 0 else vector / norm


def _make_searchable_sorted_collection(tmp_path: Path) -> Path:
    sorted_dir = tmp_path / "sorted"
    collection_dir = sorted_dir / "collections" / "image_sorter"
    source_dir = tmp_path / "source"
    collection_dir.mkdir(parents=True)
    source_dir.mkdir(parents=True)

    people = [
        (
            "person_000",
            "Ruby",
            "ruby.jpg",
            (250, 20, 20),
            np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
            {"x1": 40, "y1": 30, "x2": 160, "y2": 180},
        ),
        (
            "person_001",
            "Emerald",
            "emerald.jpg",
            (20, 220, 20),
            np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32),
            {"x1": 35, "y1": 35, "x2": 170, "y2": 190},
        ),
    ]

    index = faiss.IndexFlatL2(4)
    metadata = MetadataStore(str(collection_dir / "metadata.db"), collection_id="image_sorter")
    cluster_updates: dict[int, int] = {}
    labels: dict[str, str] = {}

    for cluster_id, (person_id, label, filename, color, embedding, bbox) in enumerate(people):
        person_dir = sorted_dir / person_id
        person_dir.mkdir(parents=True)

        image_path = source_dir / filename
        Image.new("RGB", (220, 220), color=color).save(image_path)
        (person_dir / filename).symlink_to(image_path)
        (person_dir / ".representative.json").write_text(
            json.dumps({"image_path": str(image_path), "bbox": bbox}),
            encoding="utf-8",
        )

        index.add(embedding.reshape(1, -1))
        face_id = metadata.add_face(
            image_path=str(image_path),
            bbox=bbox,
            embedding=embedding,
            embedding_index=cluster_id,
            confidence=0.99,
        )
        cluster_updates[face_id] = cluster_id
        labels[person_id] = label

    metadata.update_cluster_assignments(cluster_updates)
    faiss.write_index(index, str(collection_dir / "index.faiss"))
    (sorted_dir / "labels.json").write_text(json.dumps(labels, indent=2), encoding="utf-8")
    return sorted_dir


def test_portal_search_returns_best_matching_person(tmp_path: Path) -> None:
    sorted_dir = _make_searchable_sorted_collection(tmp_path)
    bundle_dir = tmp_path / "bundle"
    publish_collection(
        sorted_dir,
        bundle_dir,
        event_name="Search Test",
        event_date="2026-04-12",
    )

    app = create_app(bundle_dir, embedding_provider=SolidColorEmbeddingProvider())
    app.config["TESTING"] = True

    upload_image = io.BytesIO()
    Image.new("RGB", (120, 120), color=(240, 15, 15)).save(upload_image, format="JPEG")
    upload_image.seek(0)

    with app.test_client() as client:
        response = client.post(
            "/api/search",
            data={"file": (upload_image, "selfie.jpg")},
            content_type="multipart/form-data",
        )

    assert response.status_code == 200
    payload = response.get_json()
    assert payload["match_count"] >= 1
    assert payload["matches"][0]["person_id"] == "person_000"
    assert payload["matches"][0]["label"] == "Ruby"
    assert payload["matches"][0]["thumbnail_url"] == "/api/thumbnails/person_000"
    assert payload["matches"][0]["score"] > 0.5


def test_portal_search_returns_400_without_file(tmp_path: Path) -> None:
    sorted_dir = _make_searchable_sorted_collection(tmp_path)
    bundle_dir = tmp_path / "bundle"
    publish_collection(sorted_dir, bundle_dir, event_name="Search Test")

    app = create_app(bundle_dir, embedding_provider=SolidColorEmbeddingProvider())
    app.config["TESTING"] = True

    with app.test_client() as client:
        response = client.post("/api/search", data={}, content_type="multipart/form-data")

    assert response.status_code == 400
    assert "file" in response.get_json()["error"]
