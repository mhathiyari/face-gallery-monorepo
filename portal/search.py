from __future__ import annotations

import json
import os
from io import BytesIO
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from PIL import Image

from face_search.storage.metadata_db import MetadataStore


class EmbeddingProvider(Protocol):
    def embed(self, image_bytes: bytes) -> np.ndarray:
        """Return a query embedding for an uploaded image."""


class UnconfiguredEmbeddingProvider:
    def embed(self, image_bytes: bytes) -> np.ndarray:
        raise RuntimeError("Portal embedding provider is not configured yet")


class InsightFaceEmbeddingProvider:
    def __init__(
        self,
        model_root: str | Path,
        *,
        model_name: str = "buffalo_l",
        det_size: tuple[int, int] = (640, 640),
    ) -> None:
        self.model_root = Path(model_root).expanduser().resolve()
        self.model_name = model_name
        self.det_size = det_size
        self._app: Any | None = None

    def embed(self, image_bytes: bytes) -> np.ndarray:
        image = self._decode_image(image_bytes)
        app = self._ensure_app()
        faces = app.get(image)
        if not faces:
            raise ValueError("No face detected in uploaded image")

        best_face = max(faces, key=lambda face: float(getattr(face, "det_score", 0.0)))
        embedding = np.asarray(best_face.embedding, dtype=np.float32).reshape(-1)
        if embedding.size == 0:
            raise ValueError("Face embedding was empty")
        return embedding

    def _ensure_app(self) -> Any:
        if self._app is not None:
            return self._app

        os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")
        os.environ.setdefault("XDG_CACHE_HOME", "/tmp/cache")

        from insightface.app import FaceAnalysis

        app = FaceAnalysis(
            name=self.model_name,
            root=str(self.model_root),
            allowed_modules=["detection", "recognition"],
            providers=["CPUExecutionProvider"],
        )
        app.prepare(ctx_id=-1, det_size=self.det_size)
        self._app = app
        return app

    @staticmethod
    def _decode_image(image_bytes: bytes) -> np.ndarray:
        with Image.open(BytesIO(image_bytes)) as image:
            rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
        return rgb[:, :, ::-1].copy()


@dataclass(frozen=True)
class SearchMatch:
    person_id: str
    label: str
    distance: float
    score: float
    hit_count: int
    thumbnail_url: str


class BundleSearchEngine:
    def __init__(
        self,
        bundle_dir: str | Path,
        *,
        embedding_provider: EmbeddingProvider | None = None,
        collection_id: str = "image_sorter",
    ) -> None:
        bundle_path = Path(bundle_dir).expanduser().resolve()
        self.bundle_dir = bundle_path
        self.collection_id = collection_id
        self.embedding_provider = embedding_provider or UnconfiguredEmbeddingProvider()
        self.labels = _load_labels(bundle_path / "labels.json")

        try:
            import faiss
        except ImportError as exc:
            raise RuntimeError(
                "FAISS is required for portal search. Install faiss-cpu or faiss-gpu."
            ) from exc

        self._faiss = faiss
        self.index = faiss.read_index(str(bundle_path / "index.faiss"))
        self.metadata = MetadataStore(str(bundle_path / "metadata.db"), collection_id=collection_id)
        self.dimension = int(self.index.d)

    def search_bytes(
        self,
        image_bytes: bytes,
        *,
        k: int = 20,
        max_people: int = 5,
    ) -> list[SearchMatch]:
        query_embedding = self.embedding_provider.embed(image_bytes)
        query = np.asarray(query_embedding, dtype=np.float32).reshape(-1)
        if query.shape[0] != self.dimension:
            raise ValueError(
                f"Query dimension {query.shape[0]} does not match index dimension {self.dimension}"
            )

        if self.index.ntotal == 0:
            return []

        distances, indices = self.index.search(query.reshape(1, -1), min(k, self.index.ntotal))
        grouped: dict[str, dict[str, Any]] = {}

        for distance, index in zip(distances[0], indices[0]):
            if int(index) < 0:
                continue

            face = self.metadata.get_face_by_index(int(index))
            if face is None or face.deleted or face.cluster_id is None or face.cluster_id < 0:
                continue

            person_id = f"person_{int(face.cluster_id):03d}"
            existing = grouped.get(person_id)
            numeric_distance = float(distance)
            if existing is None:
                grouped[person_id] = {
                    "best_distance": numeric_distance,
                    "hit_count": 1,
                }
            else:
                existing["hit_count"] += 1
                if numeric_distance < existing["best_distance"]:
                    existing["best_distance"] = numeric_distance

        ordered = sorted(
            grouped.items(),
            key=lambda item: (item[1]["best_distance"], -item[1]["hit_count"], item[0]),
        )[:max_people]

        return [
            SearchMatch(
                person_id=person_id,
                label=self.labels.get(person_id, person_id),
                distance=payload["best_distance"],
                score=_distance_to_score(payload["best_distance"]),
                hit_count=payload["hit_count"],
                thumbnail_url=f"/api/thumbnails/{person_id}",
            )
            for person_id, payload in ordered
        ]


def _load_labels(labels_path: Path) -> dict[str, str]:
    if not labels_path.is_file():
        return {}

    payload = json.loads(labels_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        return {}

    return {str(key): str(value) for key, value in payload.items()}


def _distance_to_score(distance: float) -> float:
    return float(1.0 / (1.0 + max(distance, 0.0)))


def get_default_embedding_provider() -> EmbeddingProvider:
    repo_root = Path(__file__).resolve().parent.parent
    model_root = repo_root / "portal"
    model_dir = model_root / "models" / "buffalo_l"
    if model_dir.is_dir():
        return InsightFaceEmbeddingProvider(model_root)
    return UnconfiguredEmbeddingProvider()
