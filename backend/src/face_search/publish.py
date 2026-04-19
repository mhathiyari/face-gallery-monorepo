from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

from PIL import Image


COLLECTION_ID = "image_sorter"


@dataclass(frozen=True)
class PublishResult:
    bundle_dir: Path
    source_image_count: int
    labels_written: bool
    thumbnails_written: int


def publish_collection(
    sorted_folder: str | Path,
    bundle_output: str | Path,
    *,
    event_name: str,
    event_date: str | None = None,
    thumbnail_size: int = 200,
) -> PublishResult:
    """Package a sorted collection into a portal-ready bundle directory."""
    if thumbnail_size <= 0:
        raise ValueError("thumbnail_size must be positive")

    sorted_path = Path(sorted_folder).expanduser().resolve()
    bundle_dir = Path(bundle_output).expanduser().resolve()

    if not sorted_path.is_dir():
        raise FileNotFoundError(f"Sorted folder not found: {sorted_path}")

    collection_dir = sorted_path / "collections" / COLLECTION_ID
    index_path = collection_dir / "index.faiss"
    metadata_path = collection_dir / "metadata.db"

    _require_file(index_path)
    _require_file(metadata_path)

    bundle_dir.mkdir(parents=True, exist_ok=True)
    thumbnails_dir = bundle_dir / "thumbnails"
    thumbnails_dir.mkdir(exist_ok=True)

    shutil.copy2(index_path, bundle_dir / "index.faiss")
    shutil.copy2(metadata_path, bundle_dir / "metadata.db")

    labels_path = sorted_path / "labels.json"
    labels_payload = _load_labels(labels_path)
    (bundle_dir / "labels.json").write_text(
        json.dumps(labels_payload, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    thumbnails_written = _generate_representative_thumbnails(
        sorted_path,
        thumbnails_dir,
        thumbnail_size,
    )
    source_images = _collect_source_images(sorted_path)
    portal_config = _build_portal_config(
        event_name=event_name,
        event_date=event_date,
        thumbnail_size=thumbnail_size,
        source_images=source_images,
    )
    (bundle_dir / "portal_config.json").write_text(
        json.dumps(portal_config, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    return PublishResult(
        bundle_dir=bundle_dir,
        source_image_count=len(source_images),
        labels_written=labels_path.exists(),
        thumbnails_written=thumbnails_written,
    )


def _require_file(path: Path) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Required file not found: {path}")


def _load_labels(labels_path: Path) -> dict[str, str]:
    if not labels_path.exists():
        return {}

    payload = json.loads(labels_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("labels.json must contain a JSON object")

    return {str(key): str(value) for key, value in payload.items()}


def _collect_source_images(sorted_path: Path) -> list[str]:
    source_images: set[str] = set()

    for person_dir in sorted(p for p in sorted_path.iterdir() if p.is_dir() and p.name.startswith("person_")):
        for child in person_dir.iterdir():
            if child.name.startswith(".") or child.is_dir():
                continue
            resolved = child.resolve(strict=False)
            source_images.add(str(resolved))

    return sorted(source_images)


def _generate_representative_thumbnails(
    sorted_path: Path,
    thumbnails_dir: Path,
    thumbnail_size: int,
) -> int:
    written = 0

    for person_dir in sorted(p for p in sorted_path.iterdir() if p.is_dir() and p.name.startswith("person_")):
        rep_path = person_dir / ".representative.json"
        if not rep_path.is_file():
            continue

        try:
            rep_payload = json.loads(rep_path.read_text(encoding="utf-8"))
            image_path = Path(rep_payload["image_path"]).expanduser()
            bbox = rep_payload["bbox"]
            thumb = _build_thumbnail(image_path, bbox, thumbnail_size)
        except (json.JSONDecodeError, KeyError, OSError, ValueError):
            continue

        output_path = thumbnails_dir / f"{person_dir.name}.webp"
        thumb.save(output_path, format="WEBP", quality=85)
        written += 1

    return written


def _build_thumbnail(image_path: Path, bbox: dict[str, Any], thumbnail_size: int) -> Image.Image:
    with Image.open(image_path) as image:
        source = image.convert("RGB")

        x1 = int(float(bbox["x1"]))
        y1 = int(float(bbox["y1"]))
        x2 = int(float(bbox["x2"]))
        y2 = int(float(bbox["y2"]))
        if x2 <= x1 or y2 <= y1:
            raise ValueError("Invalid bounding box")

        crop_box = _expand_crop_box((x1, y1, x2, y2), source.size)
        cropped = source.crop(crop_box)
        return cropped.resize((thumbnail_size, thumbnail_size), Image.Resampling.LANCZOS)


def _expand_crop_box(
    bbox: tuple[int, int, int, int],
    image_size: tuple[int, int],
) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = bbox
    width = x2 - x1
    height = y2 - y1
    pad_x = int(width * 0.3)
    pad_y = int(height * 0.3)
    image_width, image_height = image_size

    return (
        max(0, x1 - pad_x),
        max(0, y1 - pad_y),
        min(image_width, x2 + pad_x),
        min(image_height, y2 + pad_y),
    )


def _build_portal_config(
    *,
    event_name: str,
    event_date: str | None,
    thumbnail_size: int,
    source_images: list[str],
) -> dict[str, Any]:
    final_event_date = event_date or date.today().isoformat()
    return {
        "collection_id": COLLECTION_ID,
        "drive": {
            "folder_mapping": {},
        },
        "event_date": final_event_date,
        "event_name": event_name,
        "portal_settings": {
            "captcha_enabled": True,
            "claims_per_ip_per_hour": 3,
            "searches_per_ip_per_hour": 10,
            "thumbnail_size": thumbnail_size,
        },
        "source_images": source_images,
    }
