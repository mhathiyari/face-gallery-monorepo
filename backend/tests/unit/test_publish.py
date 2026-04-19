from __future__ import annotations

import json
from pathlib import Path

from click.testing import CliRunner
from PIL import Image

from face_search.cli.main import cli
from face_search.publish import publish_collection


def _make_sorted_collection(tmp_path: Path) -> tuple[Path, Path]:
    sorted_dir = tmp_path / "sorted"
    collection_dir = sorted_dir / "collections" / "image_sorter"
    person_dir = sorted_dir / "person_000"
    source_dir = tmp_path / "source"

    collection_dir.mkdir(parents=True)
    person_dir.mkdir(parents=True)
    source_dir.mkdir(parents=True)

    image_path = source_dir / "guest.jpg"
    Image.new("RGB", (300, 220), color=(120, 80, 40)).save(image_path)

    (person_dir / "guest.jpg").symlink_to(image_path)
    (person_dir / ".representative.json").write_text(
        json.dumps(
            {
                "image_path": str(image_path),
                "bbox": {"x1": 60, "y1": 40, "x2": 180, "y2": 160},
            }
        ),
        encoding="utf-8",
    )
    (collection_dir / "index.faiss").write_bytes(b"faiss-index")
    (collection_dir / "metadata.db").write_bytes(b"sqlite-db")
    (sorted_dir / "labels.json").write_text(
        json.dumps({"person_000": "Guest"}, indent=2),
        encoding="utf-8",
    )

    return sorted_dir, image_path


def test_publish_collection_exports_bundle_contract(tmp_path: Path) -> None:
    sorted_dir, image_path = _make_sorted_collection(tmp_path)
    bundle_dir = tmp_path / "bundle"

    result = publish_collection(
        sorted_dir,
        bundle_dir,
        event_name="Family Reunion",
        event_date="2026-04-10",
        thumbnail_size=240,
    )

    assert result.bundle_dir == bundle_dir.resolve()
    assert result.source_image_count == 1
    assert result.labels_written is True
    assert result.thumbnails_written == 1

    assert (bundle_dir / "index.faiss").read_bytes() == b"faiss-index"
    assert (bundle_dir / "metadata.db").read_bytes() == b"sqlite-db"
    assert (bundle_dir / "thumbnails").is_dir()
    thumbnail_path = bundle_dir / "thumbnails" / "person_000.webp"
    assert thumbnail_path.is_file()

    with Image.open(thumbnail_path) as thumbnail:
        assert thumbnail.size == (240, 240)

    labels = json.loads((bundle_dir / "labels.json").read_text(encoding="utf-8"))
    assert labels == {"person_000": "Guest"}

    portal_config = json.loads((bundle_dir / "portal_config.json").read_text(encoding="utf-8"))
    assert portal_config["event_name"] == "Family Reunion"
    assert portal_config["event_date"] == "2026-04-10"
    assert portal_config["collection_id"] == "image_sorter"
    assert portal_config["drive"]["folder_mapping"] == {}
    assert portal_config["portal_settings"]["thumbnail_size"] == 240
    assert portal_config["source_images"] == [str(image_path.resolve())]


def test_publish_collection_writes_empty_labels_when_missing(tmp_path: Path) -> None:
    sorted_dir, _ = _make_sorted_collection(tmp_path)
    (sorted_dir / "labels.json").unlink()

    bundle_dir = tmp_path / "bundle"
    result = publish_collection(sorted_dir, bundle_dir, event_name="No Labels")

    assert result.labels_written is False
    labels = json.loads((bundle_dir / "labels.json").read_text(encoding="utf-8"))
    assert labels == {}


def test_publish_collection_skips_thumbnail_when_representative_missing(tmp_path: Path) -> None:
    sorted_dir, _ = _make_sorted_collection(tmp_path)
    (sorted_dir / "person_000" / ".representative.json").unlink()

    bundle_dir = tmp_path / "bundle"
    result = publish_collection(sorted_dir, bundle_dir, event_name="No Representative")

    assert result.thumbnails_written == 0
    assert not (bundle_dir / "thumbnails" / "person_000.webp").exists()


def test_publish_collection_skips_thumbnail_when_source_image_missing(tmp_path: Path) -> None:
    sorted_dir, image_path = _make_sorted_collection(tmp_path)
    image_path.unlink()

    bundle_dir = tmp_path / "bundle"
    result = publish_collection(sorted_dir, bundle_dir, event_name="Missing Image")

    assert result.thumbnails_written == 0
    assert not (bundle_dir / "thumbnails" / "person_000.webp").exists()


def test_publish_cli_invokes_export(tmp_path: Path) -> None:
    sorted_dir, image_path = _make_sorted_collection(tmp_path)
    bundle_dir = tmp_path / "bundle"

    runner = CliRunner()
    cli_result = runner.invoke(
        cli,
        [
            "publish",
            str(sorted_dir),
            str(bundle_dir),
            "--event-name",
            "Portal Launch",
            "--event-date",
            "2026-04-11",
            "--thumbnail-size",
            "180",
        ],
    )

    assert cli_result.exit_code == 0, cli_result.output
    assert "Published portal bundle" in cli_result.output
    assert "Generated 1 representative thumbnails" in cli_result.output

    portal_config = json.loads((bundle_dir / "portal_config.json").read_text(encoding="utf-8"))
    assert portal_config["event_name"] == "Portal Launch"
    assert portal_config["source_images"] == [str(image_path.resolve())]
