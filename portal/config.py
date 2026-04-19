from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any


DEFAULT_BUNDLE_DIR_ENV = "FACE_GALLERY_PORTAL_BUNDLE"
DEFAULT_ADMIN_TOKEN_ENV = "FACE_GALLERY_PORTAL_ADMIN_TOKEN"


@dataclass(frozen=True)
class PortalConfig:
    bundle_dir: Path
    portal_config: dict[str, Any]

    @property
    def event_name(self) -> str:
        return str(self.portal_config.get("event_name", "Face Gallery Portal"))

    @property
    def event_date(self) -> str | None:
        value = self.portal_config.get("event_date")
        return str(value) if value is not None else None

    @property
    def admin_token(self) -> str | None:
        env_value = os.environ.get(DEFAULT_ADMIN_TOKEN_ENV)
        if env_value:
            return env_value
        value = self.portal_config.get("admin_token")
        return str(value) if value is not None else None


def resolve_bundle_dir(bundle_dir: str | Path | None = None) -> Path:
    if bundle_dir is None:
        env_value = os.environ.get(DEFAULT_BUNDLE_DIR_ENV)
        if not env_value:
            raise RuntimeError(
                "Portal bundle directory is not configured. "
                f"Set {DEFAULT_BUNDLE_DIR_ENV} or pass bundle_dir explicitly."
            )
        bundle_dir = env_value

    resolved = Path(bundle_dir).expanduser().resolve()
    if not resolved.is_dir():
        raise FileNotFoundError(f"Portal bundle directory not found: {resolved}")
    return resolved


def load_portal_config(bundle_dir: str | Path | None = None) -> PortalConfig:
    resolved_bundle_dir = resolve_bundle_dir(bundle_dir)
    config_path = resolved_bundle_dir / "portal_config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"Portal config not found: {config_path}")

    payload = json.loads(config_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("portal_config.json must contain a JSON object")

    return PortalConfig(bundle_dir=resolved_bundle_dir, portal_config=payload)
