"""
Configuration loader for Face Gallery frontend.
Loads from unified config in ../config/ directory or ~/.face-gallery/.
"""

import json
import os
from pathlib import Path
from typing import Any

# Try to import canonical path resolution from the installed package.
# Falls back gracefully when face_search is not installed (e.g. raw dev mode
# without pip install -e).
try:
    from face_search.paths import (
        get_config_path as _pkg_config_path,
        get_data_home as _pkg_data_home,
        get_default_collections_dir as _pkg_collections_dir,
        get_default_photos_dir as _pkg_photos_dir,
        get_repo_root as _pkg_repo_root,
        get_uploads_dir as _pkg_uploads_dir,
    )
    _HAS_PATHS = True
except ImportError:
    _HAS_PATHS = False


def load_config():
    """
    Load configuration from config/config.json.
    Falls back to config.example.json if config.json doesn't exist.
    """
    repo_config_path = Path(__file__).parent.parent / "config" / "config.json"

    # Try to find config directory.
    # Prefer repo-local config in development so local edits in the workspace
    # take effect immediately. Fall back to the canonical package data home
    # path for installed usage.
    config_paths = [
        Path("/app/config/config.json"),  # Docker path
        repo_config_path,  # Repo/dev mode
        Path.home() / "face-gallery" / "config" / "config.json",  # Alternative
    ]
    if _HAS_PATHS:
        config_paths.append(_pkg_config_path())

    example_paths = [
        Path("/app/config/config.example.json"),
        repo_config_path.parent / "config.example.json",
    ]

    # Try to load config.json
    for config_path in config_paths:
        if config_path.exists():
            with open(config_path, 'r') as f:
                config = json.load(f)
            print(f"[CONFIG] Loaded config from: {config_path}")
            config = _apply_local_overrides(config, config_path.parent)
            return _process_config(config)

    # Fall back to example config
    for example_path in example_paths:
        if example_path.exists():
            with open(example_path, 'r') as f:
                config = json.load(f)
            print(f"[CONFIG] Using example config from: {example_path}")
            print("[CONFIG] WARNING: Copy config.example.json to config.json and customize it!")
            config = _apply_local_overrides(config, example_path.parent)
            return _process_config(config)

    # No config found, return defaults
    print("[CONFIG] WARNING: No config file found, using defaults")
    config = get_default_config()
    return _process_config(config)


def _merge_dicts(base: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge overrides into base."""
    merged = dict(base)
    for key, value in overrides.items():
        current = merged.get(key)
        if isinstance(current, dict) and isinstance(value, dict):
            merged[key] = _merge_dicts(current, value)
        else:
            merged[key] = value
    return merged


def _apply_local_overrides(config: dict[str, Any], config_dir: Path) -> dict[str, Any]:
    """
    Apply gitignored local-only overrides from portal.local.json when present.

    This file is intended for secrets and machine-specific settings such as
    SMTP credentials used for portal/testing workflows.
    """
    local_override_path = config_dir / "portal.local.json"
    if not local_override_path.is_file():
        return config

    with open(local_override_path, 'r') as f:
        local_overrides = json.load(f)
    print(f"[CONFIG] Loaded local overrides from: {local_override_path}")
    return _merge_dicts(config, local_overrides)


def _process_config(config):
    """
    Process config, expanding paths and applying defaults.
    """
    # Apply defaults for missing values
    defaults = get_default_config()

    # Merge with defaults
    for section, values in defaults.items():
        if section not in config:
            config[section] = values
        elif isinstance(values, dict):
            for key, default_value in values.items():
                if key not in config[section]:
                    config[section][key] = default_value

    # Expand paths
    if "paths" in config:
        for key, path in config["paths"].items():
            if path and isinstance(path, str):
                # Expand ~ and environment variables
                expanded = os.path.expanduser(os.path.expandvars(path))
                config["paths"][key] = expanded

    # Expand security root_dir
    if "security" in config and "root_dir" in config["security"]:
        root_dir = config["security"]["root_dir"]
        if root_dir and isinstance(root_dir, str):
            config["security"]["root_dir"] = os.path.expanduser(os.path.expandvars(root_dir))

    # Expand drive paths
    if "drive" in config:
        for key in ["credentials_path", "token_path"]:
            if key in config["drive"]:
                path = config["drive"][key]
                if path and isinstance(path, str):
                    config["drive"][key] = os.path.expanduser(os.path.expandvars(path))

    return config


def get_default_config():
    """
    Return default configuration.

    When face_search.paths is available, defaults use absolute paths under
    ~/.face-gallery/ so the app works from any CWD.  Otherwise falls back
    to CWD-relative paths for legacy dev-mode compatibility.
    """
    if _HAS_PATHS:
        return {
            "paths": {
                "photos_dir": str(_pkg_photos_dir()),
                "collections_dir": str(_pkg_collections_dir()),
                "uploads_dir": str(_pkg_uploads_dir()),
                "backend_root": "",
            },
            "server": {
                "host": "0.0.0.0",
                "port": 5050,
                "debug": False,
            },
            "model": {
                "name": "buffalo_l",
                "device": "auto",
                "min_confidence": 0.5,
            },
            "clustering": {
                "eps": 0.6,
                "min_samples": 2,
            },
            "indexing": {
                "batch_size": 32,
                "enable_deduplication": True,
                "checkpoint_interval": 100,
            },
            "search": {
                "max_results": 10,
                "min_similarity": 0.8,
            },
            "drive": {
                "credentials_path": "./credentials.json",
                "token_path": "./token.json",
                "enabled": False,
            },
            "smtp": {
                "host": "smtp.gmail.com",
                "port": 587,
                "username": "",
                "password": "",
                "from_address": "",
            },
            "security": {
                "root_dir": "~",
            },
        }

    # Legacy defaults (CWD-relative)
    return {
        "paths": {
            "photos_dir": "./data/photos",
            "collections_dir": "./data/collections",
            "uploads_dir": "./data/uploads",
            "backend_root": "./backend"
        },
        "server": {
            "host": "0.0.0.0",
            "port": 5050,
            "debug": False
        },
        "model": {
            "name": "buffalo_l",
            "device": "auto",
            "min_confidence": 0.5
        },
        "clustering": {
            "eps": 0.6,
            "min_samples": 2
        },
        "indexing": {
            "batch_size": 32,
            "enable_deduplication": True,
            "checkpoint_interval": 100
        },
        "search": {
            "max_results": 10,
            "min_similarity": 0.8
        },
        "drive": {
            "credentials_path": "./credentials.json",
            "token_path": "./token.json",
            "enabled": False
        },
        "smtp": {
            "host": "smtp.gmail.com",
            "port": 587,
            "username": "",
            "password": "",
            "from_address": ""
        },
        "security": {
            "root_dir": "~"
        }
    }


def get_env_overrides():
    """
    Get configuration overrides from environment variables.
    """
    overrides = {}

    # Map environment variables to config paths
    env_map = {
        'PHOTOS_DIR': ('paths', 'photos_dir'),
        'COLLECTIONS_DIR': ('paths', 'collections_dir'),
        'UPLOADS_DIR': ('paths', 'uploads_dir'),
        'FACE_VIEWER_HOST': ('server', 'host'),
        'FACE_VIEWER_PORT': ('server', 'port'),
        'FACE_VIEWER_DEBUG': ('server', 'debug'),
        'MODEL_DEVICE': ('model', 'device'),
        'MODEL_NAME': ('model', 'name'),
        'BATCH_SIZE': ('indexing', 'batch_size'),
        'CLUSTERING_EPS': ('clustering', 'eps'),
        'CLUSTERING_MIN_SAMPLES': ('clustering', 'min_samples'),
        'SMTP_HOST': ('smtp', 'host'),
        'SMTP_PORT': ('smtp', 'port'),
        'SMTP_USERNAME': ('smtp', 'username'),
        'SMTP_PASSWORD': ('smtp', 'password'),
        'SMTP_FROM_ADDRESS': ('smtp', 'from_address'),
    }

    for env_var, (section, key) in env_map.items():
        value = os.getenv(env_var)
        if value is not None:
            if section not in overrides:
                overrides[section] = {}

            # Type conversion
            if key == 'port':
                value = int(value)
            elif key == 'smtp_port':
                value = int(value)
            elif key == 'debug':
                value = value.lower() in ('1', 'true', 'yes')
            elif key in ('batch_size', 'min_samples'):
                value = int(value)
            elif key == 'eps':
                value = float(value)

            overrides[section][key] = value
            print(f"[CONFIG] Environment override: {env_var} -> {section}.{key} = {value}")

    return overrides


def get_config():
    """
    Load config and apply environment overrides.
    """
    config = load_config()
    overrides = get_env_overrides()

    # Apply overrides
    for section, values in overrides.items():
        if section in config:
            config[section].update(values)
        else:
            config[section] = values

    return config


if __name__ == "__main__":
    # Test config loading
    config = get_config()
    print("\n=== Loaded Configuration ===")
    print(json.dumps(config, indent=2))
