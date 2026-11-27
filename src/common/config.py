"""Typed configuration loader for settings.yaml, maintainers.yaml, and .env."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List

import yaml
from dotenv import load_dotenv

from src.common.schemas import MaintainerProfile

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = PROJECT_ROOT / "config"
DATA_DIR = PROJECT_ROOT / "data"

load_dotenv(PROJECT_ROOT / ".env")


def load_settings(path: Path | None = None) -> Dict[str, Any]:
    cfg_path = path or (CONFIG_DIR / "settings.yaml")
    with open(cfg_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_maintainers(path: Path | None = None) -> List[MaintainerProfile]:
    cfg_path = path or (CONFIG_DIR / "maintainers.yaml")
    with open(cfg_path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    return [MaintainerProfile(**item) for item in raw["maintainers"]]


def get_env(key: str, default: str = "") -> str:
    return os.getenv(key, default)


def get_database_url() -> str:
    default_db = f"sqlite:///{(DATA_DIR / 'audit_log.db').as_posix()}"
    return os.getenv("DATABASE_URL", default_db)
