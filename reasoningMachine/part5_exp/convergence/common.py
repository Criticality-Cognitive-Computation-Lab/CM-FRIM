"""Shared utilities for the isolated training-size convergence study."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


HERE = Path(__file__).resolve().parent
REASONING_ROOT = HERE.parents[1]
DEFAULT_CONFIG = HERE / "configs" / "convergence.yaml"


def load_config(path: str | Path = DEFAULT_CONFIG) -> dict[str, Any]:
    """Load the JSON-compatible YAML configuration without adding dependencies."""
    with Path(path).open(encoding="utf-8") as handle:
        return json.load(handle)


def resolve_from_reasoning_root(path: str | Path) -> Path:
    candidate = Path(path)
    return candidate if candidate.is_absolute() else REASONING_ROOT / candidate


def record_path(path: str | Path) -> str:
    """Record a portable path relative to the reasoningMachine root when possible."""
    candidate = Path(path).resolve()
    try:
        return candidate.relative_to(REASONING_ROOT.resolve()).as_posix()
    except ValueError:
        return candidate.as_posix()


def sha256_file(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: str | Path, payload: Any) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
        handle.write("\n")


def level_name(requested_games: int) -> str:
    return f"games_{requested_games:04d}"
