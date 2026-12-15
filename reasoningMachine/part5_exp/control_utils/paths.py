"""Project-local paths and I/O helpers for additional controls."""

from __future__ import annotations

import json
import sys
from pathlib import Path

REASONING = Path(__file__).resolve().parents[2]
OUTPUTS = REASONING / "outputs/experiments"



def save_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
