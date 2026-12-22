"""Shared UTF-8 handling for the expert-label CSV."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import pandas as pd


def ensure_utf8_csv(path: Path) -> None:
    """Convert legacy Windows-1252 CSV content to UTF-8 before use."""
    if not path.exists():
        return

    raw = path.read_bytes()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("cp1252")

    if text.encode("utf-8") == raw:
        return

    temp_path = path.with_name(f"{path.name}.utf8.tmp")
    with open(temp_path, "w", encoding="utf-8", newline="") as output:
        output.write(text)
    temp_path.replace(path)


def read_expert_labels(path: Path) -> pd.DataFrame:
    """Read expert labels, migrating supported legacy encodings first."""
    import pandas as pd

    ensure_utf8_csv(path)
    return pd.read_csv(path, encoding="utf-8")
