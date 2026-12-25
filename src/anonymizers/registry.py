"""Shared baseline registry, classifier identifier, and atomic JSON writer."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

BASELINES = {
    "RAW": ("raw", "", "raw_reference"),
    "B01": ("paper_mondrian", "10.1109/ICDE.2006.101", "author_code_corrected"),
    "B07": ("paper_tds", "10.1109/TKDE.2007.1015", "single_qid_reimplementation"),
    "B08": ("paper_infogain", "10.1145/1386118.1386123", "verified_reimplementation"),
    "B09": ("paper_mdav", "10.1007/s10618-005-0007-5", "mixed_qi_range_adapter"),
    "FUM": ("safe_anonymity", "", "proposal"),
}
DISPLAY_NAMES = {
    "RAW": "Raw",
    "B01": "Mondrian",
    "B07": "Top-Down Refinement (TDR)",
    "B08": "InfoGain Mondrian",
    "B09": "MDAV-generic",
    "FUM": "SafeAnonymity",
}
PREDICTOR_NAME = "GradientBoosting"


def write_json(path: Path, contents: Any) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(contents, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)
