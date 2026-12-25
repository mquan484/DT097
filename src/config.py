"""Shared dataset schema and limits for the anonymization experiments."""

import hashlib
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_PROC_DIR = Path(os.environ.get("ATBMHTTT_PROCESSED_DIR", ROOT_DIR / "data"))
SEEDS = [42, 123, 2026]
MAX_SUPPRESSION_RATE = 0.05


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass(frozen=True)
class DatasetSpec:
    """Immutable schema specification of QIs, DGH hierarchies, SA, Non-QIs, and Target."""

    dataset_id: str
    role: str
    domain: str
    qi_num: List[str]
    qi_cat: List[str]
    non_qi_num: List[str]
    non_qi_cat: List[str]
    sa_col: str
    sa_order: List[str]
    emd_mode: str  # "ordered" or "equal"
    target_col: str
    group_cols: List[str]
    subject_id_col: Optional[str]
    dgh: Dict[str, Dict[str, List[str]]] = field(default_factory=dict)
    num_domains: Dict[str, List[float]] = field(default_factory=dict)

    @property
    def qi_cols(self) -> List[str]:
        return self.qi_num + self.qi_cat

    @property
    def non_qi_cols(self) -> List[str]:
        return self.non_qi_num + self.non_qi_cat
