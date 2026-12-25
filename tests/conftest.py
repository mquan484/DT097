"""Load the original prepared CMS files for algorithm tests."""

import pandas as pd
import pytest

from src.config import DATA_PROC_DIR


@pytest.fixture(scope="session")
def cms_frames():
    folder = DATA_PROC_DIR / "cms_synpuf_s4"
    paths = [folder / "train.parquet", folder / "test.parquet"]
    if not all(path.is_file() for path in paths):
        pytest.skip("Requires locally prepared CMS splits")
    return tuple(pd.read_parquet(path) for path in paths)
