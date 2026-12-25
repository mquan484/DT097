"""Check the released QI representation and the 4 published baselines against independent evidence."""

import json
from pathlib import Path

import numpy as np
import pytest

from src.anonymizers.anonymize import fit_anonymizer
from src.anonymizers.baselines import AUTHOR_SOURCE, ReleaseGroup, group_release
from src.datasets import SPECS

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def cms_data_slice(cms_frames):
    dataset = "cms_synpuf_s4"
    spec = SPECS[dataset]
    frame = cms_frames[0].head(432)
    return frame, spec


def test_group_release_by_actual_values():
    groups = [
        ReleaseGroup(np.array([1, 3]), {"age": (10.0, 12.0)}, {"state": "*"}),
        ReleaseGroup(np.array([5]), {"age": (10.0, 12.0)}, {"state": "*"}),
        ReleaseGroup(np.array([7]), {"age": (10.0, 13.0)}, {"state": "*"}),
    ]
    result = group_release(groups)
    assert len(result) == 2
    np.testing.assert_array_equal(result[0].indices, [1, 3, 5])


@pytest.mark.skipif(not AUTHOR_SOURCE.exists(), reason="Requires the authors' pinned checkout")
def test_mondrian_ties_and_native_constraints(cms_data_slice):
    frame, spec = cms_data_slice
    release, kept, _ = fit_anonymizer(frame, spec, "paper_mondrian", 17)
    assert len(kept) == len(frame)
    assert release.privacy_summary["min_k"] >= 17
    with pytest.raises(ValueError, match="_klt"):
        fit_anonymizer(frame, spec, "paper_mondrian", 20, 3, 0.25)


@pytest.mark.parametrize("method", ["paper_mondrian_klt", "paper_tds_klt", "paper_infogain_klt", "paper_mdav_klt"])
def test_four_baselines_satisfy_klt_on_slice(cms_data_slice, method):
    frame, spec = cms_data_slice
    release, kept, _ = fit_anonymizer(frame, spec, method, k=15, l=2, t=0.40, seed=42, audit_published_qi=True)
    assert release.is_feasible
    assert len(kept) == len(frame)
    assert release.privacy_summary["min_k"] >= 15
    assert release.privacy_summary["min_distinct_l"] >= 2
    assert release.privacy_summary["max_emd_ord"] <= 0.40 + 1e-9


@pytest.mark.skipif(not (ROOT / "results/replication/anjana/replication.json").is_file(), reason="Requires a local ANJANA replication run")
def test_anjana_replication_artifact_is_verified():
    rep_path = ROOT / "results" / "replication" / "anjana" / "replication.json"
    rep = json.loads(rep_path.read_text(encoding="utf-8"))
    assert rep["paper_doi"] == "10.1038/s41597-024-04019-z"
    assert rep["release"] == "ANJANA v1.0.0"
    assert rep["results"]["table_5"]["rows"] == 13
    assert rep["results"]["table_5"]["exact_paper_match"] is True
    assert rep["results"]["table_6"]["rows"] == 13
    assert rep["results"]["table_6"]["exact_paper_match"] is True
    assert rep["results"]["t_closeness_extension"]["max_nominal_emd"] <= 0.50
