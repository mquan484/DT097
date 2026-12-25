"""Tests for anonymization constraints, feature encoding, and risk metrics."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from src.anonymizers.anonymize import _lca_of_set, fit_anonymizer
from src.anonymizers.partition import numeric_masks
from src.anonymizers.safe_anonymity import SafeAnonymityPolicy
from src.config import DATA_PROC_DIR
from src.datasets import RESULTS_DIR, SPECS
from src.evaluation.classifier import get_process_rss_mb
from src.evaluation.privacy import (
    emd_equal,
    emd_ordered,
    evaluate_raw_uniqueness_and_attacks,
)
from src.evaluation.stats import _BootstrapBinaryMetrics, _paired_bootstrap_ci

DATASET = "cms_synpuf_s4"
SPEC = SPECS[DATASET]


def test_numeric_masks_use_value_boundaries():
    tied = np.array([1, 1, 2, 2, 3, 3])
    for cut in numeric_masks(tied):
        assert set(tied[cut]).isdisjoint(tied[~cut])


def test_emd_metrics_and_psapi_rss():
    p = np.array([0.5, 0.5, 0.0, 0.0])
    q = np.array([0.25, 0.25, 0.25, 0.25])
    assert abs(emd_equal(p, q) - 0.5) < 1e-12
    assert emd_ordered(np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0])) == pytest.approx(1.0)
    assert emd_equal(q, q) == 0.0 and emd_ordered(q, q) == 0.0
    assert get_process_rss_mb() > 10.0


@pytest.mark.parametrize("strategy", ["direct", "coalesce"])
def test_single_stage_safe_anonymity_conserves_records_and_enforces_risk_budgets(strategy, cms_frames):
    tr = cms_frames[0].head(2000)
    te = cms_frames[1].head(100)
    policy = SafeAnonymityPolicy(
        linkage_limit=0.02,
        inference_limit=0.60,
        size_factor=1.5,
        target_weight=1.0,
        ncp_weight=0.5,
        risk_penalty=4.0,
        inference_factor=0.90,
        strategy=strategy,
        weak_qi_fraction=0.05,
        use_qi_signal=True,
    )
    params = dict(method="safe_anonymity", k=20, l=3, t=0.25, utility_policy=policy)
    release, kept, ids = fit_anonymizer(tr, SPEC, **params)
    repeat, repeat_kept, repeat_ids = fit_anonymizer(tr, SPEC, **params)
    assert release.is_feasible
    assert release.method_name == "safe_anonymity"
    np.testing.assert_array_equal(np.sort(kept), np.arange(len(tr)))
    np.testing.assert_array_equal(kept, repeat_kept)
    np.testing.assert_array_equal(ids, repeat_ids)
    assert repeat.ec_num_bounds == release.ec_num_bounds
    assert release.privacy_summary["min_k"] >= int(np.ceil(20 * policy.size_factor))
    assert release.privacy_summary["min_distinct_l"] >= 3
    assert release.privacy_summary["max_emd_ord"] <= 0.25 + 1e-9
    assert release.privacy_summary["train_suppression_rate"] == 0.0
    assert release.attack_summary["expected_linkage_acc"] <= policy.linkage_limit + 1e-9
    assert release.attack_summary["prosecutor_worst_risk"] <= 1.0 / (20 * policy.size_factor) + 1e-9
    assert release.attack_summary["attr_inf_acc"] <= policy.inference_limit + 1e-9
    for col in SPEC.qi_num:
        lower, upper = np.asarray([bounds[col] for bounds in release.ec_num_bounds])[ids].T
        assert tr.iloc[kept][col].between(lower, upper).all()
    mapped = release.assign_df_to_ecs(te)
    assert np.isfinite(release.encode_features(te, mapped)["x_flat"]).all()
    assert len(mapped) == len(te)


def test_single_stage_safe_anonymity_rejects_infeasible_root_budget_and_supports_entropy_l(cms_frames):
    tr = cms_frames[0].head(1600)
    with pytest.raises(ValueError, match="Train root exceeds"):
        fit_anonymizer(
            tr, SPEC, "safe_anonymity", 20, 3, 0.25,
            utility_policy=SafeAnonymityPolicy(linkage_limit=0.01, inference_limit=0.01),
        )
    # Entropy l-diversity works with the same policy interface.
    ent_pol = SafeAnonymityPolicy(linkage_limit=0.05, inference_limit=0.65, strategy="coalesce", risk_penalty=4.0)
    rel, kept, _ = fit_anonymizer(tr, SPEC, "safe_anonymity", 20, 2, 0.25, l_mode="entropy", utility_policy=ent_pol)
    assert rel.is_feasible
    assert rel.privacy_summary["min_entropy_l"] + 1e-9 >= 2.0
    assert len(kept) == len(tr)


def test_dgh_lca_resolution():
    assert _lca_of_set(["Female", "Male"], SPEC.dgh["sex"]) == "*"
    assert _lca_of_set(["Northeast", "South"], SPEC.dgh["us_region"]) == "East_US"
    assert _lca_of_set(["Midwest", "West"], SPEC.dgh["us_region"]) == "Central_West_US"
    assert _lca_of_set(["Northeast"], SPEC.dgh["us_region"]) == "Northeast"


def test_anonymizers_share_the_utility_input_schema(cms_frames):
    tr = cms_frames[0].iloc[:1200].reset_index(drop=True)
    te = cms_frames[1].iloc[:300].reset_index(drop=True)
    pol = SafeAnonymityPolicy(linkage_limit=0.10, inference_limit=0.80, strategy="coalesce", risk_penalty=4.0)

    d_flat_expected = None
    cases = (
        ("mondrian", None),
        ("paper_mondrian_klt", None),
        ("paper_tds_klt", None),
        ("paper_infogain_klt", None),
        ("paper_mdav_klt", None),
        ("safe_anonymity", pol),
    )
    for method, policy in cases:
        rel, _, _ = fit_anonymizer(tr, SPEC, method=method, k=15, l=2, t=0.40, seed=42, utility_policy=policy)
        assert rel.is_feasible, f"{method} unexpectedly infeasible at relaxed (15,2,0.40)"
        assert rel.privacy_summary["min_k"] >= 15, f"{method} violated k>=15"
        assert rel.privacy_summary["min_distinct_l"] >= 2, f"{method} violated l>=2"
        assert rel.privacy_summary["max_emd_ord"] <= 0.40 + 1e-9, f"{method} violated t<=0.40"
        assert rel.privacy_summary["train_suppression_rate"] <= 0.05

        te_ecs = rel.assign_df_to_ecs(te)
        assert len(te_ecs) == len(te), f"{method} must keep all test rows"
        enc_te = rel.encode_features(te, te_ecs)
        assert enc_te["x_flat"].shape[0] == len(te)
        assert not np.isnan(enc_te["x_flat"]).any()
        assert len(enc_te["feature_names"]) == enc_te["x_flat"].shape[1]

        if d_flat_expected is None:
            d_flat_expected = enc_te["x_flat"].shape[1]
        else:
            assert enc_te["x_flat"].shape[1] == d_flat_expected, "Encoded feature width mismatch across anonymizers"


def test_attack_reduction_under_anonymization(cms_frames):
    tr = cms_frames[0].iloc[:1500].reset_index(drop=True)
    sa_to_idx = {v: i for i, v in enumerate(SPEC.sa_order)}
    raw_dist = np.bincount(tr[SPEC.sa_col].map(sa_to_idx), minlength=len(SPEC.sa_order)) / len(tr)

    raw_att = evaluate_raw_uniqueness_and_attacks(tr, SPEC, sa_to_idx, raw_dist)
    pol = SafeAnonymityPolicy(linkage_limit=0.05, inference_limit=0.65, strategy="coalesce", risk_penalty=4.0, inference_factor=0.85)
    rel, _, _ = fit_anonymizer(tr, SPEC, method="safe_anonymity", k=20, l=3, t=0.30, seed=42, utility_policy=pol)
    assert rel.attack_summary["frac_k1_unique"] == 0.0
    assert rel.attack_summary["expected_linkage_acc"] <= 1.0 / 20.0 + 1e-6
    assert rel.attack_summary["expected_linkage_acc"] < raw_att["expected_linkage_acc"]
    assert rel.attack_summary["attr_inf_acc"] < raw_att["attr_inf_acc"]


def test_negative_invalid_parameters_and_nan_guards(cms_frames):
    tr = cms_frames[0].iloc[:500].reset_index(drop=True)

    with pytest.raises(ValueError, match="k must be >= 1"):
        fit_anonymizer(tr, SPEC, method="mondrian", k=0, l=1, t=1.0)
    with pytest.raises(ValueError, match="invalid for \\|SA\\|"):
        fit_anonymizer(tr, SPEC, method="mondrian", k=5, l=99, t=1.0)
    with pytest.raises(ValueError, match="t must lie"):
        fit_anonymizer(tr, SPEC, method="mondrian", k=5, l=1, t=-0.1)
    with pytest.raises(ValueError, match="Unknown anonymizer"):
        fit_anonymizer(tr, SPEC, method="bad_algo", k=5, l=1, t=0.5)
    with pytest.raises(ValueError, match="requires a SafeAnonymityPolicy"):
        fit_anonymizer(tr, SPEC, method="safe_anonymity", k=5, l=1, t=0.5)

    bad_df = tr.copy()
    bad_df.loc[0, SPEC.qi_num[0]] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        fit_anonymizer(bad_df, SPEC, method="mondrian", k=5, l=1, t=0.5)

    # Root-infeasible entropy check returns clean infeasible model without crashing
    inf_rel, _, _ = fit_anonymizer(tr, SPEC, method="mondrian", k=20, l=5, t=0.10, l_mode="entropy")
    assert not inf_rel.is_feasible
    assert inf_rel.privacy_summary["n_ecs"] == 0


@pytest.mark.skipif(not (RESULTS_DIR / DATASET / "data_manifest.json").is_file(), reason="Requires locally prepared CMS splits")
def test_cms_splits_do_not_leak_identifiers_or_labels():
    data = json.loads((RESULTS_DIR / DATASET / "data_manifest.json").read_text(encoding="utf-8"))
    assert not any(data["balance_and_leakage_audit"]["leakage"]["entity_overlap"].values())
    features = set(SPEC.qi_cols + SPEC.non_qi_cols)
    assert features.isdisjoint((SPEC.subject_id_col, SPEC.sa_col, SPEC.target_col))
    for split in ("train", "val", "test"):
        frame = pd.read_parquet(DATA_PROC_DIR / DATASET / f"{split}.parquet")
        assert len(frame) == data["splits"][split]["rows"]
        assert SPEC.subject_id_col not in frame
        assert set(frame[SPEC.target_col]) == {0, 1}
        assert not frame[list(features)].isna().any().any()


def test_pairwise_bootstrap_metrics_with_ties():
    from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

    y = np.array([0, 1, 0, 0, 1, 1])
    a = np.array([0.4, 0.8, 0.4, 0.2, 0.6, 0.4])
    b = np.array([0.5, 0.5, 0.2, 0.5, 0.7, 0.2])
    counts = np.array([0, 2, 3, 0, 1, 2])
    replicated_y = np.repeat(y, counts)
    replicated_p = np.repeat(a, counts)
    weighted = _BootstrapBinaryMetrics(y, a, 0.4).calculate(counts)
    np.testing.assert_allclose(weighted, [
        roc_auc_score(replicated_y, replicated_p),
        average_precision_score(replicated_y, replicated_p),
        f1_score(replicated_y, replicated_p >= 0.4, average="macro"),
    ])
    clusters = np.array([0, 0, 1, 1, 2, 2])
    result = _paired_bootstrap_ci(y, a, b, 0.4, 0.5, n_boot=20, groups=clusters)
    expected_delta = f1_score(y, a >= 0.4, average="macro") - f1_score(y, b >= 0.5, average="macro")
    assert result["delta_macro_f1"] == pytest.approx(expected_delta)
    assert result["macro_f1_ci95_lo"] <= result["macro_f1_ci95_hi"]
