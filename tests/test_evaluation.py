"""Tests for count-query utility, group fairness, Holm-Bonferroni, and split audits."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.anonymizers.anonymize import fit_anonymizer
from src.config import DATA_PROC_DIR, DatasetSpec
from src.datasets import RESULTS_DIR, SPECS
from src.evaluation.fairness import (
    audit_split_balance,
    evaluate_group_anonymization_fairness,
    evaluate_group_prediction_fairness,
    paired_group_fairness_ci,
)
from src.evaluation.queries import (
    CountQuery,
    build_count_query_workload,
    estimate_query_count,
    evaluate_count_queries,
    true_query_count,
)
from src.evaluation.stats import _holm_bonferroni


def _cms_spec_and_df(n: int = 300) -> tuple[DatasetSpec, pd.DataFrame]:
    path = DATA_PROC_DIR / "cms_synpuf_s4" / "train.parquet"
    if not path.is_file():
        pytest.skip("Requires locally prepared CMS splits")
    return SPECS["cms_synpuf_s4"], pd.read_parquet(path).iloc[:n].copy()


def test_count_queries_exact_on_raw_and_safe_on_zero_counts():
    spec, df = _cms_spec_and_df(320)
    raw_rel, _, _ = fit_anonymizer(df, spec, method="raw", k=1, l=1, t=1.0, seed=42)
    workload = build_count_query_workload(df, spec, n_queries=40, seed=42)
    repeat_workload = build_count_query_workload(df, spec, n_queries=40, seed=42)
    assert [q.to_dict() for q in workload] == [q.to_dict() for q in repeat_workload]

    # Add an explicit zero-count query and a round-trip serialization check
    zero_q = CountQuery.from_dict(
        CountQuery("QZERO", "edge", {"age_band": (99.0, 100.0)}, {"sex": ("Female",)}, ("1",)).to_dict()
    )
    res = evaluate_count_queries(df, raw_rel, [*workload, zero_q], min_support=25, sanity_fraction=0.01)
    assert res["mae"] == pytest.approx(0.0, abs=1e-9)
    assert res["bounded_mre"] == pytest.approx(0.0, abs=1e-9)
    assert res["n_small_or_zero_queries"] >= 1
    assert np.isfinite(res["small_query_mae"])
    assert true_query_count(df, spec, zero_q) == 0
    assert estimate_query_count(raw_rel, zero_q) == 0.0


def test_count_queries_on_anonymized_release_are_finite_and_bounded():
    spec, df = _cms_spec_and_df(400)
    rel, _, _ = fit_anonymizer(df, spec, method="mondrian", k=20, l=2, t=0.40, seed=42)
    assert rel.is_feasible
    workload = build_count_query_workload(df, spec, n_queries=48, seed=123)
    res = evaluate_count_queries(df, rel, workload, min_support=20)
    assert res["n_queries"] == len(workload)
    assert res["mae"] >= 0.0 and np.isfinite(res["mae"])
    assert res["bounded_mre"] >= 0.0 and np.isfinite(res["bounded_mre"])
    assert res["max_ae"] <= len(df)
    # Full-domain query with no predicates recovers total released rows
    full_q = CountQuery("QALL", "all", {}, {}, ())
    assert estimate_query_count(rel, full_q) == pytest.approx(rel.privacy_summary["n_released"], abs=1e-9)


def test_group_fairness_prediction_anonymization_and_paired_ci():
    import json

    spec, df = _cms_spec_and_df(360)
    rel, kept, ec_ids = fit_anonymizer(df, spec, method="mondrian", k=20, l=2, t=0.40, seed=42)
    anon_fair = evaluate_group_anonymization_fairness(df, rel, kept, ec_ids, spec)
    assert set(anon_fair["disparities"]) == set(spec.group_cols)
    assert all(row["ncp"] >= 0.0 for row in anon_fair["groups"])

    folder = RESULTS_DIR / "cms_synpuf_s4"
    lock_path = folder / "val_thresholds_main.json"
    if not lock_path.is_file():
        pytest.skip("Requires completed local CMS experiments")
    thresholds = json.loads(lock_path.read_text(encoding="utf-8"))["thresholds"]
    test = pd.read_parquet(DATA_PROC_DIR / "cms_synpuf_s4/test.parquet")
    predictions = []
    taus = []
    for method in ("FUM", "B07"):
        with np.load(folder / "main/cases" / f"{method}_20_3_0.25_distinct_42.npz") as saved:
            np.testing.assert_array_equal(saved["y"], test[spec.target_col])
            predictions.append(saved["p_test"].copy())
        taus.append(thresholds[method]["42"]["tau_star"])
    y = test[spec.target_col].to_numpy(dtype=int)
    disparities = []
    for probabilities, tau in zip(predictions, taus):
        measured = evaluate_group_prediction_fairness(test, y, probabilities, tau, spec)
        disparities.append(measured["disparities"]["sex"]["fnr_gap"])
    ci = paired_group_fairness_ci(y, *predictions, *taus, test["sex"], n_boot=200, seed=42)
    assert ci["delta_fnr_gap"] == pytest.approx(disparities[0] - disparities[1])
    assert ci["fnr_gap_ci95_lo"] <= ci["fnr_gap_ci95_hi"]


def test_split_balance_audit_detects_leakage_and_holm_bonferroni():
    spec, df = _cms_spec_and_df(240)
    splits = {
        "train": df.iloc[:160].reset_index(drop=True),
        "val": df.iloc[160:200].reset_index(drop=True),
        "test": df.iloc[200:].reset_index(drop=True),
    }
    clean_ids = {
        "train": list(range(0, 160)),
        "val": list(range(160, 200)),
        "test": list(range(200, 240)),
    }
    clean_audit = audit_split_balance(splits, spec, entity_ids=clean_ids)
    assert all(v == 0 for v in clean_audit["leakage"]["entity_overlap"].values())
    assert clean_audit["leakage"]["forbidden_in_features"] == []
    assert "age_band" in clean_audit["numeric_smd"]

    # Overlapping entity across train and test must be flagged.
    leaked_ids = {**clean_ids, "test": [0, *range(201, 240)]}
    leaked_audit = audit_split_balance(splits, spec, entity_ids=leaked_ids)
    assert leaked_audit["leakage"]["entity_overlap"]["train_test"] == 1

    # Holm-Bonferroni check
    adj = _holm_bonferroni([0.01, 0.04, 0.03, 0.20])
    assert adj[0] == pytest.approx(0.04)
    assert adj[2] == pytest.approx(0.09)
    assert adj[1] == pytest.approx(0.09)
    assert adj[3] == pytest.approx(0.20)


@pytest.mark.parametrize(
    "dataset_id",
    ["cms_synpuf_s4", "cdc_nhis_hud_cms", "cdc_nhcs_ndi", "israel_birth_2014"],
)
def test_datasets_manifests_leakage_and_pipeline_smoke(dataset_id):
    """Verify manifests, leakage checks, and anonymization across all four datasets."""
    if not (RESULTS_DIR / dataset_id / "data_manifest.json").is_file():
        pytest.skip("Requires locally prepared dataset splits")
    import json

    from src.config import DATA_PROC_DIR, sha256_file
    from src.datasets import SPECS

    spec = SPECS[dataset_id]
    out_dir = RESULTS_DIR / dataset_id
    manifest = json.loads((out_dir / "data_manifest.json").read_text(encoding="utf-8"))
    assert all(v == 0 for v in manifest["balance_and_leakage_audit"]["leakage"]["entity_overlap"].values())
    assert manifest["balance_and_leakage_audit"]["leakage"]["forbidden_in_features"] == []

    frames = {}
    for split in ("train", "val", "test"):
        p = DATA_PROC_DIR / dataset_id / f"{split}.parquet"
        assert sha256_file(p) == manifest["splits"][split]["sha256"]
        df = pd.read_parquet(p)
        assert len(df) == manifest["splits"][split]["rows"]
        assert spec.subject_id_col not in df.columns
        assert not df[spec.qi_cols + [spec.sa_col, spec.target_col]].isna().any().any()
        assert set(df[spec.target_col].unique()) == {0, 1}
        frames[split] = df

    # Check anonymizer constraints, test mapping, and count queries on a slice.
    tr_sub = frames["train"].iloc[:1500].reset_index(drop=True)
    te_sub = frames["test"].iloc[:200].reset_index(drop=True)
    rel, kept, ec_ids = fit_anonymizer(tr_sub, spec, method="mondrian", k=20, l=2, t=0.35, seed=42, audit_published_qi=True)
    assert rel.is_feasible
    assert rel.privacy_summary["min_k"] >= 20
    assert rel.privacy_summary["min_distinct_l"] >= 2
    assert rel.privacy_summary["max_emd_ord"] <= 0.35 + 1e-9
    mapped = rel.assign_df_to_ecs(te_sub)
    assert len(mapped) == len(te_sub)
    enc = rel.encode_features(te_sub, mapped)
    assert np.isfinite(enc["x_flat"]).all()

    cq_payload = json.loads((out_dir / "count_queries.json").read_text(encoding="utf-8"))
    queries = [CountQuery.from_dict(q) for q in cq_payload["queries"][:20]]
    cq = evaluate_count_queries(tr_sub, rel, queries)
    assert cq["domain_source"] == "public_schema"
    assert np.isfinite(cq["mae"]) and np.isfinite(cq["bounded_mre"])
    anon_fair = evaluate_group_anonymization_fairness(tr_sub, rel, kept, ec_ids, spec)
    assert set(anon_fair["disparities"].keys()) == set(spec.group_cols)


def test_evaluation_rejects_test_without_prelocked_threshold():
    from src.run_experiments import _evaluate_release

    spec, frame = _cms_spec_and_df()
    train, validation, test = frame.iloc[:180], frame.iloc[180:240], frame.iloc[240:]
    release = fit_anonymizer(train, spec, "mondrian", k=10, l=1, t=1.0)

    with pytest.raises(ValueError, match="threshold locked on Validation"):
        _evaluate_release(
            None, release, train, validation, test, spec, [],
            method_id="B01", method_name="mondrian", doi="", implementation="test",
            k=10, l=1, t=1.0, l_mode="distinct", seed=42,
        )


@pytest.mark.skipif(not (RESULTS_DIR / "cms_synpuf_s4/data_manifest.json").is_file(), reason="Requires locally prepared CMS splits")
def test_validation_loader_excludes_test_split():
    from src.run_experiments import _load_verified_dataset

    _, frames, _, _, clusters = _load_verified_dataset("cms_synpuf_s4", include_test=False)
    assert set(frames) == {"train", "val"}
    assert clusters is None


def test_safe_anonymity_enforces_risk_caps_and_supports_uniform_weights():
    from src.anonymizers.safe_anonymity import SafeAnonymityPolicy

    spec, df = _cms_spec_and_df(450)
    pol = SafeAnonymityPolicy(
        linkage_limit=0.05, inference_limit=0.55, size_factor=1.0,
        target_weight=1.0, ncp_weight=0.5, risk_penalty=4.0, inference_factor=0.90,
        strategy="coalesce", use_qi_signal=True,
    )
    rel, _, _ = fit_anonymizer(df, spec, "safe_anonymity", 20, 3, 0.30, seed=42, utility_policy=pol, audit_published_qi=True)
    assert rel.is_feasible
    assert rel.privacy_summary["min_k"] >= 20
    assert rel.privacy_summary["min_distinct_l"] >= 3
    assert rel.privacy_summary["max_emd_ord"] <= 0.30 + 1e-9
    assert rel.attack_summary["expected_linkage_acc"] <= 0.05 + 1e-9
    assert rel.attack_summary["attr_inf_acc"] <= 0.55 + 1e-9

    # Uniform QI weights (use_qi_signal=False) should also satisfy constraints.
    pol_unif = SafeAnonymityPolicy(
        linkage_limit=0.05, inference_limit=0.55, size_factor=1.0,
        target_weight=0.0, ncp_weight=0.5, risk_penalty=4.0,
        strategy="coalesce", use_qi_signal=False,
    )
    rel_u, _, _ = fit_anonymizer(df, spec, "safe_anonymity", 20, 3, 0.30, seed=42, utility_policy=pol_unif, audit_published_qi=True)
    assert rel_u.is_feasible
    assert rel_u.privacy_summary["min_k"] >= 20


@pytest.mark.skipif(not (RESULTS_DIR / "cms_synpuf_s4/summary.csv").is_file(), reason="Requires completed local experiments")
def test_prelocked_thresholds_and_count_query_integrity(tmp_path, monkeypatch):
    """Reject changed query files and verify threshold hashes against run manifests."""
    import json
    import shutil

    import src.run_experiments as runner
    from src.datasets import RESULTS_DIR

    # Tampering with count_queries.json must raise ValueError on load.
    fake_out = tmp_path / "experiments"
    shutil.copytree(RESULTS_DIR / "cms_synpuf_s4", fake_out / "cms_synpuf_s4")
    cq_file = fake_out / "cms_synpuf_s4" / "count_queries.json"
    cq_file.write_text(cq_file.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    monkeypatch.setattr(runner, "RESULTS_DIR", fake_out)
    with pytest.raises(ValueError, match="count_queries.json"):
        runner._load_verified_dataset("cms_synpuf_s4", include_test=False)
    monkeypatch.setattr(runner, "RESULTS_DIR", RESULTS_DIR)

    # Verify validation threshold locks match run manifests and paired statistics.
    from src.config import sha256_file
    for ds in ("cms_synpuf_s4", "cdc_nhis_hud_cms", "cdc_nhcs_ndi", "israel_birth_2014"):
        p = RESULTS_DIR / ds
        ph = "main" if ds == "cms_synpuf_s4" else "external"
        thr_path = p / f"val_thresholds_{ph}.json"
        rm_path = p / ph / "run_manifest.json"
        thr = json.loads(thr_path.read_text(encoding="utf-8"))
        rm = json.loads(rm_path.read_text(encoding="utf-8"))
        ps = json.loads((p / "paired_statistics.json").read_text(encoding="utf-8"))
        thr_sha = sha256_file(thr_path)
        assert thr["test_file_loaded"] is False
        assert "ensemble_thresholds" in thr and thr["ensemble_thresholds"]["FUM"]["status"] == "ok"
        assert ps["ensemble_thresholds_prelocked_before_test"] is True
        assert rm["milestone2_thresholds_sha256"] == thr_sha
        assert ps["threshold_lock_sha256"] == thr_sha

    # CMS sweep and ablation threshold hashes must match their run manifests.
    sw_dir = RESULTS_DIR / "cms_synpuf_s4" / "sweep"
    sw_lock_p = sw_dir / "val_thresholds_sweep.json"
    sw_t050_p = sw_dir / "val_thresholds_sweep_t050.json"
    sw_man_p = sw_dir / "sweep_manifest.json"
    sw_lock = json.loads(sw_lock_p.read_text(encoding="utf-8"))
    sw_thr = json.loads(sw_t050_p.read_text(encoding="utf-8"))
    sw_man = json.loads(sw_man_p.read_text(encoding="utf-8"))
    sw_ps = json.loads((sw_dir / "sweep_t050_paired_statistics.json").read_text(encoding="utf-8"))
    sw_df = pd.read_csv(sw_dir / "runs.csv")
    assert sw_lock["test_file_loaded"] is False
    assert sw_thr["test_file_loaded"] is False
    assert sw_man["milestone2_thresholds_sweep_sha256"] == sha256_file(sw_lock_p)
    assert sw_man["milestone2_thresholds_sweep_t050_sha256"] == sha256_file(sw_t050_p)
    assert sw_ps["ensemble_thresholds_prelocked_before_test"] is True
    assert sw_ps["threshold_lock_sha256"] == sha256_file(sw_t050_p)
    assert len(sw_df) == 150 and bool(sw_df["threshold_locked_before_test"].all())

    abl_dir = RESULTS_DIR / "cms_synpuf_s4" / "ablation"
    abl_lock_p = abl_dir / "val_thresholds_ablation.json"
    abl_man_p = abl_dir / "ablation_manifest.json"
    abl_lock = json.loads(abl_lock_p.read_text(encoding="utf-8"))
    abl_man = json.loads(abl_man_p.read_text(encoding="utf-8"))
    abl_df = pd.read_csv(abl_dir / "runs.csv")
    assert abl_lock["test_file_loaded"] is False
    assert abl_man["milestone2_thresholds_ablation_sha256"] == sha256_file(abl_lock_p)
    assert len(abl_df) in (18, 21) and bool(abl_df["threshold_locked_before_test"].all())


def test_multi_classifier_evaluators():
    """Verify GradientBoosting, RandomForest, and LogisticRegression evaluators produce valid probabilities."""
    from src.evaluation.classifier import CLASSIFIER_NAMES, train_sklearn_model

    spec, train = _cms_spec_and_df(160)
    folder = DATA_PROC_DIR / "cms_synpuf_s4"
    validation = pd.read_parquet(folder / "val.parquet").iloc[:60]
    test = pd.read_parquet(folder / "test.parquet").iloc[:60]
    release, kept, ids = fit_anonymizer(train, spec, "raw", 1, 1, 1.0)
    encoded = release.encode_features(train.iloc[kept], ids)
    x_tr, y_tr = encoded["x_flat"], encoded["y"]
    encoded_val = release.encode_features(validation, release.assign_df_to_ecs(validation))
    x_va, y_va = encoded_val["x_flat"], encoded_val["y"]
    x_te = release.encode_features(test, release.assign_df_to_ecs(test))["x_flat"]

    for clf_name in CLASSIFIER_NAMES:
        res = train_sklearn_model(clf_name, x_tr, y_tr, x_va, y_va, x_te, seed=42)
        assert res["p_val"].shape == (60,)
        assert res["p_test"].shape == (60,)
        assert np.all((res["p_val"] >= 0.0) & (res["p_val"] <= 1.0))
        assert np.all((res["p_test"] >= 0.0) & (res["p_test"] <= 1.0))
        assert np.isfinite(res["tau_star"])

    with pytest.raises(ValueError, match="Unknown utility evaluator"):
        train_sklearn_model("UnknownModel", x_tr, y_tr, x_va, y_va, x_te, seed=42)


@pytest.mark.skipif(not (RESULTS_DIR / "cms_synpuf_s4/summary.csv").is_file(), reason="Requires completed local experiments")
def test_export_tables_with_only_cms_results(tmp_path, monkeypatch):
    """Export completed datasets without requiring results from the other three."""
    import shutil
    import sys

    import src.export_tables as exporter
    from src.datasets import RESULTS_DIR

    cms_dir = tmp_path / "cms_synpuf_s4"
    cms_dir.mkdir()
    for name in ("summary.csv", "paired_statistics.json"):
        shutil.copy2(RESULTS_DIR / "cms_synpuf_s4" / name, cms_dir / name)

    monkeypatch.setattr(exporter, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(sys, "argv", ["export_tables"])
    exporter.main()

    result = pd.read_csv(tmp_path / "cross_dataset_summary.csv")
    assert len(result) == 5
    assert set(result["dataset"]) == {"CMS DE-SynPUF S4"}


def test_posthoc_removes_only_the_requested_qi(monkeypatch):
    import src.run_experiments as runner
    from src.anonymizers.safe_anonymity import SafeAnonymityPolicy

    spec, frame = _cms_spec_and_df(300)
    frames = {
        "train": frame.iloc[:180],
        "val": frame.iloc[180:240],
        "test": frame.iloc[240:],
    }
    policy = SafeAnonymityPolicy(linkage_limit=1.0, inference_limit=1.0)
    release, kept, ec_ids = fit_anonymizer(
        frames["train"], spec, "safe_anonymity", 10, 1, 1.0, utility_policy=policy,
    )
    encoded = release.encode_features(frames["train"].iloc[kept], ec_ids)
    names = encoded["feature_names"]
    observed = []

    train_classifier = runner.train_sklearn_model
    validation = release.encode_features(frames["val"], release.assign_df_to_ecs(frames["val"]))
    test = release.encode_features(frames["test"], release.assign_df_to_ecs(frames["test"]))
    baseline = train_classifier(
        runner.PREDICTOR_NAME, encoded["x_flat"], encoded["y"],
        validation["x_flat"], validation["y"], test["x_flat"], seed=42,
    )

    def record_training(model_name, x_tr, y_tr, x_va, y_va, x_te, **kwargs):
        observed.append(x_tr.copy())
        return train_classifier(model_name, x_tr, y_tr, x_va, y_va, x_te, **kwargs)

    monkeypatch.setattr(runner, "train_sklearn_model", record_training)
    result = runner._error_analysis(
        spec.dataset_id, spec, frames, policy, 10, 1, 1.0, "distinct",
        baseline["p_test"], baseline["tau_star"], 2,
    )
    np.testing.assert_array_equal(observed[0], encoded["x_flat"])
    results_by_qi = {r["dropped_qi"]: r for r in result["leave_one_qi_out_sensitivity"]}
    for call, col in enumerate(spec.qi_cols, 1):
        if col in spec.qi_num:
            expected = {f"mid_{col}", f"w_{col}"}
        else:
            expected = {f"d_{col}", *(f"cat_{col}_{v}" for v in release.cat_vocab[col])}
        assert set(results_by_qi[col]["dropped_features"]) == expected
        keep = [i for i, name in enumerate(names) if name not in expected]
        np.testing.assert_array_equal(observed[call], encoded["x_flat"][:, keep])


def test_posthoc_rejects_mismatched_prediction_thresholds(tmp_path, monkeypatch):
    import json

    import src.run_experiments as runner
    from src.datasets import SPECS

    dataset = "cms_synpuf_s4"
    target = tmp_path / dataset
    (target / "main").mkdir(parents=True)
    for name, value in {
        "experiment_config.json": {},
        "safe_anonymity_selection.json": {},
        "val_thresholds_main.json": {"test_file_loaded": False},
        "main/run_manifest.json": {"milestone2_thresholds_sha256": "unrelated-threshold-lock"},
    }.items():
        (target / name).write_text(json.dumps(value), encoding="utf-8")
    monkeypatch.setattr(runner, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(runner, "_load_verified_dataset", lambda _: (SPECS[dataset], {}, [], None, None))
    with pytest.raises(ValueError, match="threshold lock do not match"):
        runner.phase_posthoc(dataset, 2)
