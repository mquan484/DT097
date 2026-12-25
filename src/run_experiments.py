"""End-to-end anonymization experiment runner (main, sweep, ablation, fairness, multi-classifier)."""

from __future__ import annotations

import sys
from pathlib import Path as _BootPath

if __package__ in (None, ""):
    _repo_root = str(_BootPath(__file__).resolve().parents[1])
    if _repo_root not in sys.path:
        sys.path.insert(0, _repo_root)

import argparse
import hashlib
import importlib.metadata
import json
import platform
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from threadpoolctl import threadpool_limits

from src.anonymizers.anonymize import ReleasedEquivalenceModel, fit_anonymizer
from src.anonymizers.baselines import AUTHOR_COMMIT, PUBLISHED_METHODS
from src.anonymizers.registry import (
    BASELINES,
    DISPLAY_NAMES,
    PREDICTOR_NAME,
    write_json,
)
from src.anonymizers.safe_anonymity import SafeAnonymityPolicy, workload_signal
from src.config import (
    DATA_PROC_DIR,
    MAX_SUPPRESSION_RATE,
    ROOT_DIR,
    SEEDS,
    DatasetSpec,
    sha256_file,
)
from src.datasets import RESULTS_DIR, SPECS
from src.evaluation.classifier import (
    CLASSIFIER_NAMES,
    find_optimal_val_threshold,
    get_process_rss_mb,
    train_sklearn_model,
)
from src.evaluation.fairness import (
    evaluate_group_anonymization_fairness,
    evaluate_group_prediction_fairness,
    paired_group_fairness_ci,
)
from src.evaluation.queries import CountQuery, evaluate_count_queries
from src.evaluation.stats import _holm_bonferroni, _paired_bootstrap_ci

MAIN_METHODS = ("RAW", "B01", "B07", "B08", "B09", "FUM")
EXTERNAL_METHODS = ("RAW", "B01", "B07", "B08", "B09", "FUM")
SWEEP_METHODS = ("B01", "B07", "B08", "B09", "FUM")
SWEEP_CONFIGS = (
    (10, 3, 0.25, "distinct"),
    (20, 3, 0.25, "distinct"),
    (50, 3, 0.25, "distinct"),
    (20, 1, 0.25, "distinct"),
    (20, 2, 0.25, "distinct"),
    (20, 4, 0.25, "distinct"),
    (20, 3, 0.15, "distinct"),
    (20, 3, 0.50, "distinct"),
    (20, 2, 0.25, "entropy"),
    (20, 3, 0.25, "entropy"),
)

# Single-stage candidate grid evaluated strictly on Validation at Milestone 2:
# (strategy, size_factor, target_weight, ncp_weight, risk_penalty, inference_factor, weak_qi_fraction)
TUNE_GRID = (
    ("direct", 1.0, 1.0, 0.5, 2.0, 1.00, 0.00),
    ("direct", 1.0, 1.0, 0.5, 2.0, 1.00, 0.05),
    ("direct", 1.5, 1.0, 0.5, 4.0, 0.95, 0.00),
    ("direct", 1.5, 1.0, 0.5, 4.0, 0.95, 0.05),
    ("direct", 1.5, 1.5, 0.5, 6.0, 0.90, 0.00),
    ("direct", 2.0, 1.0, 0.5, 4.0, 0.90, 0.00),
    ("coalesce", 1.0, 1.0, 0.5, 2.0, 1.00, 0.00),
    ("coalesce", 1.0, 1.0, 0.5, 4.0, 1.00, 0.00),
    ("coalesce", 1.0, 2.0, 0.5, 4.0, 0.92, 0.00),
    ("coalesce", 1.0, 2.0, 0.5, 6.0, 0.85, 0.00),
    ("coalesce", 1.0, 2.0, 0.5, 6.0, 0.85, 0.05),
    ("coalesce", 1.5, 2.0, 0.5, 6.0, 0.85, 0.00),
)
M2_VAL_AP_TOL = 0.008


def _runtime_environment(threads: int) -> Dict[str, Any]:
    pkgs = {}
    for name in ("numpy", "pandas", "scipy", "scikit-learn", "pyarrow"):
        try:
            pkgs[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pkgs[name] = "unavailable"
    return {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "cpu": platform.processor(),
        "threads": int(threads),
        "author_commit": AUTHOR_COMMIT,
        "packages": pkgs,
        "code_sha256": {str(p.relative_to(ROOT_DIR / "src")).replace("\\", "/"): sha256_file(p) for p in sorted((ROOT_DIR / "src").rglob("*.py")) if "__pycache__" not in p.parts},
    }


def _core_code_sha256() -> Dict[str, str]:
    core_files = (
        "anonymizers/anonymize.py", "anonymizers/safe_anonymity.py",
        "anonymizers/baselines.py", "anonymizers/registry.py",
        "anonymizers/partition.py",
        "evaluation/queries.py", "evaluation/fairness.py",
        "evaluation/classifier.py", "evaluation/privacy.py",
        "config.py", "run_experiments.py", "datasets.py",
    )
    src_dir = ROOT_DIR / "src"
    return {name: sha256_file(src_dir / name) for name in core_files if (src_dir / name).is_file()}


def _run_fingerprint(payload: Dict[str, Any]) -> str:
    blob = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def _load_verified_dataset(
    dataset_id: str,
    *,
    include_val: bool = True,
    include_test: bool = True,
    include_unseen: bool = False,
) -> Tuple[DatasetSpec, Dict[str, pd.DataFrame], List[CountQuery], Dict[str, Any], Optional[np.ndarray]]:
    """Load verified dataset splits. Set include_test=False while tuning or locking thresholds."""
    spec = SPECS[dataset_id]
    out_dir = RESULTS_DIR / dataset_id
    manifest = json.loads((out_dir / "data_manifest.json").read_text(encoding="utf-8"))
    if manifest["schema"] != asdict(spec):
        raise ValueError(f"Schema mismatch in data_manifest.json for {dataset_id}")
    split_names = ["train", "val"] if include_val else ["train"]
    if include_test:
        split_names.append("test")
    if include_unseen and "test_unseen" in manifest["splits"]:
        split_names.append("test_unseen")
    frames: Dict[str, pd.DataFrame] = {}
    for split in split_names:
        path = DATA_PROC_DIR / dataset_id / f"{split}.parquet"
        if sha256_file(path) != manifest["splits"][split]["sha256"]:
            raise ValueError(f"SHA-256 mismatch for {dataset_id}/{split}.parquet")
        frames[split] = pd.read_parquet(path)
    cq_path = out_dir / "count_queries.json"
    if "count_queries_sha256" in manifest and sha256_file(cq_path) != manifest["count_queries_sha256"]:
        raise ValueError(f"SHA-256 mismatch for {dataset_id}/count_queries.json")
    cq_payload = json.loads(cq_path.read_text(encoding="utf-8"))
    queries = [CountQuery.from_dict(item) for item in cq_payload["queries"]]
    clusters = None
    if include_test:
        cluster_path = DATA_PROC_DIR / dataset_id / "test_clusters.npy"
        clusters = np.load(cluster_path) if cluster_path.is_file() else None
    return spec, frames, queries, manifest, clusters


def _encode(release: ReleasedEquivalenceModel, frame: pd.DataFrame) -> Dict[str, Any]:
    return release.encode_features(frame, release.assign_df_to_ecs(frame))


def _unpack_policy(payload: Dict[str, Any]) -> SafeAnonymityPolicy:
    return SafeAnonymityPolicy(**payload)


def _evaluate_release(
    dest_npz: Optional[Path],
    release_tuple: Tuple[ReleasedEquivalenceModel, np.ndarray, np.ndarray],
    tr: pd.DataFrame,
    va: pd.DataFrame,
    te: Optional[pd.DataFrame],
    spec: DatasetSpec,
    queries: List[CountQuery],
    *,
    method_id: str,
    method_name: str,
    doi: str,
    implementation: str,
    k: int,
    l: int,
    t: float,
    l_mode: str,
    seed: int,
    mondrian_ref_seconds: float = 0.0,
    locked_threshold: Optional[float] = None,
    te_unseen: Optional[pd.DataFrame] = None,
    run_fingerprint: Optional[str] = None,
) -> Tuple[Dict[str, Any], Optional[np.ndarray], Optional[Dict[str, Any]]]:
    if (te is not None or te_unseen is not None) and locked_threshold is None:
        raise ValueError("Test evaluation requires a threshold locked on Validation.")
    release, kept_idx, kept_ec = release_tuple
    base_meta = {
        "dataset": spec.dataset_id,
        "method_id": method_id,
        "method": method_name,
        "doi": doi,
        "implementation": implementation,
        "k": int(k),
        "l": int(l),
        "t": float(t),
        "l_mode": l_mode,
        "emd_mode": spec.emd_mode,
        "seed": int(seed),
        "predictor": PREDICTOR_NAME,
    }
    if not release.is_feasible:
        return {**base_meta, "status": "infeasible", "reason": "Train release infeasible under (k, l, t)"}, None, None

    priv = release.privacy_summary
    emd_key = "max_emd_ord" if spec.emd_mode == "ordered" else "max_emd_eq"
    l_key = "min_entropy_l" if l_mode == "entropy" else "min_distinct_l"
    if method_id != "RAW":
        if (
            priv["min_k"] < k
            or priv[l_key] < l - 1e-9
            or priv[emd_key] > t + 1e-9
            or priv["train_suppression_rate"] > MAX_SUPPRESSION_RATE + 1e-9
        ):
            return {
                **base_meta,
                "status": "infeasible",
                "reason": (
                    f"Constraint violation: min_k={priv['min_k']}, {l_key}={priv[l_key]:.3f}, "
                    f"{emd_key}={priv[emd_key]:.4f}, supp={priv['train_suppression_rate']:.4f}"
                ),
            }, None, None

    # Task 2: Count Queries on Train-side published table vs original Train
    cq_start = perf_counter()
    cq = evaluate_count_queries(tr, release, queries, min_support=25, sanity_fraction=0.01)
    cq_seconds = perf_counter() - cq_start

    # Group anonymization fairness on Train
    anon_fair = evaluate_group_anonymization_fairness(tr, release, kept_idx, kept_ec, spec)

    # Task 1: Inductive mapping (0% Test suppression) + fixed GradientBoosting evaluator
    map_start = perf_counter()
    x_tr = release.encode_features(tr.iloc[kept_idx], kept_ec)
    x_va = _encode(release, va)
    x_te = x_va if te is None else _encode(release, te)
    map_seconds = perf_counter() - map_start
    n_mapped = len(va) + (0 if te is None else len(te))
    mapping_ms_per_1k = float(map_seconds * 1000.0 / max(n_mapped / 1000.0, 1e-6))

    if len(x_va["y"]) != len(va) or (te is not None and len(x_te["y"]) != len(te)):
        raise ValueError("Mapping dropped Validation or Test records (violates 0% Test suppression).")

    model = train_sklearn_model(
        PREDICTOR_NAME, x_tr["x_flat"], x_tr["y"], x_va["x_flat"], x_va["y"], x_te["x_flat"], seed=seed
    )
    val_ap = float(average_precision_score(x_va["y"], model["p_val"]))
    anon_sec = float(release.runtime_sec)
    row = {
        **base_meta,
        "status": "ok",
        "validation_ap": val_ap,
        "anonymize_seconds": anon_sec,
        "mondrian_ref_seconds": float(mondrian_ref_seconds),
        "total_anonymize_seconds": float(anon_sec + mondrian_ref_seconds),
        "mapping_seconds": float(map_seconds),
        "mapping_ms_per_1k": mapping_ms_per_1k,
        "train_seconds": float(model["train_time_sec"]),
        "inf_ms_per_1k": float(model["inf_ms_per_1k"]),
        "count_query_seconds": float(cq_seconds),
        "rss_after_mb": float(get_process_rss_mb()),
        "max_emd": float(priv[emd_key]),
        **{key: float(priv[key]) for key in (
            "ncp", "dm_norm", "c_avg", "min_k", "min_distinct_l", "min_entropy_l",
            "n_ecs", "n_released", "train_suppression_rate", "prosecutor_max_risk", "marketer_risk",
        )},
        **{key: float(val) for key, val in release.attack_summary.items()},
        "cq_mae": cq["mae"],
        "cq_median_ae": cq["median_ae"],
        "cq_max_ae": cq["max_ae"],
        "cq_nmae": cq["nmae"],
        "cq_bounded_mre": cq["bounded_mre"],
        "cq_supported_mre": cq["supported_mre"],
        "cq_small_query_mae": cq["small_query_mae"],
        "cq_n_small": cq["n_small_or_zero_queries"],
        "max_group_ncp_gap": max(d["ncp_gap"] for d in anon_fair["disparities"].values()),
        "max_group_supp_gap": max(d["suppression_gap"] for d in anon_fair["disparities"].values()),
        "max_group_linkage_gap": max(d["linkage_risk_gap"] for d in anon_fair["disparities"].values()),
    }

    preds: Dict[str, np.ndarray] = {"p_val": model["p_val"], "y_val": x_va["y"]}
    tau_used = float(model["tau_star"]) if locked_threshold is None else float(locked_threshold)
    row["val_threshold"] = float(model["tau_star"])
    row["threshold_locked_before_test"] = locked_threshold is not None
    if run_fingerprint is not None:
        row["run_fingerprint"] = run_fingerprint
    if te is not None:
        y, p = x_te["y"], model["p_test"]
        hard = p >= tau_used
        row.update({
            "test_ap": float(average_precision_score(y, p)),
            "test_auc": float(roc_auc_score(y, p)),
            "test_macro_f1": float(f1_score(y, hard, average="macro")),
            "threshold": tau_used,
            "test_suppression": 0.0,
            "tp": int(np.sum((y == 1) & hard)),
            "fp": int(np.sum((y == 0) & hard)),
            "tn": int(np.sum((y == 0) & ~hard)),
            "fn": int(np.sum((y == 1) & ~hard)),
        })
        preds.update({"y": y, "p_test": p})

    if te_unseen is not None:
        x_un = _encode(release, te_unseen)
        if len(x_un["y"]) != len(te_unseen):
            raise ValueError("Mapping dropped unseen holdout records (violates 0% suppression).")
        p_un = model["model"].predict_proba(x_un["x_flat"])[:, 1].astype(np.float64)
        y_un = x_un["y"]
        hard_un = p_un >= tau_used
        row.update({
            "unseen_ap": float(average_precision_score(y_un, p_un)),
            "unseen_auc": float(roc_auc_score(y_un, p_un)),
            "unseen_macro_f1": float(f1_score(y_un, hard_un, average="macro")),
            "unseen_tp": int(np.sum((y_un == 1) & hard_un)),
            "unseen_fp": int(np.sum((y_un == 0) & hard_un)),
            "unseen_tn": int(np.sum((y_un == 0) & ~hard_un)),
            "unseen_fn": int(np.sum((y_un == 1) & ~hard_un)),
        })
        preds.update({"y_unseen": y_un, "p_unseen": p_un})

    if dest_npz is not None:
        dest_npz.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(dest_npz, **preds)

    return row, model["p_val"], anon_fair


def _fit_method(
    tr: pd.DataFrame,
    spec: DatasetSpec,
    method_id: str,
    k: int,
    l: int,
    t: float,
    l_mode: str,
    seed: int,
    fum_policy: Optional[SafeAnonymityPolicy] = None,
    queries: Optional[List[CountQuery]] = None,
) -> Tuple[Tuple[ReleasedEquivalenceModel, np.ndarray, np.ndarray], str, str, str]:
    if method_id == "FUM":
        if fum_policy is None:
            raise ValueError("SafeAnonymity requires a locked SafeAnonymityPolicy.")
        rel = fit_anonymizer(
            tr, spec, "safe_anonymity", k, l, t,
            l_mode=l_mode, seed=seed, utility_policy=fum_policy, audit_published_qi=True,
        )
        return rel, "SafeAnonymity", "", "proposal"

    method, doi, evidence = BASELINES[method_id]
    if method in PUBLISHED_METHODS and (l > 1 or t < 1 or l_mode != "distinct"):
        method += "_klt"
    rel = fit_anonymizer(
        tr, spec, method, k, l, t,
        l_mode=l_mode, seed=seed, audit_published_qi=True,
    )
    return rel, method, doi, evidence


def phase_tune(dataset_id: str, threads: int) -> Dict[str, Any]:
    """Compute Train Mondrian risk caps and select SafeAnonymity on Validation only."""
    out_dir = RESULTS_DIR / dataset_id
    sel_path = out_dir / "safe_anonymity_selection.json"
    m1_sha = sha256_file(out_dir / "experiment_config.json")
    dm_sha = sha256_file(out_dir / "data_manifest.json")
    tune_fp = _run_fingerprint({
        "dataset_id": dataset_id, "dm_sha": dm_sha, "m1_sha": m1_sha,
        "tune_grid": TUNE_GRID, "tol": M2_VAL_AP_TOL,
        "code": _core_code_sha256(),
    })
    if sel_path.exists():
        existing = json.loads(sel_path.read_text(encoding="utf-8"))
        if existing.get("tune_fingerprint") == tune_fp:
            print(f"[M2 EXISTS & VERIFIED] {sel_path}", flush=True)
            return existing

    # Exclude Test while selecting the policy.
    spec, frames, queries, manifest, _ = _load_verified_dataset(dataset_id, include_test=False)
    assert "test" not in frames and "test_unseen" not in frames
    tr, va = frames["train"], frames["val"]
    m1 = json.loads((out_dir / "experiment_config.json").read_text(encoding="utf-8"))
    k, l, t = m1["primary_klt"]["k"], m1["primary_klt"]["l"], m1["primary_klt"]["t"]
    l_mode = m1["primary_klt"]["l_mode"]

    val_dir = out_dir / "val_tuning"
    val_dir.mkdir(parents=True, exist_ok=True)

    with threadpool_limits(limits=threads):
        # 1. Fit Mondrian reference (B01) on Train to lock risk caps + record separate runtime cost
        b01_rows = []
        for seed in SEEDS:
            t0 = perf_counter()
            rel_b01, m_name, doi, ev = _fit_method(tr, spec, "B01", k, l, t, l_mode, seed)
            elapsed = perf_counter() - t0
            row, _, _ = _evaluate_release(
                None, rel_b01, tr, va, None, spec, queries,
                method_id="B01", method_name=m_name, doi=doi, implementation=ev,
                k=k, l=l, t=t, l_mode=l_mode, seed=seed,
            )
            row["measured_wall_seconds"] = float(elapsed)
            if row["status"] != "ok":
                raise RuntimeError(f"Mondrian reference B01 failed on {dataset_id} seed={seed}: {row}")
            b01_rows.append(row)

        link_cap = float(max(r["expected_linkage_acc"] for r in b01_rows))
        inf_cap = float(max(r["attr_inf_acc"] for r in b01_rows))
        mondrian_ref_sec = float(np.mean([r["anonymize_seconds"] for r in b01_rows]))
        signals = workload_signal(
            {col: tr[col].to_numpy() for col in spec.qi_cols},
            tr[spec.target_col].to_numpy(dtype=int),
        )

        # Select the policy on Train and Validation; keep Test excluded.
        sa_prior = float(tr[spec.sa_col].value_counts(normalize=True).max())
        all_rows = []
        candidates = []
        for c_idx, (strategy, sf, tw, ncp_w, rp, inf_fac, weak_frac) in enumerate(TUNE_GRID, 1):
            cand_id = f"C{c_idx:02d}"
            policy = SafeAnonymityPolicy(
                linkage_limit=link_cap,
                inference_limit=inf_cap,
                size_factor=sf,
                target_weight=tw,
                ncp_weight=ncp_w,
                risk_penalty=rp,
                inference_factor=inf_fac,
                strategy=strategy,
                weak_qi_fraction=weak_frac,
                use_qi_signal=True,
            )
            c_rows, probs, lifts = [], [], []
            ok = True
            for seed in SEEDS:
                try:
                    rel_tuple = fit_anonymizer(
                        tr, spec, "safe_anonymity", k, l, t,
                        l_mode=l_mode, seed=seed, utility_policy=policy, audit_published_qi=True,
                    )
                    if not rel_tuple[0].is_feasible:
                        ok = False
                        break
                    row, p_val, _ = _evaluate_release(
                        val_dir / f"{cand_id}_{seed}.npz",
                        rel_tuple, tr, va, None, spec, queries,
                        method_id="FUM", method_name="SafeAnonymity", doi="", implementation="proposal",
                        k=k, l=l, t=t, l_mode=l_mode, seed=seed, mondrian_ref_seconds=mondrian_ref_sec,
                    )
                    if row["status"] != "ok" or p_val is None:
                        ok = False
                        break
                    row["candidate"] = cand_id
                    c_rows.append(row)
                    probs.append(p_val)
                    lifts.append(float(np.max(rel_tuple[0].ec_sa_probs - rel_tuple[0].global_sa_dist)))
                except Exception:
                    ok = False
                    break
            if not ok:
                continue
            all_rows.extend(c_rows)
            mean_p_val = np.mean(probs, axis=0)
            tau_ens, val_f1_ens, _ = find_optimal_val_threshold(va[spec.target_col].to_numpy(dtype=int), mean_p_val)
            inf_max = float(max(r["attr_inf_acc"] for r in c_rows))
            lift_max = float(max(lifts))
            ncp_mean = float(np.mean([r["ncp"] for r in c_rows]))
            cq_nmae_mean = float(np.mean([r["cq_nmae"] for r in c_rows]))
            norm_inf_gain = max(0.0, (inf_max - sa_prior) / max(1.0 - sa_prior, 1e-9))
            composite_loss = 0.35 * ncp_mean + 0.35 * cq_nmae_mean + 0.30 * (norm_inf_gain + lift_max)
            entry = {
                "candidate": cand_id,
                "strategy": strategy,
                "policy": asdict(policy),
                "validation_ap": float(average_precision_score(va[spec.target_col], mean_p_val)),
                "validation_macro_f1": float(val_f1_ens),
                "locked_ensemble_threshold": float(tau_ens),
                "locked_seed_thresholds": {str(r["seed"]): float(r["val_threshold"]) for r in c_rows},
                "ncp": ncp_mean,
                "cq_mae": float(np.mean([r["cq_mae"] for r in c_rows])),
                "cq_nmae": cq_nmae_mean,
                "linkage": float(max(r["expected_linkage_acc"] for r in c_rows)),
                "prosecutor_max_risk": float(max(r["prosecutor_max_risk"] for r in c_rows)),
                "inference": inf_max,
                "max_sa_lift": lift_max,
                "composite_loss": float(composite_loss),
            }
            candidates.append(entry)
            print(
                f"[M2 {dataset_id}] {cand_id} ({strategy:8s}) sf={sf} tw={tw} rp={rp} if={inf_fac:.2f} wf={weak_frac:.2f} "
                f"val_AP={entry['validation_ap']:.5f} ncp={ncp_mean:.4f} cq={entry['cq_mae']:.1f} "
                f"inf={inf_max:.4f} lift={lift_max:.4f} J={composite_loss:.4f}",
                flush=True,
            )

    if not candidates:
        raise RuntimeError(f"No feasible SafeAnonymity candidate found on {dataset_id}")

    pd.DataFrame(all_rows).to_csv(out_dir / "val_tuning_runs.csv", index=False)
    pd.DataFrame(candidates).to_csv(out_dir / "val_tuning_ranking.csv", index=False)
    # Multi-criteria validation selection: among feasible candidates within M2_VAL_AP_TOL of best Validation AUPRC,
    # minimize composite Privacy-Utility Loss J = 0.35*NCP + 0.35*CQ_NMAE + 0.30*(norm_SA_inf_gain + max_SA_lift)
    best_val_ap = max(c["validation_ap"] for c in candidates)
    near_top = [c for c in candidates if c["validation_ap"] >= best_val_ap - M2_VAL_AP_TOL]
    winner = min(
        near_top,
        key=lambda c: (c["composite_loss"], -c["validation_ap"], c["prosecutor_max_risk"], c["candidate"]),
    )

    payload = {
        "dataset_id": dataset_id,
        "milestone": "M2_validation_locked_before_test",
        "test_file_loaded_during_m2": False,
        "test_cases_used_for_selection": 0,
        "tune_fingerprint": tune_fp,
        "data_manifest_sha256": dm_sha,
        "milestone1_lock_sha256": m1_sha,
        "mondrian_reference": {
            "linkage_limit": link_cap,
            "inference_limit": inf_cap,
            "mondrian_ref_seconds_mean": mondrian_ref_sec,
            "per_seed": b01_rows,
        },
        "workload_signals": signals,
        "winner": winner,
        "best_validation_ap": float(best_val_ap),
        "val_ap_tolerance_for_pareto_tiebreak": float(M2_VAL_AP_TOL),
        "candidate_count": len(candidates),
        "selection_criterion": (
            f"Among feasible single-stage candidates within {M2_VAL_AP_TOL:.3f} of max Validation AUPRC under Train Mondrian risk caps, "
            "select lowest composite Privacy-Utility Loss J = 0.35*NCP + 0.35*CQ_NMAE + 0.30*(norm_SA_inf_gain + max_SA_lift), "
            "tie-broken by highest Validation AUPRC then lowest prosecutor_max_risk"
        ),
        "environment": _runtime_environment(threads),
    }
    write_json(sel_path, payload)
    print(
        f"[M2 LOCKED] {dataset_id}: winner={winner['candidate']} ({winner['strategy']}) "
        f"val_AP={winner['validation_ap']:.5f} ncp={winner['ncp']:.4f} cq={winner['cq_mae']:.1f} "
        f"inf={winner['inference']:.4f} pros={winner['prosecutor_max_risk']:.4f}",
        flush=True,
    )
    return payload


def phase_lock_thresholds(dataset_id: str, methods: Tuple[str, ...], phase_name: str, threads: int) -> Dict[str, Any]:
    """Lock Validation GradientBoosting thresholds tau* for all methods before reading Test."""
    out_dir = RESULTS_DIR / dataset_id
    lock_path = out_dir / f"val_thresholds_{phase_name}.json"
    sel = json.loads((out_dir / "safe_anonymity_selection.json").read_text(encoding="utf-8"))
    dm_sha = sha256_file(out_dir / "data_manifest.json")
    m1_sha = sha256_file(out_dir / "experiment_config.json")
    m2_sha = sha256_file(out_dir / "safe_anonymity_selection.json")
    lock_fp = _run_fingerprint({
        "dataset_id": dataset_id, "phase": phase_name, "methods": list(methods),
        "dm_sha": dm_sha, "m1_sha": m1_sha, "m2_sha": m2_sha, "code": _core_code_sha256(),
    })
    if lock_path.exists():
        existing = json.loads(lock_path.read_text(encoding="utf-8"))
        if existing.get("lock_fingerprint") == lock_fp and "ensemble_thresholds" in existing:
            return existing

    # Exclude Test while selecting decision thresholds.
    spec, frames, queries, _, _ = _load_verified_dataset(dataset_id, include_test=False)
    assert "test" not in frames and "test_unseen" not in frames
    tr, va = frames["train"], frames["val"]
    y_val = va[spec.target_col].to_numpy(dtype=int)
    m1 = json.loads((out_dir / "experiment_config.json").read_text(encoding="utf-8"))
    k, l, t, l_mode = m1["primary_klt"]["k"], m1["primary_klt"]["l"], m1["primary_klt"]["t"], m1["primary_klt"]["l_mode"]
    fum_policy = _unpack_policy(sel["winner"]["policy"])

    locked: Dict[str, Dict[str, Any]] = {}
    ensemble_locked: Dict[str, Dict[str, Any]] = {}
    with threadpool_limits(limits=threads):
        for method_id in methods:
            locked[method_id] = {}
            mk, ml, mt = (1, 1, 1.0) if method_id == "RAW" else (k, l, t)
            if method_id == "FUM" and "locked_seed_thresholds" in sel["winner"] and "locked_ensemble_threshold" in sel["winner"]:
                for seed in SEEDS:
                    locked[method_id][str(seed)] = {
                        "status": "ok",
                        "tau_star": float(sel["winner"]["locked_seed_thresholds"][str(seed)]),
                    }
                ensemble_locked[method_id] = {
                    "status": "ok",
                    "tau_star": float(sel["winner"]["locked_ensemble_threshold"]),
                    "validation_ap": float(sel["winner"]["validation_ap"]),
                    "validation_macro_f1": float(sel["winner"]["validation_macro_f1"]),
                }
                continue
            p_vals_ok = []
            for seed in SEEDS:
                try:
                    rel_tuple, m_name, doi, ev = _fit_method(
                        tr, spec, method_id, mk, ml, mt, l_mode, seed,
                        fum_policy=fum_policy if method_id == "FUM" else None,
                        queries=queries,
                    )
                    row, p_val, _ = _evaluate_release(
                        None, rel_tuple, tr, va, None, spec, queries,
                        method_id=method_id, method_name=m_name, doi=doi, implementation=ev,
                        k=mk, l=ml, t=mt, l_mode=l_mode, seed=seed,
                    )
                    if row["status"] == "ok" and p_val is not None:
                        locked[method_id][str(seed)] = {
                            "status": "ok",
                            "tau_star": float(row["val_threshold"]),
                            "validation_ap": float(row["validation_ap"]),
                        }
                        p_vals_ok.append(p_val)
                    else:
                        locked[method_id][str(seed)] = {"status": row["status"], "reason": row.get("reason", "")}
                except Exception as exc:
                    locked[method_id][str(seed)] = {"status": "failed", "reason": str(exc)}
            if len(p_vals_ok) == len(SEEDS):
                p_val_mean = np.mean(p_vals_ok, axis=0)
                ens_tau, ens_f1, _ = find_optimal_val_threshold(y_val, p_val_mean)
                ensemble_locked[method_id] = {
                    "status": "ok",
                    "tau_star": float(ens_tau),
                    "validation_ap": float(average_precision_score(y_val, p_val_mean)),
                    "validation_macro_f1": float(ens_f1),
                }
            else:
                ensemble_locked[method_id] = {
                    "status": "incomplete",
                    "ok_seeds": len(p_vals_ok),
                }

    payload = {
        "dataset_id": dataset_id,
        "phase": phase_name,
        "milestone": "M2_thresholds_locked_before_test",
        "test_file_loaded": False,
        "lock_fingerprint": lock_fp,
        "milestone2_selection_sha256": m2_sha,
        "thresholds": locked,
        "ensemble_thresholds": ensemble_locked,
    }
    write_json(lock_path, payload)
    print(f"[M2 THRESHOLDS LOCKED] {dataset_id}/{phase_name}: {len(methods)} methods + ensemble tau* (test_file_loaded=False)", flush=True)
    return payload


def phase_lock_sweep_t050_thresholds(dataset_id: str, threads: int) -> Dict[str, Any]:
    """Lock 3-seed ensemble Validation thresholds for the CMS t=0.50 sweep without reading Test."""
    out_dir = RESULTS_DIR / dataset_id
    sweep_dir = out_dir / "sweep"
    sweep_dir.mkdir(parents=True, exist_ok=True)
    lock_path = sweep_dir / "val_thresholds_sweep_t050.json"
    sel = json.loads((out_dir / "safe_anonymity_selection.json").read_text(encoding="utf-8"))
    dm_sha = sha256_file(out_dir / "data_manifest.json")
    m1_sha = sha256_file(out_dir / "experiment_config.json")
    m2_sha = sha256_file(out_dir / "safe_anonymity_selection.json")
    lock_fp = _run_fingerprint({
        "dataset_id": dataset_id, "phase": "sweep_t050", "methods": list(SWEEP_METHODS),
        "klt": [20, 3, 0.50, "distinct"],
        "dm_sha": dm_sha, "m1_sha": m1_sha, "m2_sha": m2_sha, "code": _core_code_sha256(),
    })
    if lock_path.exists():
        existing = json.loads(lock_path.read_text(encoding="utf-8"))
        if existing.get("lock_fingerprint") == lock_fp and "ensemble_thresholds" in existing:
            return existing

    # Exclude Test split while locking validation thresholds.
    spec, frames, queries, _, _ = _load_verified_dataset(dataset_id, include_test=False)
    assert "test" not in frames and "test_unseen" not in frames
    tr, va = frames["train"], frames["val"]
    y_val = va[spec.target_col].to_numpy(dtype=int)
    locked_pol = _unpack_policy(sel["winner"]["policy"])
    k, l, t, l_mode = 20, 3, 0.50, "distinct"

    ensemble_locked: Dict[str, Dict[str, Any]] = {}
    b01_caps = {}
    with threadpool_limits(limits=threads):
        for method_id in SWEEP_METHODS:
            p_vals_ok = []
            for seed in SEEDS:
                fum_pol = None
                if method_id == "FUM":
                    link_lim = max(v[0] for v in b01_caps.values())
                    inf_lim = max(v[1] for v in b01_caps.values())
                    fum_pol = replace(locked_pol, linkage_limit=link_lim, inference_limit=inf_lim)
                rel_tuple, m_name, doi, ev = _fit_method(
                    tr, spec, method_id, k, l, t, l_mode, seed, fum_policy=fum_pol, queries=queries,
                )
                row, p_val, _ = _evaluate_release(
                    None, rel_tuple, tr, va, None, spec, queries,
                    method_id=method_id, method_name=m_name, doi=doi, implementation=ev,
                    k=k, l=l, t=t, l_mode=l_mode, seed=seed,
                )
                if row["status"] == "ok" and p_val is not None:
                    p_vals_ok.append(p_val)
                    if method_id == "B01":
                        b01_caps[seed] = (row["expected_linkage_acc"], row["attr_inf_acc"])
            if len(p_vals_ok) == len(SEEDS):
                p_val_mean = np.mean(p_vals_ok, axis=0)
                ens_tau, ens_f1, _ = find_optimal_val_threshold(y_val, p_val_mean)
                ensemble_locked[method_id] = {
                    "status": "ok",
                    "tau_star": float(ens_tau),
                    "validation_ap": float(average_precision_score(y_val, p_val_mean)),
                    "validation_macro_f1": float(ens_f1),
                }

    payload = {
        "dataset_id": dataset_id,
        "phase": "sweep_t050",
        "klt": [k, l, t, l_mode],
        "milestone": "M2_sweep_t050_thresholds_locked_before_test",
        "test_file_loaded": False,
        "lock_fingerprint": lock_fp,
        "ensemble_thresholds": ensemble_locked,
    }
    write_json(lock_path, payload)
    print(f"[M2 SWEEP t=0.50 THRESHOLDS LOCKED] {dataset_id}: {len(ensemble_locked)} methods (test_file_loaded=False)", flush=True)
    return payload


def run_matrix(dataset_id: str, methods: Tuple[str, ...], phase_name: str, threads: int) -> pd.DataFrame:
    """Run experiment matrix on Test using pre-locked config and Validation thresholds."""
    out_dir = RESULTS_DIR / dataset_id
    sel = json.loads((out_dir / "safe_anonymity_selection.json").read_text(encoding="utf-8"))
    # Lock Validation thresholds before opening test.parquet.
    thr_lock = phase_lock_thresholds(dataset_id, methods, phase_name, threads)

    # Now open verified Test (and unseen holdout if present)
    spec, frames, queries, _, _ = _load_verified_dataset(dataset_id, include_test=True, include_unseen=True)
    tr, va, te = frames["train"], frames["val"], frames["test"]
    te_unseen = frames.get("test_unseen")
    m1 = json.loads((out_dir / "experiment_config.json").read_text(encoding="utf-8"))
    k, l, t, l_mode = m1["primary_klt"]["k"], m1["primary_klt"]["l"], m1["primary_klt"]["t"], m1["primary_klt"]["l_mode"]
    fum_policy = _unpack_policy(sel["winner"]["policy"])
    mondrian_ref_sec = float(sel["mondrian_reference"]["mondrian_ref_seconds_mean"])
    dm_sha = sha256_file(out_dir / "data_manifest.json")
    m1_sha = sha256_file(out_dir / "experiment_config.json")
    m2_sha = sha256_file(out_dir / "safe_anonymity_selection.json")
    thr_sha = sha256_file(out_dir / f"val_thresholds_{phase_name}.json")
    code_sha = _core_code_sha256()

    phase_dir = out_dir / phase_name
    cases_dir = phase_dir / "cases"
    cases_dir.mkdir(parents=True, exist_ok=True)
    write_json(phase_dir / "run_manifest.json", {
        "dataset_id": dataset_id,
        "phase": phase_name,
        "methods": list(methods),
        "seeds": list(SEEDS),
        "klt": [k, l, t, l_mode],
        "has_unseen_holdout": te_unseen is not None,
        "milestone1_sha256": m1_sha,
        "milestone2_sha256": m2_sha,
        "milestone2_thresholds_sha256": thr_sha,
        "environment": _runtime_environment(threads),
    })

    rows = []
    anon_fair_rows = []
    with threadpool_limits(limits=threads):
        for method_id in methods:
            mk, ml, mt = (1, 1, 1.0) if method_id == "RAW" else (k, l, t)
            for seed in SEEDS:
                stem = f"{method_id}_{mk}_{ml}_{mt:.2f}_{l_mode}_{seed}"
                json_path = cases_dir / f"{stem}.json"
                fair_path = cases_dir / f"{stem}_anon_fair.json"
                thr_entry = thr_lock["thresholds"].get(method_id, {}).get(str(seed), {})
                locked_tau = thr_entry.get("tau_star") if thr_entry.get("status") == "ok" else None
                fp = _run_fingerprint({
                    "dataset_id": dataset_id, "phase": phase_name, "method_id": method_id,
                    "klt": [mk, ml, mt, l_mode], "seed": seed, "dm_sha": dm_sha,
                    "m1_sha": m1_sha, "m2_sha": m2_sha, "thr_sha": thr_sha,
                    "locked_tau": locked_tau, "has_unseen": te_unseen is not None,
                    "policy": asdict(fum_policy) if method_id == "FUM" else None,
                    "code": code_sha,
                })
                if json_path.exists():
                    cached = json.loads(json_path.read_text(encoding="utf-8"))
                    if cached.get("run_fingerprint") == fp and (fair_path.exists() or cached["status"] != "ok"):
                        rows.append(cached)
                        if fair_path.exists():
                            af = json.loads(fair_path.read_text(encoding="utf-8"))
                            for g in af["groups"]:
                                anon_fair_rows.append({"method_id": method_id, "seed": seed, **g})
                        continue
                try:
                    rel_tuple, m_name, doi, ev = _fit_method(
                        tr, spec, method_id, mk, ml, mt, l_mode, seed,
                        fum_policy=fum_policy if method_id == "FUM" else None,
                        queries=queries,
                    )
                    row, _, af = _evaluate_release(
                        cases_dir / f"{stem}.npz",
                        rel_tuple, tr, va, te, spec, queries,
                        method_id=method_id, method_name=m_name, doi=doi, implementation=ev,
                        k=mk, l=ml, t=mt, l_mode=l_mode, seed=seed,
                        mondrian_ref_seconds=mondrian_ref_sec if method_id == "FUM" else 0.0,
                        locked_threshold=locked_tau,
                        te_unseen=te_unseen,
                        run_fingerprint=fp,
                    )
                except Exception as exc:
                    row = {
                        "dataset": dataset_id, "method_id": method_id, "method": method_id,
                        "doi": BASELINES.get(method_id, ("", "", ""))[1] if method_id in BASELINES else "",
                        "k": mk, "l": ml, "t": mt, "l_mode": l_mode, "emd_mode": spec.emd_mode,
                        "seed": seed, "predictor": PREDICTOR_NAME, "status": "failed", "reason": str(exc),
                        "run_fingerprint": fp,
                    }
                    af = None
                write_json(json_path, row)
                rows.append(row)
                if af is not None:
                    write_json(fair_path, af)
                    for g in af["groups"]:
                        anon_fair_rows.append({"method_id": method_id, "seed": seed, **g})
                ap_str = (
                    f"test_AP={row['test_ap']:.4f}"
                    + (f" unseen_AP={row['unseen_ap']:.4f}" if "unseen_ap" in row else "")
                    + f" ncp={row['ncp']:.4f} cq_mae={row['cq_mae']:.1f} t={row['total_anonymize_seconds']:.2f}s"
                    if row["status"] == "ok" else row.get("reason", "")
                )
                print(f"[{phase_name} {dataset_id}] {stem:32s} {row['status']:10s} {ap_str}", flush=True)

    runs_df = pd.DataFrame(rows)
    runs_df.to_csv(phase_dir / "runs.csv", index=False)
    if anon_fair_rows:
        pd.DataFrame(anon_fair_rows).to_csv(phase_dir / "group_anonymization_runs.csv", index=False)
    return runs_df


def phase_lock_sweep_thresholds(dataset_id: str, threads: int) -> Dict[str, Any]:
    """Lock per-seed and 3-seed ensemble Validation thresholds for sweep configs without reading Test."""
    out_dir = RESULTS_DIR / dataset_id
    sweep_dir = out_dir / "sweep"
    sweep_dir.mkdir(parents=True, exist_ok=True)
    lock_path = sweep_dir / "val_thresholds_sweep.json"
    t050_lock_path = sweep_dir / "val_thresholds_sweep_t050.json"
    sel = json.loads((out_dir / "safe_anonymity_selection.json").read_text(encoding="utf-8"))
    dm_sha = sha256_file(out_dir / "data_manifest.json")
    m1_sha = sha256_file(out_dir / "experiment_config.json")
    m2_sha = sha256_file(out_dir / "safe_anonymity_selection.json")
    lock_fp = _run_fingerprint({
        "dataset_id": dataset_id, "phase": "sweep_all", "methods": list(SWEEP_METHODS),
        "configs": [list(c) for c in SWEEP_CONFIGS],
        "dm_sha": dm_sha, "m1_sha": m1_sha, "m2_sha": m2_sha, "code": _core_code_sha256(),
    })
    if lock_path.exists() and t050_lock_path.exists():
        existing = json.loads(lock_path.read_text(encoding="utf-8"))
        if existing.get("lock_fingerprint") == lock_fp and "ensemble_thresholds" in existing:
            return existing

    # Exclude Test split while locking sweep thresholds.
    spec, frames, queries, _, _ = _load_verified_dataset(dataset_id, include_test=False)
    assert "test" not in frames and "test_unseen" not in frames
    tr, va = frames["train"], frames["val"]
    y_val = va[spec.target_col].to_numpy(dtype=int)
    locked_pol = _unpack_policy(sel["winner"]["policy"])

    locked_seed: Dict[str, Dict[str, Dict[str, Any]]] = {}
    locked_ens: Dict[str, Dict[str, Dict[str, Any]]] = {}
    det_cache: Dict[Tuple[Any, ...], Any] = {}
    with threadpool_limits(limits=threads):
        for k, l, t, l_mode in SWEEP_CONFIGS:
            cfg_key = f"{k}_{l}_{t:.2f}_{l_mode}"
            locked_seed[cfg_key] = {}
            locked_ens[cfg_key] = {}
            b01_caps = {}
            for method_id in SWEEP_METHODS:
                locked_seed[cfg_key][method_id] = {}
                p_vals_ok = []
                for seed in SEEDS:
                    try:
                        fum_pol = None
                        if method_id == "FUM":
                            if not b01_caps:
                                raise ValueError("Mondrian reference infeasible at this (k, l, t) setting")
                            link_lim = max(v[0] for v in b01_caps.values())
                            inf_lim = max(v[1] for v in b01_caps.values())
                            fum_pol = replace(locked_pol, linkage_limit=link_lim, inference_limit=inf_lim)
                        ckey = (method_id, k, l, t, l_mode)
                        if method_id in ("B01", "B07", "B08", "B09", "FUM") and ckey in det_cache:
                            rel_tuple, m_name, doi, ev = det_cache[ckey]
                        else:
                            rel_tuple, m_name, doi, ev = _fit_method(
                                tr, spec, method_id, k, l, t, l_mode, seed, fum_policy=fum_pol, queries=queries,
                            )
                            if method_id in ("B01", "B07", "B08", "B09", "FUM"):
                                det_cache[ckey] = (rel_tuple, m_name, doi, ev)
                        row, p_val, _ = _evaluate_release(
                            None, rel_tuple, tr, va, None, spec, queries,
                            method_id=method_id, method_name=m_name, doi=doi, implementation=ev,
                            k=k, l=l, t=t, l_mode=l_mode, seed=seed,
                        )
                        if row["status"] == "ok" and p_val is not None:
                            locked_seed[cfg_key][method_id][str(seed)] = {
                                "status": "ok",
                                "tau_star": float(row["val_threshold"]),
                                "validation_ap": float(row["validation_ap"]),
                            }
                            p_vals_ok.append(p_val)
                            if method_id == "B01":
                                b01_caps[seed] = (row["expected_linkage_acc"], row["attr_inf_acc"])
                        else:
                            locked_seed[cfg_key][method_id][str(seed)] = {
                                "status": row["status"], "reason": row.get("reason", ""),
                            }
                    except Exception as exc:
                        locked_seed[cfg_key][method_id][str(seed)] = {"status": "failed", "reason": str(exc)}
                if len(p_vals_ok) == len(SEEDS):
                    p_val_mean = np.mean(p_vals_ok, axis=0)
                    ens_tau, ens_f1, _ = find_optimal_val_threshold(y_val, p_val_mean)
                    locked_ens[cfg_key][method_id] = {
                        "status": "ok",
                        "tau_star": float(ens_tau),
                        "validation_ap": float(average_precision_score(y_val, p_val_mean)),
                        "validation_macro_f1": float(ens_f1),
                    }
                else:
                    locked_ens[cfg_key][method_id] = {"status": "incomplete", "ok_seeds": len(p_vals_ok)}

    payload = {
        "dataset_id": dataset_id,
        "phase": "sweep",
        "configs": [list(c) for c in SWEEP_CONFIGS],
        "milestone": "M2_sweep_thresholds_locked_before_test",
        "test_file_loaded": False,
        "lock_fingerprint": lock_fp,
        "milestone2_selection_sha256": m2_sha,
        "thresholds": locked_seed,
        "ensemble_thresholds": locked_ens,
    }
    write_json(lock_path, payload)

    t050_key = "20_3_0.50_distinct"
    t050_payload = {
        "dataset_id": dataset_id,
        "phase": "sweep_t050",
        "klt": [20, 3, 0.50, "distinct"],
        "milestone": "M2_sweep_t050_thresholds_locked_before_test",
        "test_file_loaded": False,
        "lock_fingerprint": lock_fp,
        "parent_sweep_lock_sha256": sha256_file(lock_path),
        "thresholds": locked_seed[t050_key],
        "ensemble_thresholds": locked_ens[t050_key],
    }
    write_json(t050_lock_path, t050_payload)
    print(f"[M2 SWEEP THRESHOLDS LOCKED] {dataset_id}: {len(SWEEP_CONFIGS)} configs x {len(SWEEP_METHODS)} methods + ensemble tau* (test_file_loaded=False)", flush=True)
    return payload


def phase_sweep(dataset_id: str, threads: int) -> pd.DataFrame:
    """Sweep one parameter at a time around (20, 3, 0.25) plus entropy-l checks."""
    out_dir = RESULTS_DIR / dataset_id
    sel = json.loads((out_dir / "safe_anonymity_selection.json").read_text(encoding="utf-8"))
    # Lock sweep Validation thresholds before opening test.parquet.
    sw_thr_lock = phase_lock_sweep_thresholds(dataset_id, threads)

    spec, frames, queries, _, _ = _load_verified_dataset(dataset_id, include_test=True)
    tr, va, te = frames["train"], frames["val"], frames["test"]
    locked_pol = _unpack_policy(sel["winner"]["policy"])

    # Compute root SA entropy to report feasibility from both distinct count and frequency distribution
    sa_counts = tr[spec.sa_col].astype(str).value_counts().to_numpy(dtype=float)
    sa_p = sa_counts / sa_counts.sum()
    root_entropy_l = float(np.exp(-(sa_p * np.log(np.maximum(sa_p, 1e-15))).sum()))

    sweep_dir = out_dir / "sweep"
    cases_dir = sweep_dir / "cases"
    cases_dir.mkdir(parents=True, exist_ok=True)
    sw_thr_sha = sha256_file(sweep_dir / "val_thresholds_sweep.json")
    t050_thr_sha = sha256_file(sweep_dir / "val_thresholds_sweep_t050.json")
    write_json(sweep_dir / "sweep_manifest.json", {
        "dataset_id": dataset_id,
        "root_sa_distinct": int(len(sa_counts)),
        "root_sa_effective_entropy_l": root_entropy_l,
        "root_sa_distribution": {str(k): float(v) for k, v in zip(tr[spec.sa_col].astype(str).value_counts().index, sa_p)},
        "configs": [list(c) for c in SWEEP_CONFIGS],
        "methods": list(SWEEP_METHODS),
        "seeds": list(SEEDS),
        "milestone2_thresholds_sweep_sha256": sw_thr_sha,
        "milestone2_thresholds_sweep_t050_sha256": t050_thr_sha,
        "environment": _runtime_environment(threads),
    })

    dm_sha = sha256_file(out_dir / "data_manifest.json")
    m1_sha = sha256_file(out_dir / "experiment_config.json")
    m2_sha = sha256_file(out_dir / "safe_anonymity_selection.json")
    code_sha = _core_code_sha256()

    rows = []
    with threadpool_limits(limits=threads):
        for k, l, t, l_mode in SWEEP_CONFIGS:
            cfg_key = f"{k}_{l}_{t:.2f}_{l_mode}"
            b01_caps = {}
            for method_id in SWEEP_METHODS:
                for seed in SEEDS:
                    stem = f"{method_id}_{k}_{l}_{t:.2f}_{l_mode}_{seed}"
                    json_path = cases_dir / f"{stem}.json"
                    thr_entry = sw_thr_lock["thresholds"].get(cfg_key, {}).get(method_id, {}).get(str(seed), {})
                    locked_tau = thr_entry.get("tau_star") if thr_entry.get("status") == "ok" else None
                    fp = _run_fingerprint({
                        "dataset_id": dataset_id, "phase": "sweep", "method_id": method_id,
                        "klt": [k, l, t, l_mode], "seed": seed, "dm_sha": dm_sha,
                        "m1_sha": m1_sha, "m2_sha": m2_sha, "sw_thr_sha": sw_thr_sha,
                        "locked_tau": locked_tau,
                        "policy": asdict(locked_pol) if method_id == "FUM" else None,
                        "code": code_sha,
                    })
                    if json_path.exists():
                        row = json.loads(json_path.read_text(encoding="utf-8"))
                        if row.get("run_fingerprint") == fp:
                            rows.append(row)
                            if method_id == "B01" and row["status"] == "ok":
                                b01_caps[seed] = (row["expected_linkage_acc"], row["attr_inf_acc"], row["anonymize_seconds"])
                            continue
                    try:
                        fum_pol = None
                        ref_sec = 0.0
                        if method_id == "FUM":
                            if not b01_caps:
                                raise ValueError("Mondrian reference infeasible at this (k, l, t) setting")
                            link_lim = max(v[0] for v in b01_caps.values())
                            inf_lim = max(v[1] for v in b01_caps.values())
                            ref_sec = float(np.mean([v[2] for v in b01_caps.values()]))
                            fum_pol = replace(locked_pol, linkage_limit=link_lim, inference_limit=inf_lim)
                        rel_tuple, m_name, doi, ev = _fit_method(
                            tr, spec, method_id, k, l, t, l_mode, seed, fum_policy=fum_pol, queries=queries,
                        )
                        row, _, _ = _evaluate_release(
                            cases_dir / f"{stem}.npz",
                            rel_tuple, tr, va, te, spec, queries,
                            method_id=method_id, method_name=m_name, doi=doi, implementation=ev,
                            k=k, l=l, t=t, l_mode=l_mode, seed=seed, mondrian_ref_seconds=ref_sec,
                            locked_threshold=locked_tau, run_fingerprint=fp,
                        )
                    except Exception as exc:
                        row = {
                            "dataset": dataset_id, "method_id": method_id, "method": method_id,
                            "doi": BASELINES.get(method_id, ("", "", ""))[1] if method_id in BASELINES else "",
                            "k": k, "l": l, "t": t, "l_mode": l_mode, "emd_mode": spec.emd_mode,
                            "seed": seed, "predictor": PREDICTOR_NAME, "status": "infeasible", "reason": str(exc),
                            "run_fingerprint": fp,
                        }
                    write_json(json_path, row)
                    rows.append(row)
                    if method_id == "B01" and row["status"] == "ok":
                        b01_caps[seed] = (row["expected_linkage_acc"], row["attr_inf_acc"], row["anonymize_seconds"])
                    print(f"[sweep] {stem:32s} {row['status']:10s} {row.get('test_ap', row.get('reason', ''))}", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(sweep_dir / "runs.csv", index=False)
    return df


def _build_ablation_variants(full: SafeAnonymityPolicy, ref_sec: float) -> Dict[str, Tuple[SafeAnonymityPolicy, float, str]]:
    alt_tw = 0.0 if full.target_weight > 0 else 1.0
    alt_tw_desc = "Remove label gain term (target_weight=0.0)" if full.target_weight > 0 else "Enable label gain term (target_weight=1.0)"
    alt_strat = "direct" if full.strategy == "coalesce" else "coalesce"
    alt_strat_desc = (
        "Switch from coalescing to direct top-down partitioning (strategy=direct)"
        if full.strategy == "coalesce"
        else "Switch from direct top-down to coalescing partitioning (strategy=coalesce)"
    )
    return {
        "FUM_FULL": (full, ref_sec, "Full single-stage SafeAnonymity (locked M2)"),
        "FUM_NO_RISK_PENALTY": (
            replace(full, risk_penalty=0.0, inference_factor=1.0),
            ref_sec, "Remove TDR privacy-cost penalty and inference tightening (risk_penalty=0.0, inference_factor=1.0)",
        ),
        "FUM_NO_QI_SIGNAL": (
            replace(full, use_qi_signal=False, weak_qi_fraction=0.0),
            ref_sec, "Replace OOF log-loss QI utility weights with uniform weights (use_qi_signal=False)",
        ),
        "FUM_ALT_LABEL": (
            replace(full, target_weight=alt_tw),
            ref_sec, alt_tw_desc,
        ),
        "FUM_ALT_STRATEGY": (
            replace(full, strategy=alt_strat),
            ref_sec, alt_strat_desc,
        ),
        "FUM_NO_RISK_CAP": (
            replace(full, linkage_limit=1.0, inference_limit=1.0, inference_factor=1.0),
            0.0, "Remove release-wide linkage/inference risk caps (linkage=1.0, inference=1.0)",
        ),
    }


def phase_lock_ablation_thresholds(dataset_id: str, threads: int) -> Dict[str, Any]:
    """Lock per-seed and 3-seed ensemble Validation thresholds for ablation variants without reading Test."""
    out_dir = RESULTS_DIR / dataset_id
    abl_dir = out_dir / "ablation"
    abl_dir.mkdir(parents=True, exist_ok=True)
    lock_path = abl_dir / "val_thresholds_ablation.json"
    sel = json.loads((out_dir / "safe_anonymity_selection.json").read_text(encoding="utf-8"))
    dm_sha = sha256_file(out_dir / "data_manifest.json")
    m1_sha = sha256_file(out_dir / "experiment_config.json")
    m2_sha = sha256_file(out_dir / "safe_anonymity_selection.json")
    full = _unpack_policy(sel["winner"]["policy"])
    ref_sec = float(sel["mondrian_reference"]["mondrian_ref_seconds_mean"])
    variants = _build_ablation_variants(full, ref_sec)
    lock_fp = _run_fingerprint({
        "dataset_id": dataset_id, "phase": "ablation",
        "variants": {k: asdict(v[0]) for k, v in variants.items()},
        "dm_sha": dm_sha, "m1_sha": m1_sha, "m2_sha": m2_sha, "code": _core_code_sha256(),
    })
    if lock_path.exists():
        existing = json.loads(lock_path.read_text(encoding="utf-8"))
        if existing.get("lock_fingerprint") == lock_fp and "ensemble_thresholds" in existing:
            return existing

    # Exclude Test split while locking ablation thresholds.
    spec, frames, queries, _, _ = _load_verified_dataset(dataset_id, include_test=False)
    assert "test" not in frames and "test_unseen" not in frames
    tr, va = frames["train"], frames["val"]
    y_val = va[spec.target_col].to_numpy(dtype=int)
    m1 = json.loads((out_dir / "experiment_config.json").read_text(encoding="utf-8"))
    k, l, t, l_mode = m1["primary_klt"]["k"], m1["primary_klt"]["l"], m1["primary_klt"]["t"], m1["primary_klt"]["l_mode"]

    locked_seed: Dict[str, Dict[str, Any]] = {}
    locked_ens: Dict[str, Dict[str, Any]] = {}
    with threadpool_limits(limits=threads):
        for var_id, (pol, rsec, _) in variants.items():
            locked_seed[var_id] = {}
            p_vals_ok = []
            for seed in SEEDS:
                try:
                    rel_tuple, *_ = _fit_method(
                        tr, spec, "FUM", k, l, t, l_mode, seed,
                        fum_policy=pol, queries=queries,
                    )
                    row, p_val, _ = _evaluate_release(
                        None, rel_tuple, tr, va, None, spec, queries,
                        method_id=var_id, method_name=var_id, doi="", implementation="ablation",
                        k=k, l=l, t=t, l_mode=l_mode, seed=seed, mondrian_ref_seconds=rsec,
                    )
                    if row["status"] == "ok" and p_val is not None:
                        locked_seed[var_id][str(seed)] = {
                            "status": "ok",
                            "tau_star": float(row["val_threshold"]),
                            "validation_ap": float(row["validation_ap"]),
                        }
                        p_vals_ok.append(p_val)
                    else:
                        locked_seed[var_id][str(seed)] = {"status": row["status"], "reason": row.get("reason", "")}
                except Exception as exc:
                    locked_seed[var_id][str(seed)] = {"status": "failed", "reason": str(exc)}
            if len(p_vals_ok) == len(SEEDS):
                p_val_mean = np.mean(p_vals_ok, axis=0)
                ens_tau, ens_f1, _ = find_optimal_val_threshold(y_val, p_val_mean)
                locked_ens[var_id] = {
                    "status": "ok",
                    "tau_star": float(ens_tau),
                    "validation_ap": float(average_precision_score(y_val, p_val_mean)),
                    "validation_macro_f1": float(ens_f1),
                }
            else:
                locked_ens[var_id] = {"status": "incomplete", "ok_seeds": len(p_vals_ok)}

    payload = {
        "dataset_id": dataset_id,
        "phase": "ablation",
        "milestone": "M2_ablation_thresholds_locked_before_test",
        "test_file_loaded": False,
        "lock_fingerprint": lock_fp,
        "milestone2_selection_sha256": m2_sha,
        "thresholds": locked_seed,
        "ensemble_thresholds": locked_ens,
    }
    write_json(lock_path, payload)
    print(f"[M2 ABLATION THRESHOLDS LOCKED] {dataset_id}: {len(variants)} variants + ensemble tau* (test_file_loaded=False)", flush=True)
    return payload


def phase_ablation(dataset_id: str, threads: int) -> pd.DataFrame:
    """One-component-at-a-time ablation of SafeAnonymity using pre-locked thresholds."""
    out_dir = RESULTS_DIR / dataset_id
    sel = json.loads((out_dir / "safe_anonymity_selection.json").read_text(encoding="utf-8"))
    # Lock ablation Validation thresholds before opening test.parquet.
    abl_thr_lock = phase_lock_ablation_thresholds(dataset_id, threads)

    spec, frames, queries, _, _ = _load_verified_dataset(dataset_id, include_test=True, include_unseen=True)
    tr, va, te = frames["train"], frames["val"], frames["test"]
    te_unseen = frames.get("test_unseen")
    m1 = json.loads((out_dir / "experiment_config.json").read_text(encoding="utf-8"))
    k, l, t, l_mode = m1["primary_klt"]["k"], m1["primary_klt"]["l"], m1["primary_klt"]["t"], m1["primary_klt"]["l_mode"]
    full = _unpack_policy(sel["winner"]["policy"])
    ref_sec = float(sel["mondrian_reference"]["mondrian_ref_seconds_mean"])
    dm_sha = sha256_file(out_dir / "data_manifest.json")
    m1_sha = sha256_file(out_dir / "experiment_config.json")
    m2_sha = sha256_file(out_dir / "safe_anonymity_selection.json")
    abl_dir = out_dir / "ablation"
    abl_thr_sha = sha256_file(abl_dir / "val_thresholds_ablation.json")
    code_sha = _core_code_sha256()

    variants = _build_ablation_variants(full, ref_sec)
    cases_dir = abl_dir / "cases"
    cases_dir.mkdir(parents=True, exist_ok=True)
    write_json(abl_dir / "ablation_manifest.json", {
        "dataset_id": dataset_id,
        "phase": "ablation",
        "variants": list(variants.keys()),
        "seeds": list(SEEDS),
        "klt": [k, l, t, l_mode],
        "milestone1_sha256": m1_sha,
        "milestone2_sha256": m2_sha,
        "milestone2_thresholds_ablation_sha256": abl_thr_sha,
        "environment": _runtime_environment(threads),
    })

    rows = []
    with threadpool_limits(limits=threads):
        for var_id, (pol, rsec, desc) in variants.items():
            for seed in SEEDS:
                stem = f"{var_id}_{k}_{l}_{t:.2f}_{l_mode}_{seed}"
                json_path = cases_dir / f"{stem}.json"
                thr_entry = abl_thr_lock["thresholds"].get(var_id, {}).get(str(seed), {})
                locked_tau = thr_entry.get("tau_star") if thr_entry.get("status") == "ok" else None
                fp = _run_fingerprint({
                    "dataset_id": dataset_id, "phase": "ablation", "var_id": var_id,
                    "klt": [k, l, t, l_mode], "seed": seed, "dm_sha": dm_sha,
                    "m1_sha": m1_sha, "m2_sha": m2_sha, "abl_thr_sha": abl_thr_sha,
                    "locked_tau": locked_tau, "policy": asdict(pol), "code": code_sha,
                })
                if json_path.exists():
                    cached = json.loads(json_path.read_text(encoding="utf-8"))
                    if cached.get("run_fingerprint") == fp:
                        rows.append(cached)
                        continue
                try:
                    rel_tuple, *_ = _fit_method(
                        tr, spec, "FUM", k, l, t, l_mode, seed,
                        fum_policy=pol, queries=queries,
                    )
                    row, _, _ = _evaluate_release(
                        cases_dir / f"{stem}.npz",
                        rel_tuple, tr, va, te, spec, queries,
                        method_id=var_id, method_name=var_id, doi="", implementation="ablation",
                        k=k, l=l, t=t, l_mode=l_mode, seed=seed, mondrian_ref_seconds=rsec,
                        te_unseen=te_unseen, locked_threshold=locked_tau, run_fingerprint=fp,
                    )
                    row["ablation_description"] = desc
                except Exception as exc:
                    row = {
                        "dataset": dataset_id, "method_id": var_id, "method": var_id, "doi": "",
                        "k": k, "l": l, "t": t, "l_mode": l_mode, "emd_mode": spec.emd_mode,
                        "seed": seed, "predictor": PREDICTOR_NAME, "status": "infeasible",
                        "reason": str(exc), "ablation_description": desc, "run_fingerprint": fp,
                    }
                write_json(json_path, row)
                rows.append(row)
                print(f"[ablation] {stem:32s} {row['status']:10s} {row.get('test_ap', row.get('reason', ''))}", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(abl_dir / "runs.csv", index=False)
    return df


def _dominates(frame: pd.DataFrame, ix: Any) -> bool:
    row = frame.loc[ix]
    comp = frame.drop(index=ix)
    no_worse = (
        (comp.ap >= row.ap)
        & (comp.ncp <= row.ncp)
        & (comp.cq_mae <= row.cq_mae)
        & (comp.linkage <= row.linkage)
        & (comp.inference <= row.inference)
        & (comp.total_runtime <= row.total_runtime)
    )
    better = (
        (comp.ap > row.ap)
        | (comp.ncp < row.ncp)
        | (comp.cq_mae < row.cq_mae)
        | (comp.linkage < row.linkage)
        | (comp.inference < row.inference)
        | (comp.total_runtime < row.total_runtime)
    )
    return bool((no_worse & better).any())


def _error_analysis(
    dataset_id: str,
    spec: DatasetSpec,
    frames: Dict[str, pd.DataFrame],
    fum_policy: SafeAnonymityPolicy,
    k: int, l: int, t: float, l_mode: str,
    p_fum: np.ndarray, tau_fum: float,
    threads: int,
    queries: Optional[List[CountQuery]] = None,
) -> Dict[str, Any]:
    """Generate post-hoc explanation logs: generalized QI widths, high-risk ECs, FP/FN buckets, QI-drop sensitivity."""
    tr, va, te = frames["train"], frames["val"], frames["test"]
    with threadpool_limits(limits=threads):
        rel_tuple, *_ = _fit_method(
            tr, spec, "FUM", k, l, t, l_mode, 42, fum_policy=fum_policy, queries=queries,
        )
        rel, kept_idx, kept_ec = rel_tuple
        # 1. Per-QI generalization width/rate on Train published ECs
        sizes = np.asarray(rel.ec_sizes, dtype=float)
        weights = sizes / sizes.sum()
        qi_gen_summary = {}
        for col in spec.qi_num:
            rng = max(rel.num_global_ranges[col], 1e-12)
            widths = np.array([(b[col][1] - b[col][0]) / rng for b in rel.ec_num_bounds])
            qi_gen_summary[col] = {
                "type": "numerical",
                "weighted_mean_norm_width": float(np.dot(weights, widths)),
                "frac_full_domain": float(np.dot(weights, widths >= 0.999)),
                "frac_exact_point": float(np.dot(weights, widths <= 1e-9)),
            }
        for col in spec.qi_cat:
            tot_leaves = max(rel.dgh_node_leaf_counts[col]["*"], 1)
            gen_loss = np.array([
                (rel.dgh_node_leaf_counts[col].get(c[col], 1) - 1) / max(tot_leaves - 1, 1)
                for c in rel.ec_cat_vals
            ])
            suppressed_star = np.array([c[col] == "*" for c in rel.ec_cat_vals], dtype=float)
            qi_gen_summary[col] = {
                "type": "categorical",
                "weighted_mean_dgh_loss": float(np.dot(weights, gen_loss)),
                "frac_star_generalized": float(np.dot(weights, suppressed_star)),
            }

        # 2. Top 5 highest-risk ECs by linkage risk (1/|E|) and SA posterior
        ec_table = []
        for r, sz in enumerate(rel.ec_sizes):
            ec_table.append({
                "ec_id": int(r),
                "size": int(sz),
                "linkage_risk": float(1.0 / sz),
                "sa_mode_posterior": float(rel.ec_sa_probs[r].max()),
                "num_bounds": {c: [float(v[0]), float(v[1])] for c, v in rel.ec_num_bounds[r].items()},
                "cat_vals": dict(rel.ec_cat_vals[r]),
            })
        top_risk_ecs = sorted(ec_table, key=lambda x: (-x["linkage_risk"], -x["sa_mode_posterior"]))[:5]

        # 3. Aggregate FP/FN error buckets by Test-mapped EC (permitted aggregate synthetic profiles)
        te_ecs = rel.assign_df_to_ecs(te)
        y_te = te[spec.target_col].to_numpy(dtype=int)
        hard = (p_fum >= tau_fum).astype(int)
        fp_mask = (y_te == 0) & (hard == 1)
        fn_mask = (y_te == 1) & (hard == 0)
        bucket_rows = []
        for r in np.unique(te_ecs):
            m = te_ecs == r
            n_m = int(m.sum())
            if n_m < 10:
                continue
            bucket_rows.append({
                "ec_id": int(r),
                "test_rows": n_m,
                "fp_count": int(fp_mask[m].sum()),
                "fn_count": int(fn_mask[m].sum()),
                "fp_rate_in_ec": float(fp_mask[m].sum() / n_m),
                "fn_rate_in_ec": float(fn_mask[m].sum() / n_m),
                "num_bounds": {c: [float(v[0]), float(v[1])] for c, v in rel.ec_num_bounds[int(r)].items()},
                "cat_vals": dict(rel.ec_cat_vals[int(r)]),
            })
        top_fp_buckets = sorted(bucket_rows, key=lambda x: (-x["fp_count"], -x["fp_rate_in_ec"]))[:5]
        top_fn_buckets = sorted(bucket_rows, key=lambda x: (-x["fn_count"], -x["fn_rate_in_ec"]))[:5]

        # 4. Leave-one-QI-out sensitivity on GradientBoosting (using released encoded feature blocks)
        x_tr = rel.encode_features(tr.iloc[kept_idx], kept_ec)
        x_va = _encode(rel, va)
        x_te = _encode(rel, te)
        base_model = train_sklearn_model(PREDICTOR_NAME, x_tr["x_flat"], x_tr["y"], x_va["x_flat"], x_va["y"], x_te["x_flat"], seed=42)
        base_ap = float(average_precision_score(x_te["y"], base_model["p_test"]))

        drop_sensitivity = []
        d_total = x_tr["x_flat"].shape[1]
        for col, drop_idx in x_tr["qi_feature_indices"].items():
            keep_idx = [i for i in range(d_total) if i not in drop_idx]
            if not keep_idx:
                continue
            m_drop = train_sklearn_model(
                PREDICTOR_NAME, x_tr["x_flat"][:, keep_idx], x_tr["y"],
                x_va["x_flat"][:, keep_idx], x_va["y"],
                x_te["x_flat"][:, keep_idx], seed=42,
            )
            ap_drop = float(average_precision_score(x_te["y"], m_drop["p_test"]))
            drop_sensitivity.append({
                "dropped_qi": col,
                "dropped_features": [x_tr["feature_names"][i] for i in drop_idx],
                "ap_without_qi": ap_drop,
                "ap_drop_from_full": float(base_ap - ap_drop),
            })
        drop_sensitivity.sort(key=lambda x: -x["ap_drop_from_full"])

    return {
        "dataset_id": dataset_id,
        "base_seed42_test_ap": base_ap,
        "qi_generalization_audit": qi_gen_summary,
        "top_high_risk_ecs": top_risk_ecs,
        "top_fp_error_buckets": top_fp_buckets,
        "top_fn_error_buckets": top_fn_buckets,
        "leave_one_qi_out_sensitivity": drop_sensitivity,
    }


def phase_posthoc(dataset_id: str, threads: int) -> dict:
    """Recompute QI sensitivity and error buckets using the saved Test predictions."""
    out_dir = RESULTS_DIR / dataset_id
    spec, frames, queries, _, _ = _load_verified_dataset(dataset_id)
    phase = "main" if spec.role == "main" else "external"
    config_path = out_dir / "experiment_config.json"
    selection_path = out_dir / "safe_anonymity_selection.json"
    threshold_path = out_dir / f"val_thresholds_{phase}.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    thresholds = json.loads(threshold_path.read_text(encoding="utf-8"))
    run_manifest_path = out_dir / phase / "run_manifest.json"
    run_manifest = json.loads(run_manifest_path.read_text(encoding="utf-8"))
    if thresholds.get("test_file_loaded") is not False:
        raise ValueError("Post-hoc analysis requires thresholds locked before Test.")
    if run_manifest["milestone2_thresholds_sha256"] != sha256_file(threshold_path):
        raise ValueError("Saved predictions and threshold lock do not match.")
    if run_manifest["milestone1_sha256"] != sha256_file(config_path) or run_manifest["milestone2_sha256"] != sha256_file(selection_path):
        raise ValueError("Saved predictions and experiment configuration do not match.")
    if selection["data_manifest_sha256"] != sha256_file(out_dir / "data_manifest.json"):
        raise ValueError("Saved policy and dataset manifest do not match.")
    if selection.get("test_file_loaded_during_m2") is not False:
        raise ValueError("Post-hoc analysis requires a Validation-locked policy.")
    settings = config["primary_klt"]
    k, l, t, mode = (settings[key] for key in ("k", "l", "t", "l_mode"))
    prediction_paths = []
    probabilities = []
    y = frames["test"][spec.target_col].to_numpy(dtype=int)
    for seed in SEEDS:
        path = out_dir / phase / "cases" / f"FUM_{k}_{l}_{t:.2f}_{mode}_{seed}.npz"
        with np.load(path, allow_pickle=False) as saved:
            np.testing.assert_array_equal(saved["y"], y)
            p_test = saved["p_test"]
            if p_test.shape != y.shape or not np.isfinite(p_test).all() or not ((0 <= p_test) & (p_test <= 1)).all():
                raise ValueError(f"Invalid saved probabilities: {path}")
            probabilities.append(p_test.copy())
        prediction_paths.append(path)
    tau = thresholds["ensemble_thresholds"]["FUM"]["tau_star"]
    analysis = _error_analysis(
        dataset_id, spec, frames, _unpack_policy(selection["winner"]["policy"]),
        k, l, t, mode, np.mean(probabilities, axis=0), tau, threads, queries,
    )
    analysis["provenance"] = {
        "sensitivity_seed": 42,
        "sensitivity_classifier": PREDICTOR_NAME,
        "error_bucket_predictions": "mean_probabilities_3_seeds",
        "error_bucket_threshold": tau,
        "data_manifest_sha256": sha256_file(out_dir / "data_manifest.json"),
        "selection_sha256": sha256_file(selection_path),
        "threshold_sha256": sha256_file(threshold_path),
        "prediction_sha256": {p.name: sha256_file(p) for p in prediction_paths},
        "environment": _runtime_environment(threads),
    }
    write_json(out_dir / "error_analysis.json", analysis)
    print(f"[POSTHOC DONE] {dataset_id}: {len(analysis['leave_one_qi_out_sensitivity'])} QIs", flush=True)
    return analysis


def phase_analyze(dataset_id: str, phase_name: str, threads: int) -> Dict[str, Any]:
    """Aggregate metrics, run paired bootstrap + Holm-Bonferroni, fairness CIs, and post-hoc logs."""
    out_dir = RESULTS_DIR / dataset_id
    phase_dir = out_dir / phase_name
    cases_dir = phase_dir / "cases"

    spec, frames, _, _, test_clusters = _load_verified_dataset(dataset_id)
    te = frames["test"]
    y = te[spec.target_col].to_numpy(dtype=int)
    runs = pd.read_csv(phase_dir / "runs.csv")
    ok_runs = runs[runs["status"] == "ok"].copy()

    sel = json.loads((out_dir / "safe_anonymity_selection.json").read_text(encoding="utf-8"))
    m1 = json.loads((out_dir / "experiment_config.json").read_text(encoding="utf-8"))
    thr_lock_path = out_dir / f"val_thresholds_{phase_name}.json"
    if not thr_lock_path.exists():
        raise FileNotFoundError(f"Missing pre-Test ensemble threshold lock: {thr_lock_path}")
    thr_lock = json.loads(thr_lock_path.read_text(encoding="utf-8"))
    if thr_lock.get("test_file_loaded") is not False or "ensemble_thresholds" not in thr_lock:
        raise ValueError(f"Threshold lock {thr_lock_path} must be generated with test_file_loaded=False and contain ensemble_thresholds.")
    k, l, t, l_mode = m1["primary_klt"]["k"], m1["primary_klt"]["l"], m1["primary_klt"]["t"], m1["primary_klt"]["l_mode"]

    summary_rows = []
    predictions: Dict[str, Tuple[np.ndarray, float]] = {}
    pred_fair_rows = []
    fair_disparities_by_method: Dict[str, Dict[str, Any]] = {}

    for method_id, grp in ok_runs.groupby("method_id"):
        if sorted(grp["seed"].astype(int).tolist()) != sorted(SEEDS):
            continue
        p_vals, p_tests = [], []
        y_val = None
        for r in grp.sort_values("seed").itertuples():
            stem = f"{r.method_id}_{int(r.k)}_{int(r.l)}_{float(r.t):.2f}_{r.l_mode}_{int(r.seed)}"
            with np.load(cases_dir / f"{stem}.npz", allow_pickle=False) as z:
                np.testing.assert_array_equal(z["y"], y)
                p_vals.append(z["p_val"])
                p_tests.append(z["p_test"])
                y_val = z["y_val"]
        p_val_mean = np.mean(p_vals, axis=0)
        p_test_mean = np.mean(p_tests, axis=0)
        ens_entry = thr_lock["ensemble_thresholds"].get(method_id, {})
        if ens_entry.get("status") != "ok":
            raise ValueError(f"Missing pre-locked ensemble threshold for {dataset_id}/{phase_name}/{method_id}")
        tau = float(ens_entry["tau_star"])
        predictions[method_id] = (p_test_mean, tau)

        pf = evaluate_group_prediction_fairness(te, y, p_test_mean, tau, spec)
        fair_disparities_by_method[method_id] = pf["disparities"]
        for g in pf["groups"]:
            pred_fair_rows.append({"dataset": dataset_id, "method_id": method_id, **g})

        summary_rows.append({
            "dataset": dataset_id,
            "method_id": method_id,
            "method": grp["method"].iloc[0],
            "doi": "" if pd.isna(grp["doi"].iloc[0]) else str(grp["doi"].iloc[0]),
            "val_ap": float(average_precision_score(y_val, p_val_mean)),
            "ap": float(average_precision_score(y, p_test_mean)),
            "auc": float(roc_auc_score(y, p_test_mean)),
            "macro_f1": float(f1_score(y, p_test_mean >= tau, average="macro")),
            "ap_std_seeds": float(grp["test_ap"].std(ddof=1)),
            "ncp": float(grp["ncp"].mean()),
            "dm_norm": float(grp["dm_norm"].mean()),
            "c_avg": float(grp["c_avg"].mean()),
            "cq_mae": float(grp["cq_mae"].mean()),
            "cq_bounded_mre": float(grp["cq_bounded_mre"].mean()),
            "cq_supported_mre": float(grp["cq_supported_mre"].mean()),
            "linkage": float(grp["expected_linkage_acc"].max()),
            "inference": float(grp["attr_inf_acc"].max()),
            "prosecutor_max_risk": float(grp["prosecutor_max_risk"].max()),
            "train_suppression_max": float(grp["train_suppression_rate"].max()),
            "min_k": float(grp["min_k"].min()),
            "min_l": float(grp["min_distinct_l"].min()),
            "max_emd": float(grp["max_emd"].max()),
            "anonymize_seconds": float(grp["anonymize_seconds"].mean()),
            "mondrian_ref_seconds": float(grp["mondrian_ref_seconds"].mean()),
            "total_runtime": float(grp["total_anonymize_seconds"].mean()),
            "mapping_ms_per_1k": float(grp["mapping_ms_per_1k"].mean()),
            "train_seconds": float(grp["train_seconds"].mean()),
            "rss_mb": float(grp["rss_after_mb"].max()),
            "max_eo_gap": float(max(d["eo_gap"] for d in pf["disparities"].values())),
            "max_fnr_gap": float(max(d["fnr_gap"] for d in pf["disparities"].values())),
            "max_fpr_gap": float(max(d["fpr_gap"] for d in pf["disparities"].values())),
            "max_group_ncp_gap": float(grp["max_group_ncp_gap"].mean()),
            "max_group_supp_gap": float(grp["max_group_supp_gap"].mean()),
            "tp": int(pf["overall"]["tp"]),
            "fp": int(pf["overall"]["fp"]),
            "tn": int(pf["overall"]["tn"]),
            "fn": int(pf["overall"]["fn"]),
        })

    table = pd.DataFrame(summary_rows)
    b01_row = table.set_index("method_id").loc["B01"]
    raw_ap = float(table.set_index("method_id").loc["RAW", "ap"])
    table["passes_risk_gate"] = (
        (table["linkage"] <= b01_row["linkage"] + 1e-12)
        & (table["inference"] <= b01_row["inference"] + 1e-12)
        & (table["method_id"] != "RAW")
    )
    table["ap_loss_from_raw"] = raw_ap - table["ap"]
    non_raw = table[table["method_id"] != "RAW"]
    table["pareto"] = [i in non_raw.index and not _dominates(non_raw, i) for i in table.index]
    table["eligible_rank"] = table["ap"].where(table["passes_risk_gate"]).rank(method="min", ascending=False)
    table = table.sort_values(["passes_risk_gate", "ap"], ascending=[False, False]).reset_index(drop=True)
    table.to_csv(out_dir / "summary.csv", index=False)
    pd.DataFrame(pred_fair_rows).to_csv(out_dir / "group_prediction_fairness.csv", index=False)

    # Paired bootstrap CI (2,000 resamples, clustered when test_clusters exists) + Holm-Bonferroni
    # Include ALL eligible baselines (ordered with best_val_baseline first) plus core baselines if absent
    peers = table[table["passes_risk_gate"] & table["method_id"].str.startswith("B")]
    best_val_baseline = peers.sort_values(["val_ap", "ncp", "method_id"], ascending=[False, True, True]).iloc[0]["method_id"]
    ref_ids = []
    for cand_ref in (best_val_baseline, *peers["method_id"].tolist(), "B07", "B08", "B09", "B01"):
        if cand_ref in predictions and cand_ref not in ref_ids:
            ref_ids.append(cand_ref)

    utility_contrasts = []
    fairness_contrasts = []
    if "FUM" in predictions:
        p_fum, tau_fum = predictions["FUM"]
        for ref_id in ref_ids:
            p_ref, tau_ref = predictions[ref_id]
            u_ci = _paired_bootstrap_ci(y, p_fum, p_ref, tau_fum, tau_ref, n_boot=2000, seed=42, groups=test_clusters)
            utility_contrasts.append({
                "candidate": "FUM",
                "reference": ref_id,
                "is_primary_val_reference": ref_id == best_val_baseline,
                **u_ci,
            })
            for gcol in spec.group_cols:
                f_ci = paired_group_fairness_ci(
                    y, p_fum, p_ref, tau_fum, tau_ref, te[gcol].to_numpy(),
                    n_boot=2000, seed=42, clusters=test_clusters,
                )
                fairness_contrasts.append({
                    "candidate": "FUM", "reference": ref_id, "group_by": gcol, **f_ci
                })

        if utility_contrasts:
            adj_ap = _holm_bonferroni([c["p_boot_auprc"] for c in utility_contrasts])
            adj_auc = _holm_bonferroni([c["p_boot_auroc"] for c in utility_contrasts])
            adj_f1 = _holm_bonferroni([c["p_boot_macro_f1"] for c in utility_contrasts])
            for c, p1, p2, p3 in zip(utility_contrasts, adj_ap, adj_auc, adj_f1):
                c["p_holm_auprc"] = p1
                c["p_holm_auroc"] = p2
                c["p_holm_macro_f1"] = p3
        if fairness_contrasts:
            adj_eo = _holm_bonferroni([c["p_boot_eo_gap"] for c in fairness_contrasts])
            for c, peo in zip(fairness_contrasts, adj_eo):
                c["p_holm_eo_gap"] = peo

        # Post-hoc explainability
        posthoc = _error_analysis(
            dataset_id, spec, frames, _unpack_policy(sel["winner"]["policy"]),
            k, l, t, l_mode, p_fum, tau_fum, threads,
        )
        write_json(out_dir / "error_analysis.json", posthoc)

    stats_payload = {
        "dataset_id": dataset_id,
        "clustered_bootstrap": test_clusters is not None,
        "n_boot": 2000,
        "ensemble_thresholds_prelocked_before_test": True,
        "threshold_lock_sha256": sha256_file(thr_lock_path),
        "best_eligible_val_baseline": best_val_baseline,
        "eligible_baselines_tested": [cid for cid in ref_ids if cid in set(peers["method_id"])],
        "auprc_tolerance": float(m1["success_criteria"]["h3_tradeoff_auprc_tolerance"]),
        "utility_contrasts": utility_contrasts,
        "fairness_contrasts": fairness_contrasts,
        "failed_or_infeasible_runs": (
            runs[runs["status"] != "ok"][[c for c in ("method_id", "seed", "status", "reason") if c in runs.columns]].to_dict("records")
        ),
    }
    write_json(out_dir / "paired_statistics.json", stats_payload)

    # --- Unseen Holdout Summary & Paired Bootstrap (strictly untouched post-design verification) ---
    unseen_preds: Dict[str, Tuple[np.ndarray, np.ndarray, float]] = {}
    for mid in ok_runs["method_id"].unique():
        mk, ml, mt = (1, 1, 1.0) if mid == "RAW" else (k, l, t)
        p_u_list, y_u = [], None
        for seed in SEEDS:
            npzp = cases_dir / f"{mid}_{mk}_{ml}_{mt:.2f}_{l_mode}_{seed}.npz"
            if npzp.exists():
                z = np.load(npzp)
                if "p_unseen" in z and "y_unseen" in z:
                    p_u_list.append(z["p_unseen"])
                    y_u = z["y_unseen"]
        if p_u_list and y_u is not None:
            tau_locked = float(predictions[mid][1])
            unseen_preds[mid] = (y_u, np.mean(p_u_list, axis=0), tau_locked)

    if unseen_preds:
        unseen_rows = []
        for mid, (y_u, p_u, tau_u) in unseen_preds.items():
            hard_u = p_u >= tau_u
            r_ref = table.set_index("method_id").loc[mid]
            unseen_rows.append({
                "dataset": dataset_id,
                "method_id": mid,
                "unseen_rows": int(len(y_u)),
                "unseen_ap": float(average_precision_score(y_u, p_u)),
                "unseen_auc": float(roc_auc_score(y_u, p_u)),
                "unseen_macro_f1": float(f1_score(y_u, hard_u, average="macro")),
                "locked_threshold": tau_u,
                "ncp": float(r_ref["ncp"]),
                "cq_mae": float(r_ref["cq_mae"]),
                "linkage": float(r_ref["linkage"]),
                "inference": float(r_ref["inference"]),
                "passes_risk_gate": bool(r_ref["passes_risk_gate"]),
            })
        unseen_df = pd.DataFrame(unseen_rows).sort_values(["passes_risk_gate", "unseen_ap"], ascending=[False, False])
        unseen_df.to_csv(out_dir / "unseen_holdout_summary.csv", index=False)

        unseen_contrasts = []
        if "FUM" in unseen_preds:
            y_u, p_fum_u, tau_fum_u = unseen_preds["FUM"]
            u_refs = []
            for cid in (best_val_baseline, *peers["method_id"].tolist(), "B07", "B08", "B09", "B01"):
                if cid and cid in unseen_preds and cid not in u_refs and cid != "FUM":
                    u_refs.append(cid)
            for ref_id in u_refs:
                _, p_ref_u, tau_ref_u = unseen_preds[ref_id]
                ci_u = _paired_bootstrap_ci(y_u, p_fum_u, p_ref_u, tau_fum_u, tau_ref_u, n_boot=2000, seed=42)
                unseen_contrasts.append({
                    "candidate": "FUM", "reference": ref_id,
                    "is_primary_val_reference": ref_id == best_val_baseline, **ci_u,
                })
            if unseen_contrasts:
                adj_ap = _holm_bonferroni([c["p_boot_auprc"] for c in unseen_contrasts])
                adj_auc = _holm_bonferroni([c["p_boot_auroc"] for c in unseen_contrasts])
                adj_f1 = _holm_bonferroni([c["p_boot_macro_f1"] for c in unseen_contrasts])
                for c, p1, p2, p3 in zip(unseen_contrasts, adj_ap, adj_auc, adj_f1):
                    c["p_holm_auprc"], c["p_holm_auroc"], c["p_holm_macro_f1"] = p1, p2, p3
        write_json(out_dir / "unseen_paired_statistics.json", {
            "dataset_id": dataset_id,
            "n_unseen_rows": int(len(next(iter(unseen_preds.values()))[0])),
            "n_boot": 2000,
            "ensemble_thresholds_prelocked_before_test": True,
            "threshold_lock_sha256": sha256_file(thr_lock_path),
            "best_eligible_val_baseline": best_val_baseline,
            "eligible_baselines_tested": [cid for cid in u_refs if cid in set(peers["method_id"])] if "FUM" in unseen_preds else [],
            "utility_contrasts": unseen_contrasts,
        })

    # Paired bootstrap for sweep t=0.50 using pre-locked Validation ensemble thresholds.
    sweep_cases_dir = out_dir / "sweep" / "cases"
    sw_thr_path = out_dir / "sweep" / "val_thresholds_sweep_t050.json"
    if sweep_cases_dir.exists() and sw_thr_path.exists():
        sw_thr = json.loads(sw_thr_path.read_text(encoding="utf-8"))
        if sw_thr.get("test_file_loaded") is not False:
            raise ValueError(f"Sweep threshold lock {sw_thr_path} must have test_file_loaded=False.")
        sw_preds: Dict[str, Tuple[np.ndarray, np.ndarray, float]] = {}
        for mid in SWEEP_METHODS:
            p_l, y_s = [], None
            for seed in SEEDS:
                zp = sweep_cases_dir / f"{mid}_20_3_0.50_distinct_{seed}.npz"
                if zp.exists():
                    z = np.load(zp)
                    if "p_test" in z and "y" in z:
                        p_l.append(z["p_test"])
                        y_s = z["y"]
            if p_l and y_s is not None and mid in sw_thr["ensemble_thresholds"]:
                tau_s = float(sw_thr["ensemble_thresholds"][mid]["tau_star"])
                sw_preds[mid] = (y_s, np.mean(p_l, axis=0), tau_s)
        if "FUM" in sw_preds and len(sw_preds) > 1:
            y_s, p_fum_s, tau_fum_s = sw_preds["FUM"]
            sw_contrasts = []
            for ref_id in ("B08", "B07", "B09", "B01"):
                if ref_id in sw_preds:
                    _, p_ref_s, tau_ref_s = sw_preds[ref_id]
                    ci_s = _paired_bootstrap_ci(y_s, p_fum_s, p_ref_s, tau_fum_s, tau_ref_s, n_boot=2000, seed=42)
                    sw_contrasts.append({"candidate": "FUM", "reference": ref_id, **ci_s})
            if sw_contrasts:
                adj_ap = _holm_bonferroni([c["p_boot_auprc"] for c in sw_contrasts])
                adj_auc = _holm_bonferroni([c["p_boot_auroc"] for c in sw_contrasts])
                adj_f1 = _holm_bonferroni([c["p_boot_macro_f1"] for c in sw_contrasts])
                for c, p1, p2, p3 in zip(sw_contrasts, adj_ap, adj_auc, adj_f1):
                    c["p_holm_auprc"], c["p_holm_auroc"], c["p_holm_macro_f1"] = p1, p2, p3
            write_json(out_dir / "sweep" / "sweep_t050_paired_statistics.json", {
                "dataset_id": dataset_id, "klt": [20, 3, 0.50, "distinct"], "n_boot": 2000,
                "ensemble_thresholds_prelocked_before_test": True,
                "threshold_lock_sha256": sha256_file(sw_thr_path),
                "utility_contrasts": sw_contrasts,
            })

    print(f"[ANALYZE DONE] {dataset_id} | best_val_baseline={best_val_baseline} | methods_ok={len(table)}", flush=True)
    return stats_payload


def phase_fit_safe_anonymity(dataset_id: str, threads: int) -> dict:
    """Run the locked single-stage SafeAnonymity configuration on Train for any official dataset."""
    dataset_dir = RESULTS_DIR / dataset_id
    m1 = json.loads((dataset_dir / "experiment_config.json").read_text(encoding="utf-8"))
    sel_path = dataset_dir / "safe_anonymity_selection.json"
    sel = json.loads(sel_path.read_text(encoding="utf-8"))
    if sel.get("test_file_loaded_during_m2") is not False:
        raise ValueError("Invalid Milestone-2 selection lock.")
    klt = {key: m1["primary_klt"][key] for key in ("k", "l", "t", "l_mode")}
    policy = _unpack_policy(sel["winner"]["policy"])

    spec, frames, _, _, _ = _load_verified_dataset(dataset_id, include_val=False, include_test=False)
    seed = SEEDS[0]
    with threadpool_limits(limits=threads):
        final, _, _ = fit_anonymizer(
            frames["train"], spec, "safe_anonymity",
            klt["k"], klt["l"], klt["t"], l_mode=klt["l_mode"],
            seed=seed, utility_policy=policy, audit_published_qi=True,
        )
    return {
        "algorithm": "SafeAnonymity",
        "dataset": dataset_id,
        "seed": seed,
        "klt": klt,
        "milestone2_selection_sha256": sha256_file(sel_path),
        "privacy": final.privacy_summary,
        "attack_risk": final.attack_summary,
        "max_sa_lift": float(np.max(final.ec_sa_probs - final.global_sa_dist)),
        "runtime_seconds": final.runtime_sec,
    }


def phase_classifiers(dataset_id: str, threads: int) -> pd.DataFrame:
    """Multi-classifier robustness check (GradientBoosting, RandomForest, LogisticRegression) using locked releases."""
    out_dir = RESULTS_DIR / dataset_id
    m1 = json.loads((out_dir / "experiment_config.json").read_text(encoding="utf-8"))
    sel = json.loads((out_dir / "safe_anonymity_selection.json").read_text(encoding="utf-8"))
    if sel.get("test_file_loaded_during_m2") is not False:
        raise ValueError("Invalid Milestone-2 selection lock.")
    k = int(m1["primary_klt"]["k"])
    l = int(m1["primary_klt"]["l"])
    t = float(m1["primary_klt"]["t"])
    l_mode = str(m1["primary_klt"]["l_mode"])
    policy = _unpack_policy(sel["winner"]["policy"])

    summary_path = out_dir / "summary.csv"
    gate_map: Dict[str, bool] = {}
    if summary_path.is_file():
        summ = pd.read_csv(summary_path)
        gate_map = {str(r["method_id"]): bool(r["passes_risk_gate"]) for _, r in summ.iterrows()}

    spec, frames, _, _, _ = _load_verified_dataset(dataset_id, include_val=True, include_test=True)
    tr, va, te = frames["train"], frames["val"], frames["test"]
    methods = MAIN_METHODS if spec.role == "main" else EXTERNAL_METHODS

    rows: List[Dict[str, Any]] = []
    with threadpool_limits(limits=threads):
        for method_id in methods:
            per_clf_val: Dict[str, List[np.ndarray]] = {c: [] for c in CLASSIFIER_NAMES}
            per_clf_test: Dict[str, List[np.ndarray]] = {c: [] for c in CLASSIFIER_NAMES}
            per_clf_seed_ap: Dict[str, List[float]] = {c: [] for c in CLASSIFIER_NAMES}
            per_clf_time: Dict[str, List[float]] = {c: [] for c in CLASSIFIER_NAMES}
            y_va_ref: Optional[np.ndarray] = None
            y_te_ref: Optional[np.ndarray] = None

            for seed in SEEDS:
                rel_tuple, _, _, _ = _fit_method(
                    tr, spec, method_id, k, l, t, l_mode, seed, fum_policy=policy if method_id == "FUM" else None
                )
                release, kept_idx, kept_ec = rel_tuple
                if not release.is_feasible:
                    raise RuntimeError(f"Release infeasible during classifier check: {dataset_id}/{method_id}/seed={seed}")
                x_tr = release.encode_features(tr.iloc[kept_idx], kept_ec)
                x_va = _encode(release, va)
                x_te = _encode(release, te)
                if len(x_va["y"]) != len(va) or len(x_te["y"]) != len(te):
                    raise ValueError("Mapping dropped Validation or Test records.")
                y_va_ref = x_va["y"]
                y_te_ref = x_te["y"]

                for clf_name in CLASSIFIER_NAMES:
                    res = train_sklearn_model(
                        clf_name, x_tr["x_flat"], x_tr["y"], x_va["x_flat"], x_va["y"], x_te["x_flat"], seed=seed
                    )
                    per_clf_val[clf_name].append(res["p_val"])
                    per_clf_test[clf_name].append(res["p_test"])
                    per_clf_seed_ap[clf_name].append(float(average_precision_score(y_te_ref, res["p_test"])))
                    per_clf_time[clf_name].append(float(res["train_time_sec"]))

            assert y_va_ref is not None and y_te_ref is not None
            for clf_name in CLASSIFIER_NAMES:
                p_val_ens = np.mean(per_clf_val[clf_name], axis=0)
                p_test_ens = np.mean(per_clf_test[clf_name], axis=0)
                tau_star, val_f1, _ = find_optimal_val_threshold(y_va_ref, p_val_ens)
                rows.append({
                    "dataset": dataset_id,
                    "classifier": clf_name,
                    "method_id": method_id,
                    "method": DISPLAY_NAMES[method_id],
                    "auprc": float(average_precision_score(y_te_ref, p_test_ens)),
                    "auroc": float(roc_auc_score(y_te_ref, p_test_ens)),
                    "macro_f1": float(f1_score(y_te_ref, p_test_ens >= tau_star, average="macro")),
                    "val_ap": float(average_precision_score(y_va_ref, p_val_ens)),
                    "val_macro_f1": float(val_f1),
                    "val_threshold": float(tau_star),
                    "ap_std_seeds": float(np.std(per_clf_seed_ap[clf_name], ddof=1)),
                    "train_seconds_mean": float(np.mean(per_clf_time[clf_name])),
                    "passes_risk_gate": bool(gate_map.get(method_id, False)),
                })

    df = pd.DataFrame(rows)
    df["eligible_rank"] = np.nan
    for clf_name in CLASSIFIER_NAMES:
        mask = (df["classifier"] == clf_name) & (df["passes_risk_gate"])
        ranked = df.loc[mask].sort_values("auprc", ascending=False).index
        for rank_idx, row_idx in enumerate(ranked, 1):
            df.at[row_idx, "eligible_rank"] = rank_idx
    df.to_csv(out_dir / "classifier_check.csv", index=False)
    print(f"[CLASSIFIERS DONE] {dataset_id} -> {out_dir / 'classifier_check.csv'} ({len(df)} rows)", flush=True)
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action",
        choices=("fit", "tune", "lock-thresholds", "main", "sweep", "ablation", "external", "analyze", "posthoc", "classifiers"),
    )
    parser.add_argument("--dataset", default="cms_synpuf_s4", choices=list(SPECS.keys()))
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()

    if args.action == "fit":
        print(json.dumps(phase_fit_safe_anonymity(args.dataset, args.threads), indent=2, allow_nan=False))
    elif args.action == "tune":
        phase_tune(args.dataset, args.threads)
    elif args.action == "lock-thresholds":
        if SPECS[args.dataset].role == "main":
            phase_lock_thresholds(args.dataset, MAIN_METHODS, "main", args.threads)
            phase_lock_sweep_t050_thresholds(args.dataset, args.threads)
        else:
            phase_lock_thresholds(args.dataset, EXTERNAL_METHODS, "external", args.threads)
    elif args.action == "main":
        run_matrix(args.dataset, MAIN_METHODS, "main", args.threads)
    elif args.action == "sweep":
        phase_sweep(args.dataset, args.threads)
    elif args.action == "ablation":
        phase_ablation(args.dataset, args.threads)
    elif args.action == "external":
        phase_tune(args.dataset, args.threads)
        run_matrix(args.dataset, EXTERNAL_METHODS, "external", args.threads)
        phase_analyze(args.dataset, "external", args.threads)
    elif args.action == "analyze":
        phase_name = "main" if SPECS[args.dataset].role == "main" else "external"
        phase_analyze(args.dataset, phase_name, args.threads)
    elif args.action == "classifiers":
        phase_classifiers(args.dataset, args.threads)
    elif args.action == "posthoc":
        phase_posthoc(args.dataset, args.threads)


if __name__ == "__main__":
    main()
