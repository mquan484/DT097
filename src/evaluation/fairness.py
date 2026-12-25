"""Group fairness metrics, paired disparity CIs, and split balance audits."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, fisher_exact
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

from src.anonymizers.anonymize import ReleasedEquivalenceModel
from src.config import DatasetSpec


def _confusion_rates(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, Any]:
    y_pos = y_true == 1
    y_neg = ~y_pos
    pred_pos = y_pred == 1
    tp = int((pred_pos & y_pos).sum())
    fp = int((pred_pos & y_neg).sum())
    fn = int((~pred_pos & y_pos).sum())
    tn = int((~pred_pos & y_neg).sum())
    n_pos = tp + fn
    n_neg = tn + fp
    fpr = float(fp / n_neg) if n_neg > 0 else float("nan")
    fnr = float(fn / n_pos) if n_pos > 0 else float("nan")
    tpr = float(tp / n_pos) if n_pos > 0 else float("nan")
    prec = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    f1_pos = float(2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 0.0
    return {
        "rows": int(len(y_true)),
        "positives": int(n_pos),
        "positive_rate": float(n_pos / max(len(y_true), 1)),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "fpr": fpr,
        "fnr": fnr,
        "tpr": tpr,
        "precision": prec,
        "f1_pos": f1_pos,
    }


def evaluate_group_prediction_fairness(
    test_df: pd.DataFrame,
    y_true: np.ndarray,
    p_pred: np.ndarray,
    threshold: float,
    spec: DatasetSpec,
    low_support_rows: int = 50,
    low_support_pos: int = 20,
) -> Dict[str, Any]:
    """Compute overall and per-group confusion matrices, FPR/FNR gaps, and low-support flags."""
    y_true = np.asarray(y_true, dtype=int)
    p_pred = np.asarray(p_pred, dtype=float)
    hard = (p_pred >= threshold).astype(int)
    overall = _confusion_rates(y_true, hard)
    overall["auprc"] = float(average_precision_score(y_true, p_pred)) if len(np.unique(y_true)) == 2 else float("nan")
    overall["auroc"] = float(roc_auc_score(y_true, p_pred)) if len(np.unique(y_true)) == 2 else float("nan")
    overall["macro_f1"] = float(f1_score(y_true, hard, average="macro"))

    group_rows: List[Dict[str, Any]] = []
    disparities: Dict[str, Dict[str, Any]] = {}
    for col in spec.group_cols:
        fprs, fnrs, f1s, auprcs = [], [], [], []
        for label, idx in test_df.groupby(col, sort=True).indices.items():
            yi = y_true[idx]
            pi = p_pred[idx]
            hi = hard[idx]
            stats = _confusion_rates(yi, hi)
            stats["group_by"] = col
            stats["group"] = str(label)
            stats["low_support"] = bool(stats["rows"] < low_support_rows or stats["positives"] < low_support_pos)
            stats["auprc"] = float(average_precision_score(yi, pi)) if len(np.unique(yi)) == 2 else float("nan")
            stats["auroc"] = float(roc_auc_score(yi, pi)) if len(np.unique(yi)) == 2 else float("nan")
            stats["macro_f1"] = float(f1_score(yi, hi, average="macro"))
            group_rows.append(stats)
            if not np.isnan(stats["fpr"]):
                fprs.append(stats["fpr"])
            if not np.isnan(stats["fnr"]):
                fnrs.append(stats["fnr"])
            if not np.isnan(stats["auprc"]):
                auprcs.append(stats["auprc"])
            f1s.append(stats["macro_f1"])
        fpr_gap = float(max(fprs) - min(fprs)) if len(fprs) >= 2 else 0.0
        fnr_gap = float(max(fnrs) - min(fnrs)) if len(fnrs) >= 2 else 0.0
        disparities[col] = {
            "fpr_gap": fpr_gap,
            "fnr_gap": fnr_gap,
            "eo_gap": float(max(fpr_gap, fnr_gap)),
            "auprc_gap": float(max(auprcs) - min(auprcs)) if len(auprcs) >= 2 else 0.0,
            "macro_f1_gap": float(max(f1s) - min(f1s)) if len(f1s) >= 2 else 0.0,
            "worst_group_fnr": float(max(fnrs)) if fnrs else float("nan"),
            "worst_group_fpr": float(max(fprs)) if fprs else float("nan"),
        }
    return {"overall": overall, "groups": group_rows, "disparities": disparities}


def evaluate_group_anonymization_fairness(
    train_df: pd.DataFrame,
    release: ReleasedEquivalenceModel,
    kept_indices: np.ndarray,
    kept_ec_ids: np.ndarray,
    spec: DatasetSpec,
) -> Dict[str, Any]:
    """Measure per-group Train suppression, NCP, linkage risk, and SA inference accuracy."""
    n = len(train_df)
    released_mask = np.zeros(n, dtype=bool)
    released_mask[kept_indices] = True
    row_ec = np.full(n, -1, dtype=np.int64)
    row_ec[kept_indices] = kept_ec_ids

    n_qi = max(len(spec.qi_cols), 1)
    ec_ncp = np.zeros(len(release.ec_sizes), dtype=np.float64)
    for r in range(len(release.ec_sizes)):
        loss = 0.0
        for col in spec.qi_num:
            lo, hi = release.ec_num_bounds[r][col]
            rng = max(release.num_global_ranges[col], 1e-12)
            loss += (hi - lo) / rng
        for col in spec.qi_cat:
            gv = release.ec_cat_vals[r][col]
            tot = max(release.dgh_node_leaf_counts[col]["*"], 1)
            leaves = release.dgh_node_leaf_counts[col].get(gv, 1)
            loss += (leaves - 1) / max(tot - 1, 1) if tot > 1 else 0.0
        ec_ncp[r] = loss / n_qi

    ec_sizes = np.asarray(release.ec_sizes, dtype=np.float64)
    ec_pred_sa = release.ec_sa_probs.argmax(axis=1)
    sa_arr = train_df[spec.sa_col].astype(str).map(release.sa_to_idx).to_numpy(dtype=int)

    group_rows: List[Dict[str, Any]] = []
    disparities: Dict[str, Dict[str, float]] = {}
    for col in spec.group_cols:
        ncps, supps, links = [], [], []
        for label, idx in train_df.groupby(col, sort=True).indices.items():
            rel = released_mask[idx]
            n_g = len(idx)
            n_rel = int(rel.sum())
            supp_rate = float(1.0 - n_rel / max(n_g, 1))
            if n_rel > 0:
                ecs = row_ec[idx[rel]]
                g_ncp = float(ec_ncp[ecs].mean())
                g_link_mean = float((1.0 / ec_sizes[ecs]).mean())
                g_link_max = float((1.0 / ec_sizes[ecs]).max())
                g_sa_inf = float((ec_pred_sa[ecs] == sa_arr[idx[rel]]).mean())
            else:
                g_ncp, g_link_mean, g_link_max, g_sa_inf = 1.0, 0.0, 0.0, 0.0
            group_rows.append({
                "group_by": col,
                "group": str(label),
                "train_rows": int(n_g),
                "train_released": int(n_rel),
                "suppression_rate": supp_rate,
                "ncp": g_ncp,
                "mean_linkage_risk": g_link_mean,
                "max_linkage_risk": g_link_max,
                "sa_inf_acc": g_sa_inf,
            })
            ncps.append(g_ncp)
            supps.append(supp_rate)
            links.append(g_link_mean)
        disparities[col] = {
            "ncp_gap": float(max(ncps) - min(ncps)) if len(ncps) >= 2 else 0.0,
            "suppression_gap": float(max(supps) - min(supps)) if len(supps) >= 2 else 0.0,
            "linkage_risk_gap": float(max(links) - min(links)) if len(links) >= 2 else 0.0,
        }
    return {"groups": group_rows, "disparities": disparities}


def _gap_from_counts(
    y: np.ndarray,
    hard: np.ndarray,
    group_codes: np.ndarray,
    n_groups: int,
    counts: np.ndarray,
) -> Tuple[float, float, float]:
    fprs, fnrs = [], []
    for g in range(n_groups):
        m = group_codes == g
        w = counts[m]
        if w.sum() == 0:
            continue
        yg = y[m]
        hg = hard[m]
        pos_w = w[yg == 1].sum()
        neg_w = w[yg == 0].sum()
        if pos_w > 0:
            fn_w = w[(yg == 1) & (hg == 0)].sum()
            fnrs.append(fn_w / pos_w)
        if neg_w > 0:
            fp_w = w[(yg == 0) & (hg == 1)].sum()
            fprs.append(fp_w / neg_w)
    fpr_gap = float(max(fprs) - min(fprs)) if len(fprs) >= 2 else 0.0
    fnr_gap = float(max(fnrs) - min(fnrs)) if len(fnrs) >= 2 else 0.0
    return fpr_gap, fnr_gap, max(fpr_gap, fnr_gap)


def paired_group_fairness_ci(
    y: np.ndarray,
    p_a: np.ndarray,
    p_b: np.ndarray,
    tau_a: float,
    tau_b: float,
    group_values: Sequence[Any],
    n_boot: int = 2000,
    seed: int = 42,
    clusters: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Paired bootstrap CI for (gap_a - gap_b) on FPR, FNR, and Equalized Odds gaps.

    Negative delta means method `a` has a smaller group disparity (fairer) than method `b`.
    """
    y = np.asarray(y, dtype=int)
    hard_a = (np.asarray(p_a, dtype=float) >= tau_a).astype(int)
    hard_b = (np.asarray(p_b, dtype=float) >= tau_b).astype(int)
    _, g_codes = np.unique(np.asarray(group_values).astype(str), return_inverse=True)
    n_groups = int(g_codes.max()) + 1 if len(g_codes) else 0
    if clusters is None:
        unit_idx = np.arange(len(y))
    else:
        _, unit_idx = np.unique(clusters, return_inverse=True)
    n_units = int(unit_idx.max()) + 1

    ones = np.ones(len(y), dtype=np.int64)
    obs_a = np.array(_gap_from_counts(y, hard_a, g_codes, n_groups, ones))
    obs_b = np.array(_gap_from_counts(y, hard_b, g_codes, n_groups, ones))
    obs_delta = obs_a - obs_b

    rng = np.random.default_rng(seed)
    deltas = np.empty((n_boot, 3), dtype=np.float64)
    for b in range(n_boot):
        u_counts = np.bincount(rng.integers(n_units, size=n_units), minlength=n_units)
        counts = u_counts[unit_idx]
        ga = np.array(_gap_from_counts(y, hard_a, g_codes, n_groups, counts))
        gb = np.array(_gap_from_counts(y, hard_b, g_codes, n_groups, counts))
        deltas[b] = ga - gb

    lo, hi = np.percentile(deltas, [2.5, 97.5], axis=0)
    lower_tail = (deltas <= 0.0).mean(axis=0)
    upper_tail = (deltas >= 0.0).mean(axis=0)
    pvals = np.clip(2.0 * np.minimum(lower_tail, upper_tail), 1.0 / (n_boot + 1), 1.0)
    out: Dict[str, float] = {}
    for i, name in enumerate(("fpr_gap", "fnr_gap", "eo_gap")):
        out[f"delta_{name}"] = float(obs_delta[i])
        out[f"{name}_ci95_lo"] = float(lo[i])
        out[f"{name}_ci95_hi"] = float(hi[i])
        out[f"p_boot_{name}"] = float(pvals[i])
    return out


def audit_split_balance(
    splits: Dict[str, pd.DataFrame],
    spec: DatasetSpec,
    entity_ids: Optional[Dict[str, Sequence[Any]]] = None,
) -> Dict[str, Any]:
    """Pre-training audit: deterministic leakage checks plus split balance effect sizes.

    Note: Chi-square / Fisher p-values flag detectable discrepancies only; a non-significant
    p-value does NOT prove distributional equivalence or absence of leakage.
    """
    split_names = tuple(splits.keys())
    leakage: Dict[str, Any] = {"entity_overlap": {}, "forbidden_in_features": []}

    features = set(spec.qi_cols + spec.non_qi_cols)
    forbidden = {c for c in (spec.subject_id_col, spec.sa_col, spec.target_col) if c}
    leakage["forbidden_in_features"] = sorted(features & forbidden)

    if entity_ids is not None:
        id_sets = {name: set(entity_ids[name]) for name in split_names}
        for i in range(len(split_names)):
            for j in range(i + 1, len(split_names)):
                a, b = split_names[i], split_names[j]
                leakage["entity_overlap"][f"{a}_{b}"] = int(len(id_sets[a] & id_sets[b]))

    # Target and categorical balance across splits
    cat_checks: Dict[str, Any] = {}
    cols_to_check = [spec.target_col, spec.sa_col, *spec.group_cols]
    seen_cols = []
    for c in cols_to_check:
        if c not in seen_cols:
            seen_cols.append(c)

    for col in seen_cols:
        categories = sorted(set().union(*(set(df[col].astype(str).unique()) for df in splits.values())))
        table = np.array([
            [int((splits[s][col].astype(str) == cat).sum()) for cat in categories]
            for s in split_names
        ], dtype=np.int64)
        props = {
            s: {cat: float(table[i, j] / max(table[i].sum(), 1)) for j, cat in enumerate(categories)}
            for i, s in enumerate(split_names)
        }
        max_prop_diff = 0.0
        for j in range(len(categories)):
            col_props = [table[i, j] / max(table[i].sum(), 1) for i in range(len(split_names))]
            max_prop_diff = max(max_prop_diff, max(col_props) - min(col_props))
        # Discrepancy flag test (Fisher for 2x2 with small expected count, else chi-square)
        test_name = "chi2"
        p_val = float("nan")
        cramers_v = float("nan")
        if table.shape[1] >= 2 and table.sum() > 0:
            chi2, p_chi2, _, expected = chi2_contingency(table)
            n_tot = float(table.sum())
            min_dim = min(table.shape[0] - 1, table.shape[1] - 1)
            cramers_v = float(np.sqrt(chi2 / max(n_tot * max(min_dim, 1), 1.0)))
            if table.shape == (2, 2) and (expected < 5).any():
                test_name = "fisher_exact"
                _, p_val = fisher_exact(table)
            else:
                p_val = float(p_chi2)
        cat_checks[col] = {
            "counts": {s: {cat: int(table[i, j]) for j, cat in enumerate(categories)} for i, s in enumerate(split_names)},
            "proportions": props,
            "max_prop_diff": float(max_prop_diff),
            "cramers_v": cramers_v,
            "discrepancy_test": test_name,
            "discrepancy_p_value": float(p_val),
        }

    # Numeric QI Standardized Mean Difference (SMD) vs Train
    num_checks: Dict[str, Any] = {}
    if "train" in splits:
        tr = splits["train"]
        for col in spec.qi_num:
            tr_vals = tr[col].to_numpy(dtype=np.float64)
            tr_mean, tr_std = float(tr_vals.mean()), float(tr_vals.std(ddof=1))
            smds = {}
            for name, df in splits.items():
                if name == "train":
                    continue
                vals = df[col].to_numpy(dtype=np.float64)
                pooled = float(np.sqrt(0.5 * (tr_std ** 2 + float(vals.std(ddof=1)) ** 2)))
                smds[f"train_vs_{name}_smd"] = float((float(vals.mean()) - tr_mean) / pooled) if pooled > 1e-12 else 0.0
            num_checks[col] = {
                "train_mean": tr_mean,
                "train_std": tr_std,
                **smds,
            }

    return {
        "leakage": leakage,
        "categorical_balance": cat_checks,
        "numeric_smd": num_checks,
        "split_rows": {s: int(len(df)) for s, df in splits.items()},
    }
