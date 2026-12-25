"""Equivalence-class privacy risk, de dicto l/t checks, information loss, and simulated attack evaluators."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Sequence

import numpy as np
import pandas as pd

from src.config import DatasetSpec


def emd_equal(p: np.ndarray, q: np.ndarray) -> float:
    """Equal-distance categorical Earth Mover's Distance (Li et al., 2007): 0.5 * L1."""
    return float(0.5 * np.abs(p - q).sum())


def emd_ordered(p: np.ndarray, q: np.ndarray) -> float:
    """Ordered numerical/ordinal Earth Mover's Distance (Li et al., 2007)."""
    m = len(p)
    if m <= 1:
        return 0.0
    prefix_diff = np.cumsum(p[:-1] - q[:-1])
    return float(np.abs(prefix_diff).sum() / (m - 1))


def compute_sa_metrics(sa_counts: np.ndarray, global_dist: np.ndarray) -> Dict[str, float]:
    """Compute distinct-l, effective entropy-l, ordered & equal-distance EMD for a single EC."""
    n = int(sa_counts.sum())
    if n == 0:
        return {
            "n": 0,
            "distinct_l": 0,
            "entropy_l": 0.0,
            "emd_eq": 1.0,
            "emd_ord": 1.0,
            "max_sa_posterior": 1.0,
            "max_sa_lift": 1.0,
        }
    p = sa_counts.astype(np.float64) / n
    nz = p[p > 0.0]
    distinct_l = int(len(nz))
    entropy = float(-(nz * np.log(nz)).sum())
    entropy_l = float(math.exp(entropy))
    return {
        "n": n,
        "distinct_l": distinct_l,
        "entropy_l": entropy_l,
        "emd_eq": emd_equal(p, global_dist),
        "emd_ord": emd_ordered(p, global_dist),
        "max_sa_posterior": float(p.max()),
        "max_sa_lift": float((p - global_dist).max()),
    }


def evaluate_ec_privacy_and_loss(
    ec_records_idx: List[np.ndarray],
    ec_num_bounds: List[Dict[str, tuple]],
    ec_cat_vals: List[Dict[str, str]],
    train_df: pd.DataFrame,
    spec: DatasetSpec,
    n_train_total: int,
    k_target: int,
    num_global_ranges: Dict[str, float],
    sa_to_idx: Dict[str, int],
    global_sa_dist: np.ndarray,
    dgh_depths: Dict[str, int],
    dgh_node_leaf_counts: Dict[str, Dict[str, int]],
) -> Dict[str, Any]:
    """Evaluate Identity (k), Diversity (l), Closeness (t), Info Loss (NCP, DM, C_AVG), and Attack Risk."""
    sa_vals = train_df[spec.sa_col].map(sa_to_idx).values
    n_sa = len(sa_to_idx)
    n_ecs = len(ec_records_idx)
    n_released = sum(len(idx) for idx in ec_records_idx)
    supp_rate = float(1.0 - n_released / max(n_train_total, 1))

    if n_ecs == 0 or n_released == 0:
        return {
            "n_ecs": 0,
            "n_released": 0,
            "train_suppression_rate": 1.0,
            "test_suppression_rate": 0.0,
            "min_k": 0,
            "mean_k": 0.0,
            "median_k": 0.0,
            "min_distinct_l": 0,
            "mean_distinct_l": 0.0,
            "min_entropy_l": 0.0,
            "max_emd_eq": 1.0,
            "mean_emd_eq": 1.0,
            "max_emd_ord": 1.0,
            "mean_emd_ord": 1.0,
            "prosecutor_max_risk": 1.0,
            "marketer_risk": 1.0,
            "ncp": 1.0,
            "c_avg": float("inf"),
            "dm_norm": 1.0,
            "max_sa_posterior": 1.0,
            "mean_max_sa_lift": 1.0,
        }

    ec_sizes = np.array([len(idx) for idx in ec_records_idx], dtype=np.int64)
    min_k = int(ec_sizes.min())
    distinct_ls, entropy_ls, emd_eqs, emd_ords, max_posts, max_lifts = [], [], [], [], [], []
    ncp_sum = 0.0
    n_qi_total = len(spec.qi_cols)

    for r, idx in enumerate(ec_records_idx):
        counts = np.bincount(sa_vals[idx], minlength=n_sa)
        sm = compute_sa_metrics(counts, global_sa_dist)
        distinct_ls.append(sm["distinct_l"])
        entropy_ls.append(sm["entropy_l"])
        emd_eqs.append(sm["emd_eq"])
        emd_ords.append(sm["emd_ord"])
        max_posts.append(sm["max_sa_posterior"])
        max_lifts.append(sm["max_sa_lift"])

        ec_ncp = 0.0
        for col in spec.qi_num:
            lo, hi = ec_num_bounds[r][col]
            rng = max(num_global_ranges[col], 1e-12)
            ec_ncp += (hi - lo) / rng
        for col in spec.qi_cat:
            gen_v = ec_cat_vals[r][col]
            total_leaves = max(dgh_node_leaf_counts[col]["*"], 1)
            leaves = dgh_node_leaf_counts[col].get(gen_v, 1)
            ec_ncp += (leaves - 1) / max(total_leaves - 1, 1) if total_leaves > 1 else 0.0
        ncp_sum += (len(idx) / n_released) * (ec_ncp / max(n_qi_total, 1))

    n_supp = n_train_total - n_released
    dm_val = float((np.square(ec_sizes).sum() + n_supp * n_train_total) / (n_train_total ** 2))
    c_avg = float(n_released / max(n_ecs * max(k_target, 1), 1))

    return {
        "n_ecs": int(n_ecs),
        "n_released": int(n_released),
        "train_suppression_rate": supp_rate,
        "test_suppression_rate": 0.0,
        "min_k": min_k,
        "mean_k": float(ec_sizes.mean()),
        "median_k": float(np.median(ec_sizes)),
        "min_distinct_l": int(min(distinct_ls)),
        "mean_distinct_l": float(np.mean(distinct_ls)),
        "min_entropy_l": float(min(entropy_ls)),
        "max_emd_eq": float(max(emd_eqs)),
        "mean_emd_eq": float(np.mean(emd_eqs)),
        "max_emd_ord": float(max(emd_ords)),
        "mean_emd_ord": float(np.mean(emd_ords)),
        "prosecutor_max_risk": float(1.0 / min_k),
        "marketer_risk": float(n_ecs / n_released),
        "ncp": float(ncp_sum),
        "c_avg": c_avg,
        "dm_norm": dm_val,
        "max_sa_posterior": float(max(max_posts)),
        "mean_max_sa_lift": float(np.average(max_lifts, weights=ec_sizes)),
    }


def evaluate_raw_uniqueness_and_attacks(
    df: pd.DataFrame,
    spec: DatasetSpec,
    sa_to_idx: Dict[str, int],
    global_sa_dist: np.ndarray,
    released_ec_map: np.ndarray | None = None,
    released_df: pd.DataFrame | None = None,
    ec_sizes_list: Sequence[int] | None = None,
    ec_sa_probs: np.ndarray | None = None,
) -> Dict[str, float]:
    """Flow A simulated re-identification (de re) and attribute inference (de dicto) attacks."""
    if released_ec_map is None or released_df is None or ec_sizes_list is None or ec_sa_probs is None:
        grp = df.groupby(spec.qi_cols, sort=False)
        sizes = grp.size()
        rec_sizes = df.set_index(spec.qi_cols).index.map(sizes).to_numpy(dtype=np.float64)
        frac_unique = float((rec_sizes == 1).mean())
        expected_reid_acc = float((1.0 / rec_sizes).mean())
        prosecutor_worst = float((1.0 / rec_sizes).max())

        sa_arr = df[spec.sa_col].map(sa_to_idx).values
        tmp = pd.DataFrame({"sa": sa_arr})
        for c in spec.qi_cols:
            tmp[c] = df[c].values
        vc = tmp.groupby(spec.qi_cols)["sa"].value_counts().unstack(fill_value=0)
        attr_inf_acc = float(vc.max(axis=1).sum() / len(df))
        prior_acc = float(global_sa_dist.max())
        return {
            "frac_k1_unique": frac_unique,
            "expected_linkage_acc": expected_reid_acc,
            "prosecutor_worst_risk": prosecutor_worst,
            "attr_inf_acc": attr_inf_acc,
            "attr_inf_gain_over_prior": float(attr_inf_acc - prior_acc),
        }

    sizes_arr = np.asarray(ec_sizes_list, dtype=np.float64)
    assigned_sizes = sizes_arr[released_ec_map]
    frac_unique = float((assigned_sizes == 1).mean())
    expected_reid_acc = float((1.0 / assigned_sizes).mean())
    prosecutor_worst = float((1.0 / assigned_sizes).max())

    sa_arr = released_df[spec.sa_col].map(sa_to_idx).values
    ec_pred_sa = ec_sa_probs.argmax(axis=1)[released_ec_map]
    attr_inf_acc = float((ec_pred_sa == sa_arr).mean())
    prior_acc = float(global_sa_dist.max())
    return {
        "frac_k1_unique": frac_unique,
        "expected_linkage_acc": expected_reid_acc,
        "prosecutor_worst_risk": prosecutor_worst,
        "attr_inf_acc": attr_inf_acc,
        "attr_inf_gain_over_prior": float(attr_inf_acc - prior_acc),
    }
