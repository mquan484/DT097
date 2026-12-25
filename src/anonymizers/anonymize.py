"""Train-side anonymizers and the shared released-equivalence-class encoder.

Published baseline implementations use separate identifiers from SafeAnonymity.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from src.anonymizers.baselines import (
    AUTHOR_METHODS,
    PUBLISHED_METHODS,
    ReleaseGroup,
    author_release,
    group_release,
    infogain_partitions,
    mdav_partitions,
    tds_release,
)
from src.anonymizers.safe_anonymity import (
    SafeAnonymityPolicy,
    safe_anonymity_partitions,
)
from src.config import DatasetSpec
from src.evaluation.privacy import (
    emd_equal,
    emd_ordered,
    evaluate_ec_privacy_and_loss,
    evaluate_raw_uniqueness_and_attacks,
)


def _lca_of_set(values: Sequence[str], col_dgh: Dict[str, List[str]]) -> str:
    """Return Lowest Common Ancestor label across categorical QI values given DGH."""
    unique_vals = set(str(v) for v in values)
    if len(unique_vals) == 1:
        v = next(iter(unique_vals))
        return col_dgh[v][0] if v in col_dgh else v
    paths = [col_dgh[v] if v in col_dgh else [v, "*"] for v in unique_vals]
    common = set(paths[0])
    for p in paths[1:]:
        common &= set(p)
    if not common:
        return "*"
    for node in paths[0]:
        if node in common:
            return node
    return "*"


def build_dgh_metadata(spec: DatasetSpec) -> Tuple[Dict[str, Dict[str, int]], Dict[str, int], Dict[str, List[str]]]:
    """Compute leaf counts per DGH node, max depth, and fixed sorted vocabulary per categorical QI."""
    node_leaf_counts: Dict[str, Dict[str, int]] = {}
    max_depths: Dict[str, int] = {}
    vocab_per_col: Dict[str, List[str]] = {}

    for col in spec.qi_cat:
        dgh = spec.dgh[col]
        counts: Dict[str, int] = {}
        nodes_ordered: List[str] = []
        seen = set()
        depth_max = 1
        for _, path in dgh.items():
            depth_max = max(depth_max, len(path))
            for anc in path:
                counts[anc] = counts.get(anc, 0) + 1
                if anc not in seen:
                    seen.add(anc)
                    nodes_ordered.append(anc)
        if "*" not in seen:
            nodes_ordered.append("*")
            counts["*"] = len(dgh)
        node_leaf_counts[col] = counts
        max_depths[col] = depth_max
        vocab_per_col[col] = sorted(nodes_ordered)
    return node_leaf_counts, max_depths, vocab_per_col


def _sa_satisfies_constraints(
    sa_counts: np.ndarray,
    n: int,
    k: int,
    l: int,
    t: float,
    l_mode: str,
    emd_mode: str,
    global_dist: np.ndarray,
) -> bool:
    if n < k:
        return False
    p = sa_counts.astype(np.float64) / n
    nz = p[p > 0.0]
    if l_mode == "distinct":
        if len(nz) < l:
            return False
    else:
        ent = float(-(nz * np.log(nz)).sum())
        if float(np.exp(ent)) + 1e-12 < l:
            return False
    emd_val = emd_equal(p, global_dist) if emd_mode == "equal" else emd_ordered(p, global_dist)
    return emd_val <= t + 1e-12


def _binary_info_gain(y_left: np.ndarray, y_right: np.ndarray) -> float:
    n_l, n_r = len(y_left), len(y_right)
    n = n_l + n_r
    if n_l == 0 or n_r == 0:
        return 0.0

    def _ent(arr: np.ndarray) -> float:
        p = float(arr.mean())
        if p <= 1e-12 or p >= 1.0 - 1e-12:
            return 0.0
        return float(-p * np.log2(p) - (1.0 - p) * np.log2(1.0 - p))

    y_all = np.concatenate([y_left, y_right])
    return float(_ent(y_all) - (n_l / n) * _ent(y_left) - (n_r / n) * _ent(y_right))


@dataclass
class ReleasedEquivalenceModel:
    """Released equivalence classes, row assignment, and feature encoding."""

    spec: DatasetSpec
    k_target: int
    l_target: int
    t_target: float
    method_name: str
    l_mode: str
    emd_mode: str
    is_feasible: bool
    ec_num_bounds: List[Dict[str, Tuple[float, float]]]
    ec_cat_vals: List[Dict[str, str]]
    ec_sizes: List[int]
    ec_sa_probs: np.ndarray
    num_global_mins: Dict[str, float]
    num_global_ranges: Dict[str, float]
    dgh_node_leaf_counts: Dict[str, Dict[str, int]]
    dgh_max_depths: Dict[str, int]
    cat_vocab: Dict[str, List[str]]
    sa_to_idx: Dict[str, int]
    global_sa_dist: np.ndarray
    privacy_summary: Dict[str, Any]
    attack_summary: Dict[str, float]
    mid_means: Optional[np.ndarray] = None
    mid_stds: Optional[np.ndarray] = None
    nonqi_scaler: Optional[StandardScaler] = None
    nonqi_cat_maps: Optional[Dict[str, Dict[str, int]]] = None
    runtime_sec: float = 0.0

    def assign_df_to_ecs(self, df: pd.DataFrame) -> np.ndarray:
        """Inductively map rows to closest covering released EC with 0% suppression."""
        if not self.ec_sizes:
            raise RuntimeError(f"Cannot assign rows using infeasible model '{self.method_name}'")
        n = len(df)
        if self.method_name == "raw":
            # Raw baseline has ungeneralized QI tuples; exact QI tuples get shared EC IDs in O(n)
            tmp = pd.DataFrame({c: df[c].astype(str) if c in self.spec.qi_cat else df[c].to_numpy(dtype=np.float64) for c in self.spec.qi_cols})
            return tmp.groupby(self.spec.qi_cols, sort=False).ngroup().to_numpy(dtype=np.int64)

        n_ecs = len(self.ec_sizes)
        n_num = len(self.spec.qi_num)
        lo_mat = np.empty((n_ecs, n_num), dtype=np.float64)
        hi_mat = np.empty((n_ecs, n_num), dtype=np.float64)
        rng_vec = np.empty(n_num, dtype=np.float64)
        for j, col in enumerate(self.spec.qi_num):
            rng_vec[j] = max(self.num_global_ranges[col], 1e-12)
            for r in range(n_ecs):
                lo_mat[r, j], hi_mat[r, j] = self.ec_num_bounds[r][col]

        cat_depth_penalty = {}
        ec_cat_val_masks: List[Tuple[str, Dict[str, np.ndarray]]] = []
        for col in self.spec.qi_cat:
            dgh = self.spec.dgh[col]
            rev: Dict[str, set] = {}
            for leaf, path in dgh.items():
                for anc in path:
                    rev.setdefault(anc, set()).add(leaf)
            ec_leaves = np.empty(n_ecs, dtype=object)
            anc_depth = np.empty(n_ecs, dtype=np.float64)
            tot_leaves = max(self.dgh_node_leaf_counts[col]["*"], 1)
            for r in range(n_ecs):
                gv = self.ec_cat_vals[r][col]
                ec_leaves[r] = rev.get(gv, set(dgh.keys()))
                anc_depth[r] = self.dgh_node_leaf_counts[col].get(gv, tot_leaves) / tot_leaves
            cat_depth_penalty[col] = anc_depth
            col_all_vals = df[col].astype(str).to_numpy()
            val_to_mask = {
                uv: np.array([uv not in ec_leaves[r] for r in range(n_ecs)], dtype=np.float64)
                for uv in np.unique(col_all_vals)
            }
            ec_cat_val_masks.append((col, val_to_mask))

        assigned = np.empty(n, dtype=np.int64)
        x_num = df[self.spec.qi_num].to_numpy(dtype=np.float64)
        col_str_arrays = {col: df[col].astype(str).to_numpy() for col in self.spec.qi_cat}
        width_tie = 0.001 * ((hi_mat - lo_mat) / rng_vec[None, :]).sum(axis=1)[None, :]
        depth_tie = np.zeros((1, n_ecs), dtype=np.float64)
        for col in self.spec.qi_cat:
            depth_tie += 0.01 * cat_depth_penalty[col][None, :]

        batch_sz = min(2048, max(128, 2_000_000 // max(n_ecs, 1)))
        for s in range(0, n, batch_sz):
            e = min(s + batch_sz, n)
            xb = x_num[s:e]
            d_lo = np.maximum(0.0, lo_mat[None, :, :] - xb[:, None, :])
            d_hi = np.maximum(0.0, xb[:, None, :] - hi_mat[None, :, :])
            num_pen = ((d_lo + d_hi) / rng_vec[None, None, :]).sum(axis=2)

            cat_pen = np.zeros_like(num_pen)
            for col, val_to_mask in ec_cat_val_masks:
                col_vals = col_str_arrays[col][s:e]
                for b_i, uv in enumerate(col_vals):
                    cat_pen[b_i] += val_to_mask[uv]

            total_pen = num_pen * 10.0 + cat_pen * 100.0 + depth_tie + width_tie
            assigned[s:e] = total_pen.argmin(axis=1)
        return assigned

    def fit_feature_encoder(self, train_released_df: pd.DataFrame, train_ec_ids: np.ndarray) -> None:
        n_num = len(self.spec.qi_num)
        mids = np.empty((len(train_released_df), n_num), dtype=np.float64)
        for j, col in enumerate(self.spec.qi_num):
            lo_arr = np.array([self.ec_num_bounds[r][col][0] for r in train_ec_ids], dtype=np.float64)
            hi_arr = np.array([self.ec_num_bounds[r][col][1] for r in train_ec_ids], dtype=np.float64)
            mids[:, j] = 0.5 * (lo_arr + hi_arr)
        self.mid_means = mids.mean(axis=0)
        self.mid_stds = np.where(mids.std(axis=0) > 1e-6, mids.std(axis=0), 1.0)

        if self.spec.non_qi_num:
            self.nonqi_scaler = StandardScaler()
            self.nonqi_scaler.fit(train_released_df[self.spec.non_qi_num].to_numpy(dtype=np.float64))

        self.nonqi_cat_maps = {}
        for col in self.spec.non_qi_cat:
            cats = sorted(train_released_df[col].astype(str).unique().tolist())
            self.nonqi_cat_maps[col] = {v: idx for idx, v in enumerate(cats)}

    def encode_features(self, df: pd.DataFrame, ec_ids: np.ndarray) -> Dict[str, Any]:
        """Encode assigned QI intervals, taxonomy nodes, and non-QI features."""
        n = len(df)
        n_qi_num = len(self.spec.qi_num)
        mids = np.empty((n, n_qi_num), dtype=np.float32)
        widths = np.empty((n, n_qi_num), dtype=np.float32)

        for j, col in enumerate(self.spec.qi_num):
            if self.method_name == "raw":
                raw_v = df[col].to_numpy(dtype=np.float64)
                lo_arr, hi_arr = raw_v, raw_v
            else:
                lo_arr = np.array([self.ec_num_bounds[r][col][0] for r in ec_ids], dtype=np.float64)
                hi_arr = np.array([self.ec_num_bounds[r][col][1] for r in ec_ids], dtype=np.float64)
            mids[:, j] = ((0.5 * (lo_arr + hi_arr) - self.mid_means[j]) / self.mid_stds[j]).astype(np.float32)
            if self.method_name == "raw":
                widths[:, j] = 0.0
            else:
                norm_w = (hi_arr - lo_arr) / max(self.num_global_ranges[col], 1e-12)
                widths[:, j] = np.log1p(10.0 * norm_w).astype(np.float32)

        qi_cat_oh_list = []
        cat_depths_list = []
        for col in self.spec.qi_cat:
            vocab = self.cat_vocab[col]
            v_to_idx = {v: idx for idx, v in enumerate(vocab)}
            vsz = len(vocab)
            if self.method_name == "raw":
                ec_strs = df[col].astype(str).tolist()
            else:
                ec_strs = [self.ec_cat_vals[r][col] for r in ec_ids]
            idx_arr = np.array([v_to_idx.get(v, v_to_idx["*"]) for v in ec_strs], dtype=np.int64)
            oh = np.zeros((n, vsz), dtype=np.float32)
            oh[np.arange(n), idx_arr] = 1.0
            qi_cat_oh_list.append(oh)

            tot = max(self.dgh_node_leaf_counts[col]["*"], 1)
            leaves_arr = np.array([self.dgh_node_leaf_counts[col].get(v, tot) for v in ec_strs], dtype=np.float32)
            if self.method_name == "raw" or tot <= 1:
                d_ratio = np.zeros(n, dtype=np.float32)
            else:
                d_ratio = (leaves_arr - 1.0) / (tot - 1)
            cat_depths_list.append(d_ratio[:, None])

        if qi_cat_oh_list:
            qi_cat_oh = np.hstack(qi_cat_oh_list)
            cat_depths = np.hstack(cat_depths_list)
        else:
            qi_cat_oh = np.zeros((n, 0), dtype=np.float32)
            cat_depths = np.zeros((n, 0), dtype=np.float32)

        uncert_vec = np.hstack([widths, cat_depths]).astype(np.float32)

        nonqi_parts = []
        if self.spec.non_qi_num and self.nonqi_scaler is not None:
            nonqi_parts.append(self.nonqi_scaler.transform(df[self.spec.non_qi_num].to_numpy(dtype=np.float64)).astype(np.float32))
        if self.spec.non_qi_cat and self.nonqi_cat_maps is not None:
            for col in self.spec.non_qi_cat:
                cmap = self.nonqi_cat_maps[col]
                vsz = len(cmap) + 1
                oh = np.zeros((n, vsz), dtype=np.float32)
                idx_arr = np.array([cmap.get(str(v), vsz - 1) for v in df[col].astype(str).values], dtype=np.int64)
                oh[np.arange(n), idx_arr] = 1.0
                nonqi_parts.append(oh)
        nonqi_vec = np.hstack(nonqi_parts).astype(np.float32) if nonqi_parts else np.zeros((n, 0), dtype=np.float32)

        x_flat = np.hstack([mids, uncert_vec, qi_cat_oh, nonqi_vec]).astype(np.float32)

        y = df[self.spec.target_col].to_numpy(dtype=np.float32)

        feature_names: List[str] = []
        feature_names.extend([f"mid_{c}" for c in self.spec.qi_num])
        feature_names.extend([f"w_{c}" for c in self.spec.qi_num])
        feature_names.extend([f"d_{c}" for c in self.spec.qi_cat])
        for c in self.spec.qi_cat:
            feature_names.extend([f"cat_{c}_{v}" for v in self.cat_vocab[c]])
        feature_names.extend([f"nq_{c}" for c in self.spec.non_qi_num])
        for c in self.spec.non_qi_cat:
            cmap = self.nonqi_cat_maps[c]
            v_names = sorted(cmap, key=lambda x: cmap[x]) + ["UNK"]
            feature_names.extend([f"nq_{c}_{vn}" for vn in v_names])

        qi_feature_indices = {
            c: [j, n_qi_num + j] for j, c in enumerate(self.spec.qi_num)
        }
        offset = 2 * n_qi_num + len(self.spec.qi_cat)
        for j, c in enumerate(self.spec.qi_cat):
            width = len(self.cat_vocab[c])
            qi_feature_indices[c] = [2 * n_qi_num + j, *range(offset, offset + width)]
            offset += width

        return {
            "x_flat": x_flat,
            "y": y,
            "feature_names": feature_names,
            "qi_feature_indices": qi_feature_indices,
        }


def _mondrian_partition(
    spec: DatasetSpec, sa_arr: np.ndarray, n_sa: int,
    k: int, l: int, t: float, l_mode: str, emd_mode: str, global_sa_dist: np.ndarray,
    num_arrays: Dict[str, np.ndarray], cat_arrays: Dict[str, np.ndarray],
    num_global_ranges: Dict[str, float],
) -> List[np.ndarray]:
    """Local multidimensional Mondrian partition obeying (k, l, t)."""
    n_train = len(sa_arr)
    results: List[np.ndarray] = []

    def _score_and_split_axis(idx: np.ndarray) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        if len(idx) < 2 * k:
            return None
        dims: List[Tuple[float, str, str]] = []
        for col in spec.qi_num:
            vals = num_arrays[col][idx]
            lo, hi = float(vals.min()), float(vals.max())
            if hi <= lo:
                continue
            span = (hi - lo) / max(num_global_ranges[col], 1e-12)
            dims.append((span, "num", col))

        for col in spec.qi_cat:
            vals = cat_arrays[col][idx]
            u_vals = np.unique(vals)
            if len(u_vals) <= 1:
                continue
            span = len(u_vals) / max(len(spec.dgh[col]), 1)
            dims.append((span, "cat", col))

        if not dims:
            return None
        dims.sort(key=lambda x: x[0], reverse=True)

        for _, kind, col in dims:
            if kind == "num":
                vals = num_arrays[col][idx]
                cut = float(np.quantile(vals, 0.50))
                m_l = vals <= cut
                if m_l.sum() < k or (~m_l).sum() < k:
                    order = np.argsort(vals, kind="mergesort")
                    half = int(np.clip(round(0.50 * len(idx)), k, len(idx) - k))
                    l_idx, r_idx = idx[order[:half]], idx[order[half:]]
                else:
                    l_idx, r_idx = idx[m_l], idx[~m_l]
                sa_l = np.bincount(sa_arr[l_idx], minlength=n_sa)
                sa_r = np.bincount(sa_arr[r_idx], minlength=n_sa)
                if _sa_satisfies_constraints(sa_l, len(l_idx), k, l, t, l_mode, emd_mode, global_sa_dist) and _sa_satisfies_constraints(
                    sa_r, len(r_idx), k, l, t, l_mode, emd_mode, global_sa_dist
                ):
                    return l_idx, r_idx
            else:
                vals = cat_arrays[col][idx]
                dgh = spec.dgh[col]
                # Try a balanced split over the immediate taxonomy children.
                lca_label = _lca_of_set(vals, dgh)
                # Partition by highest non-LCA ancestor (taxonomy specialization)
                child_groups: Dict[str, List[int]] = {}
                for pos_i, v_str in enumerate(vals):
                    path = dgh.get(str(v_str), [str(v_str), "*"])
                    if lca_label in path:
                        lca_pos = path.index(lca_label)
                        key = path[max(0, lca_pos - 1)]
                    else:
                        key = str(v_str)
                    child_groups.setdefault(key, []).append(pos_i)

                ordered_groups = sorted(child_groups.values(), key=len, reverse=True)
                l_pos, r_pos = [], []
                n_l, n_r = 0, 0
                for g_pos in ordered_groups:
                    if n_l <= n_r:
                        l_pos.extend(g_pos)
                        n_l += len(g_pos)
                    else:
                        r_pos.extend(g_pos)
                        n_r += len(g_pos)
                if n_l >= k and n_r >= k:
                    l_idx = idx[np.asarray(l_pos, dtype=np.int64)]
                    r_idx = idx[np.asarray(r_pos, dtype=np.int64)]
                    sa_l = np.bincount(sa_arr[l_idx], minlength=n_sa)
                    sa_r = np.bincount(sa_arr[r_idx], minlength=n_sa)
                    if _sa_satisfies_constraints(sa_l, len(l_idx), k, l, t, l_mode, emd_mode, global_sa_dist) and _sa_satisfies_constraints(
                        sa_r, len(r_idx), k, l, t, l_mode, emd_mode, global_sa_dist
                    ):
                        return l_idx, r_idx
        return None

    stack: List[np.ndarray] = [np.arange(n_train, dtype=np.int64)]
    while stack:
        cur = stack.pop()
        sp = _score_and_split_axis(cur)
        if sp is None:
            results.append(cur)
        else:
            stack.append(sp[1])
            stack.append(sp[0])
    return results


def _repair_clusters_to_klt(
    raw_clusters: List[np.ndarray],
    sa_arr: np.ndarray,
    n_sa: int,
    k: int,
    l: int,
    t: float,
    l_mode: str,
    emd_mode: str,
    global_sa_dist: np.ndarray,
) -> List[np.ndarray]:
    """Deterministically merge any cluster violating (k, l, t) with neighbors until all ECs comply."""
    clusters = [c for c in raw_clusters if len(c) > 0]
    if not clusters:
        return []
    # Greedily coalesce invalid clusters with adjacent clusters until every partition satisfies (k, l, t)
    valid: List[np.ndarray] = []
    pending: Optional[np.ndarray] = None
    for c in clusters:
        cur = c if pending is None else np.concatenate([pending, c])
        cnt = np.bincount(sa_arr[cur], minlength=n_sa)
        if _sa_satisfies_constraints(cnt, len(cur), k, l, t, l_mode, emd_mode, global_sa_dist):
            valid.append(cur)
            pending = None
        else:
            pending = cur
    if pending is not None:
        if not valid:
            return [pending]
        # Attach leftover into last valid EC; if combined fails (l, t), merge valid ECs backward
        valid[-1] = np.concatenate([valid[-1], pending])
        while len(valid) > 1:
            cnt = np.bincount(sa_arr[valid[-1]], minlength=n_sa)
            if _sa_satisfies_constraints(cnt, len(valid[-1]), k, l, t, l_mode, emd_mode, global_sa_dist):
                break
            tail = valid.pop()
            valid[-1] = np.concatenate([valid[-1], tail])
    return valid


def _merged_release_groups(groups, repaired, spec, n_train):
    """Generalize already-published ranges and taxonomy nodes when merging classes."""
    source_group = np.full(n_train, -1, dtype=int)
    for position, group in enumerate(groups):
        source_group[group.indices] = position
    equivalent_hierarchies = {
        col: {node: path[index:] for path in spec.dgh[col].values() for index, node in enumerate(path)}
        for col in spec.qi_cat
    }
    result = []
    for indices in repaired:
        parts = [groups[i] for i in np.unique(source_group[indices])]
        result.append(ReleaseGroup(
            indices,
            {c: (min(g.numerical[c][0] for g in parts), max(g.numerical[c][1] for g in parts))
             for c in spec.qi_num},
            {c: _lca_of_set([g.categorical[c] for g in parts], equivalent_hierarchies[c])
             for c in spec.qi_cat},
        ))
    return result


def fit_anonymizer(
    train_df: pd.DataFrame,
    spec: DatasetSpec,
    method: str,
    k: int,
    l: int = 1,
    t: float = 1.0,
    l_mode: str = "distinct",
    emd_mode: Optional[str] = None,
    qi_weights: Optional[Dict[str, float]] = None,
    seed: int = 42,
    utility_policy: Optional[SafeAnonymityPolicy] = None,
    audit_published_qi: bool = False,
    native_cache: Optional[dict] = None,
) -> Tuple[ReleasedEquivalenceModel, np.ndarray, np.ndarray]:
    """Fit a (k, l, t) anonymizer strictly on Train split and return released EC schema."""
    t0 = time.perf_counter()
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    if l < 1 or l > len(spec.sa_order):
        raise ValueError(f"l={l} invalid for |SA|={len(spec.sa_order)}")
    if t <= 0.0 or t > 1.0:
        raise ValueError(f"t must lie in (0, 1], got {t}")
    if l_mode not in ("distinct", "entropy"):
        raise ValueError(f"Unsupported l_mode={l_mode}")
    published_method = method.removesuffix("_klt")
    local_methods = ("raw", "mondrian", "safe_anonymity")
    if method not in local_methods and published_method not in PUBLISHED_METHODS:
        raise ValueError(f"Unknown anonymizer method '{method}'")
    if method == "safe_anonymity":
        if not isinstance(utility_policy, SafeAnonymityPolicy):
            raise ValueError("safe_anonymity requires a SafeAnonymityPolicy.")
    elif utility_policy is not None:
        raise ValueError("SafeAnonymityPolicy is only supported by safe_anonymity.")

    req_cols = spec.qi_cols + spec.non_qi_cols + [spec.sa_col, spec.target_col]
    if train_df[req_cols].isna().any().any():
        raise ValueError("Input train_df contains NaN values in required columns.")

    emd_kind = emd_mode or spec.emd_mode
    n_train = len(train_df)
    if n_train == 0:
        raise ValueError("Input train_df is empty.")
    sa_to_idx = {v: idx for idx, v in enumerate(spec.sa_order)}
    n_sa = len(spec.sa_order)
    mapped_sa = train_df[spec.sa_col].astype(str).map(sa_to_idx)
    if mapped_sa.isna().any():
        raise ValueError(f"Unmapped SA category encountered in {spec.sa_col}")
    sa_arr = mapped_sa.to_numpy(dtype=np.int64)
    global_sa_counts = np.bincount(sa_arr, minlength=n_sa)
    global_sa_dist = global_sa_counts.astype(np.float64) / n_train
    y_arr = train_df[spec.target_col].to_numpy(dtype=np.int64)

    node_leaf_counts, max_depths, cat_vocab = build_dgh_metadata(spec)
    num_arrays = {col: train_df[col].to_numpy(dtype=np.float64) for col in spec.qi_num}
    cat_arrays = {col: train_df[col].astype(str).to_numpy() for col in spec.qi_cat}
    num_global_mins = {col: float(num_arrays[col].min()) for col in spec.qi_num}
    num_global_ranges = {col: max(float(num_arrays[col].max() - num_global_mins[col]), 1e-12) for col in spec.qi_num}

    # Check global root feasibility before splitting
    if method != "raw" and not _sa_satisfies_constraints(global_sa_counts, n_train, k, l, t, l_mode, emd_kind, global_sa_dist):
        priv_empty = evaluate_ec_privacy_and_loss(
            [], [], [], train_df, spec, n_train, k, num_global_ranges, sa_to_idx, global_sa_dist, max_depths, node_leaf_counts
        )
        model = ReleasedEquivalenceModel(
            spec=spec, k_target=k, l_target=l, t_target=t, method_name=method, l_mode=l_mode, emd_mode=emd_kind,
            is_feasible=False, ec_num_bounds=[], ec_cat_vals=[], ec_sizes=[], ec_sa_probs=np.zeros((0, n_sa)),
            num_global_mins=num_global_mins, num_global_ranges=num_global_ranges,
            dgh_node_leaf_counts=node_leaf_counts, dgh_max_depths=max_depths, cat_vocab=cat_vocab,
            sa_to_idx=sa_to_idx, global_sa_dist=global_sa_dist, privacy_summary=priv_empty,
            attack_summary={"frac_k1_unique": 1.0, "expected_linkage_acc": 1.0, "prosecutor_worst_risk": 1.0, "attr_inf_acc": 1.0, "attr_inf_gain_over_prior": 1.0},
            runtime_sec=float(time.perf_counter() - t0),
        )
        return model, np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)

    published_groups = None
    uniform_qis = set()
    native_reused_seconds = 0.0
    if published_method in PUBLISHED_METHODS:
        if method == published_method and (l != 1 or t != 1):
            raise ValueError("Use the _klt method ID for an l/t adaptation.")
        cache_key = (id(train_df), spec.dataset_id, published_method, k, seed)
        uses_cache = native_cache is not None
        native_start = time.perf_counter()
        saved = native_cache.get(cache_key) if uses_cache else None
        ec_records_idx = None
        if saved is not None:
            ec_records_idx, published_groups, native_reused_seconds = saved
        elif published_method == "paper_infogain":
            ec_records_idx = infogain_partitions(spec, num_arrays, cat_arrays, y_arr, k)
        elif published_method == "paper_mdav":
            ec_records_idx = mdav_partitions(spec, num_arrays, cat_arrays, k)
        elif published_method == "paper_tds":
            published_groups = tds_release(spec, num_arrays, cat_arrays, y_arr, k)
        elif published_method in AUTHOR_METHODS:
            published_groups = author_release(published_method, spec, num_arrays, cat_arrays, k, seed)
        else:
            raise ValueError(f"Unsupported published method '{published_method}'")
        if uses_cache and saved is None:
            native_cache[cache_key] = (ec_records_idx, published_groups, time.perf_counter() - native_start)
        if published_groups is not None:
            ec_records_idx = [group.indices for group in published_groups]
        if method != published_method:
            invalid = [
                idx for idx in ec_records_idx
                if not _sa_satisfies_constraints(
                    np.bincount(sa_arr[idx], minlength=n_sa), len(idx), k, l, t, l_mode, emd_kind, global_sa_dist,
                )
            ]
            if invalid:
                ec_records_idx = _repair_clusters_to_klt(
                    ec_records_idx, sa_arr, n_sa, k, l, t, l_mode, emd_kind, global_sa_dist,
                )
                if published_groups is not None:
                    published_groups = _merged_release_groups(published_groups, ec_records_idx, spec, n_train)
    elif method == "raw":
        tmp_r = pd.DataFrame({c: train_df[c].values for c in spec.qi_cols})
        tmp_r["_row"] = np.arange(n_train, dtype=np.int64)
        ec_records_idx = [g["_row"].to_numpy(dtype=np.int64) for _, g in tmp_r.groupby(spec.qi_cols, sort=False)]
    elif method == "safe_anonymity":
        def feasible(counts, size):
            return _sa_satisfies_constraints(counts, size, k, l, t, l_mode, emd_kind, global_sa_dist)

        ec_records_idx, uniform_qis = safe_anonymity_partitions(
            sa_arr, y_arr, num_arrays, cat_arrays, num_global_ranges, spec.dgh, node_leaf_counts,
            k=k, sa_cardinality=n_sa, policy=utility_policy, feasible=feasible,
            ancestor=_lca_of_set, label_gain=_binary_info_gain,
            l=l, t=t, l_mode=l_mode, emd_mode=emd_kind, global_dist=global_sa_dist,
        )
    else:
        ec_records_idx = _mondrian_partition(
            spec, sa_arr, n_sa, k, l, t, l_mode, emd_kind, global_sa_dist,
            num_arrays, cat_arrays, num_global_ranges,
        )

    if published_groups is None:
        uniform_bounds = {c: (float(num_arrays[c].min()), float(num_arrays[c].max()))
                          for c in spec.qi_num if c in uniform_qis}
        published_groups = [
            ReleaseGroup(
                idx,
                {c: uniform_bounds[c] if c in uniform_bounds
                 else (float(num_arrays[c][idx].min()), float(num_arrays[c][idx].max())) for c in spec.qi_num},
                {c: "*" if c in uniform_qis else _lca_of_set(cat_arrays[c][idx], spec.dgh[c]) for c in spec.qi_cat},
            )
            for idx in ec_records_idx
        ]
    if audit_published_qi or published_method in PUBLISHED_METHODS or method == "safe_anonymity":
        published_groups = group_release(published_groups)
    if not published_groups:
        raise ValueError("The method produced no release under the specified constraints.")
    ec_records_idx = [group.indices for group in published_groups]

    # Extract the actual published QI tuples rather than recomputing source extrema.
    ec_num_bounds: List[Dict[str, Tuple[float, float]]] = []
    ec_cat_vals: List[Dict[str, str]] = []
    ec_sizes: List[int] = []
    n_ecs = len(ec_records_idx)
    ec_sa_probs = np.zeros((n_ecs, n_sa), dtype=np.float64)
    kept_idx_list: List[np.ndarray] = []
    kept_ec_id_list: List[np.ndarray] = []

    for r, group in enumerate(published_groups):
        idx = group.indices
        ec_num_bounds.append(group.numerical)
        ec_cat_vals.append(group.categorical)
        sz = len(idx)
        ec_sizes.append(sz)
        cnt = np.bincount(sa_arr[idx], minlength=n_sa).astype(np.float64)
        ec_sa_probs[r] = cnt / sz
        kept_idx_list.append(idx)
        kept_ec_id_list.append(np.full(sz, r, dtype=np.int64))

    kept_train_indices = np.concatenate(kept_idx_list)
    kept_train_ec_ids = np.concatenate(kept_ec_id_list)

    priv_summary = evaluate_ec_privacy_and_loss(
        ec_records_idx=ec_records_idx, ec_num_bounds=ec_num_bounds, ec_cat_vals=ec_cat_vals,
        train_df=train_df, spec=spec, n_train_total=n_train, k_target=k,
        num_global_ranges=num_global_ranges, sa_to_idx=sa_to_idx, global_sa_dist=global_sa_dist,
        dgh_depths=max_depths, dgh_node_leaf_counts=node_leaf_counts,
    )
    if native_reused_seconds:
        priv_summary["reused_native_seconds"] = native_reused_seconds
    released_df = train_df.iloc[kept_train_indices]
    attack_summary = evaluate_raw_uniqueness_and_attacks(
        df=train_df, spec=spec, sa_to_idx=sa_to_idx, global_sa_dist=global_sa_dist,
        released_ec_map=kept_train_ec_ids, released_df=released_df,
        ec_sizes_list=ec_sizes, ec_sa_probs=ec_sa_probs,
    )

    model = ReleasedEquivalenceModel(
        spec=spec, k_target=k, l_target=l, t_target=t, method_name=method, l_mode=l_mode, emd_mode=emd_kind,
        is_feasible=True, ec_num_bounds=ec_num_bounds, ec_cat_vals=ec_cat_vals, ec_sizes=ec_sizes,
        ec_sa_probs=ec_sa_probs, num_global_mins=num_global_mins, num_global_ranges=num_global_ranges,
        dgh_node_leaf_counts=node_leaf_counts, dgh_max_depths=max_depths, cat_vocab=cat_vocab,
        sa_to_idx=sa_to_idx, global_sa_dist=global_sa_dist, privacy_summary=priv_summary,
        attack_summary=attack_summary, runtime_sec=float(time.perf_counter() - t0),
    )
    model.fit_feature_encoder(released_df, kept_train_ec_ids)
    return model, kept_train_indices, kept_train_ec_ids
