"""SafeAnonymity partitioning with predictive utility weights and risk limits.

The direct strategy splits valid partitions; coalesce merges fine partitions
until the privacy constraints and release-wide risk limits are satisfied.
Both strategies estimate QI utility from the training set.
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass
from typing import Callable, Dict, List, Sequence, Set, Tuple

import numpy as np
from sklearn.model_selection import StratifiedKFold

from src.anonymizers.partition import categorical_masks
from src.evaluation.privacy import emd_equal, emd_ordered


@dataclass(frozen=True)
class SafeAnonymityPolicy:
    """Configuration for SafeAnonymity selected on the validation split."""

    linkage_limit: float
    inference_limit: float
    size_factor: float = 1.0
    target_weight: float = 1.0
    ncp_weight: float = 0.5
    risk_penalty: float = 4.0
    inference_factor: float = 1.0
    strategy: str = "direct"  # "direct" or "coalesce"
    weak_qi_fraction: float = 0.0
    use_qi_signal: bool = True
    max_cells: int = 96

    def __post_init__(self) -> None:
        if not (0.0 < self.linkage_limit <= 1.0 and 0.0 < self.inference_limit <= 1.0):
            raise ValueError("Risk limits must lie in (0, 1].")
        if not (0.0 < self.inference_factor <= 1.0):
            raise ValueError("inference_factor must lie in (0, 1].")
        if self.size_factor < 1.0:
            raise ValueError("size_factor must be >= 1.0.")
        if self.target_weight < 0.0 or self.ncp_weight < 0.0 or self.risk_penalty < 0.0:
            raise ValueError("Objective weights and risk_penalty must be nonnegative.")
        if not (0.0 <= self.weak_qi_fraction <= 1.0):
            raise ValueError("weak_qi_fraction must lie in [0, 1].")
        if self.strategy not in ("direct", "coalesce"):
            raise ValueError(f"Unknown strategy: {self.strategy!r}")
        if self.max_cells < 2:
            raise ValueError("max_cells must be >= 2.")


def workload_signal(values_by_column: Dict[str, np.ndarray], target: np.ndarray) -> Dict[str, float]:
    """Estimate each QI's out-of-fold log-loss improvement strictly on Train."""
    n_folds = min(3, int(np.bincount(target, minlength=2).min()))
    if n_folds < 2:
        return {name: 0.0 for name in values_by_column}
    folds = list(StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42).split(target, target))
    gains: Dict[str, float] = {}
    for name, values in values_by_column.items():
        arr = values
        if np.issubdtype(arr.dtype, np.number) and len(np.unique(arr)) > 16:
            cuts = np.unique(np.quantile(arr, np.arange(1, 16) / 16))
            arr = np.searchsorted(cuts, arr)
        _, bins = np.unique(arr, return_inverse=True)
        n_bins = int(bins.max()) + 1
        improvement = 0.0
        for train_i, valid_i in folds:
            fold_prior = (target[train_i].sum() + 0.5) / (len(train_i) + 1.0)
            total = np.bincount(bins[train_i], minlength=n_bins)
            positive = np.bincount(bins[train_i], weights=target[train_i], minlength=n_bins)
            rate = ((positive + 20.0 * fold_prior) / (total + 20.0))[bins[valid_i]]
            reference = np.where(target[valid_i], fold_prior, 1.0 - fold_prior)
            likelihood = np.where(target[valid_i], rate, 1.0 - rate)
            improvement += float(np.log(likelihood / reference).sum())
        gains[name] = max(0.0, improvement / len(target))
    return gains


def _binary_entropy_counts(pos: int, total: int) -> float:
    if total <= 0 or pos <= 0 or pos >= total:
        return 0.0
    p = pos / total
    return float(-(p * np.log2(p) + (1.0 - p) * np.log2(1.0 - p)))


def _max_sa_lift(counts: np.ndarray, size: int, global_dist: np.ndarray) -> float:
    return float(np.max(counts / max(size, 1) - global_dist))


def _coalesce_partitions(
    sa: np.ndarray,
    target: np.ndarray,
    numeric: Dict[str, np.ndarray],
    categorical: Dict[str, np.ndarray],
    ranges: Dict[str, float],
    hierarchies: Dict[str, Dict[str, List[str]]],
    leaves: Dict[str, Dict[str, int]],
    weights: Dict[str, float],
    active: Set[str],
    *,
    k: int,
    l: int,
    t: float,
    l_mode: str,
    emd_mode: str,
    global_dist: np.ndarray,
    sa_cardinality: int,
    class_limit: int,
    inf_limit: int,
    min_size: int,
    policy: SafeAnonymityPolicy,
    feasible: Callable[[np.ndarray, int], bool],
    ancestor: Callable[[Sequence[str], Dict[str, List[str]]], str],
    label_gain: Callable[[np.ndarray, np.ndarray], float],
) -> List[np.ndarray]:
    """Single-stage utility-guided fine-to-coarse coalescing with TDR privacy-cost penalty."""
    n = len(sa)
    k_micro = max(int(k), 20)
    num_cols = list(numeric.keys())
    cat_cols = list(categorical.keys())
    active_cols = [c for c in (*num_cols, *cat_cols) if c in active]
    w_sum = max(sum(0.05 + weights[c] for c in (*num_cols, *cat_cols)), 1e-12)
    w_num = np.array([0.05 + weights[c] for c in num_cols], dtype=np.float64)
    rng_v = np.array([max(ranges[c], 1e-12) for c in num_cols], dtype=np.float64)

    def best_micro_split(indices: np.ndarray):
        sz = len(indices)
        if sz < 2 * k_micro:
            return None
        best = None
        for col in active_cols:
            w = weights[col]
            if col in numeric:
                x = numeric[col][indices]
                order = np.argsort(x, kind="mergesort")
                xs = x[order]
                diffs = np.flatnonzero(np.diff(xs)) + 1
                diffs = diffs[(diffs >= k_micro) & (sz - diffs >= k_micro)]
                if not len(diffs):
                    continue
                if len(diffs) > 16:
                    diffs = diffs[np.linspace(0, len(diffs) - 1, 16, dtype=int)]
                y_cs = np.cumsum(target[indices[order]])
                y_tot = int(y_cs[-1])
                p_loss = float((xs[-1] - xs[0]) / max(ranges[col], 1e-12))
                for r in diffs:
                    l_loss = float((xs[r - 1] - xs[0]) / max(ranges[col], 1e-12))
                    r_loss = float((xs[-1] - xs[r]) / max(ranges[col], 1e-12))
                    red = sz * p_loss - r * l_loss - (sz - r) * r_loss
                    yl = int(y_cs[r - 1])
                    ig = (
                        sz * _binary_entropy_counts(y_tot, sz)
                        - r * _binary_entropy_counts(yl, int(r))
                        - (sz - r) * _binary_entropy_counts(y_tot - yl, int(sz - r))
                    )
                    sc = (0.05 + w) * red + policy.target_weight * ig
                    if best is None or sc > best[0]:
                        best = (float(sc), indices[order[:r]], indices[order[r:]])
            else:
                x = categorical[col][indices]
                if np.all(x == x[0]):
                    continue
                anc = ancestor(x, hierarchies[col])
                p_loss = (leaves[col].get(anc, 1) - 1) / max(leaves[col]["*"] - 1, 1)
                for mask in categorical_masks(x, hierarchies[col], anc):
                    r = int(mask.sum())
                    if min(r, sz - r) < k_micro:
                        continue
                    left, right = indices[mask], indices[~mask]
                    la = ancestor(x[mask], hierarchies[col])
                    ra = ancestor(x[~mask], hierarchies[col])
                    l_loss = (leaves[col].get(la, 1) - 1) / max(leaves[col]["*"] - 1, 1)
                    r_loss = (leaves[col].get(ra, 1) - 1) / max(leaves[col]["*"] - 1, 1)
                    red = sz * p_loss - r * l_loss - (sz - r) * r_loss
                    sc = (0.05 + w) * red + policy.target_weight * sz * label_gain(target[left], target[right])
                    if best is None or sc > best[0]:
                        best = (float(sc), left, right)
        return best

    leaves_dict: Dict[int, np.ndarray] = {0: np.arange(n, dtype=np.int64)}
    heap = []
    sp = best_micro_split(leaves_dict[0])
    if sp is not None:
        heapq.heappush(heap, (-sp[0], 0, sp[1], sp[2]))
    nxt = 1
    while heap and len(leaves_dict) < policy.max_cells:
        _, key, left, right = heapq.heappop(heap)
        if key not in leaves_dict:
            continue
        del leaves_dict[key]
        for part in (left, right):
            leaves_dict[nxt] = part
            sp2 = best_micro_split(part)
            if sp2 is not None:
                heapq.heappush(heap, (-sp2[0], nxt, sp2[1], sp2[2]))
            nxt += 1

    def make_cell(indices: np.ndarray) -> dict:
        lo = np.array([numeric[c][indices].min() for c in num_cols], dtype=np.float64) if num_cols else np.empty(0)
        hi = np.array([numeric[c][indices].max() for c in num_cols], dtype=np.float64) if num_cols else np.empty(0)
        csets = {c: frozenset(categorical[c][indices].tolist()) for c in cat_cols}
        bloss = float(((hi - lo) / rng_v * w_num).sum()) if num_cols else 0.0
        for c in cat_cols:
            anc = ancestor(list(csets[c]), hierarchies[c])
            bloss += (0.05 + weights[c]) * ((leaves[c].get(anc, 1) - 1) / max(leaves[c]["*"] - 1, 1))
        cnt = np.bincount(sa[indices], minlength=sa_cardinality)
        return {
            "idx": indices,
            "cnt": cnt,
            "n": len(indices),
            "yp": int(target[indices].sum()),
            "lo": lo,
            "hi": hi,
            "csets": csets,
            "bloss": bloss / w_sum,
            "lift": _max_sa_lift(cnt, len(indices), global_dist),
        }

    def violation(cnt: np.ndarray, sz: int) -> float:
        if sz <= 0:
            return 10.0
        p = cnt.astype(np.float64) / sz
        emd_val = emd_equal(p, global_dist) if emd_mode == "equal" else emd_ordered(p, global_dist)
        v_t = max(0.0, emd_val - t)
        nz = p[p > 0.0]
        if l_mode == "distinct":
            v_l = max(0.0, (l - len(nz)) / max(l, 1))
        else:
            ent_l = float(np.exp(-(nz * np.log(nz)).sum()))
            v_l = max(0.0, (l - ent_l) / max(l, 1))
        v_k = max(0.0, (min_size - sz) / max(min_size, 1))
        if v_t <= 1e-12 and v_l <= 1e-12 and v_k <= 1e-12 and feasible(cnt, sz):
            return 0.0
        return float(v_t + v_l + v_k + (0.0 if feasible(cnt, sz) else 1e-6))

    def merge_cost(c1: dict, c2: dict) -> float:
        n12 = c1["n"] + c2["n"]
        ig_loss = (
            n12 * _binary_entropy_counts(c1["yp"] + c2["yp"], n12)
            - c1["n"] * _binary_entropy_counts(c1["yp"], c1["n"])
            - c2["n"] * _binary_entropy_counts(c2["yp"], c2["n"])
        ) / n
        bloss = 0.0
        if num_cols:
            lo = np.minimum(c1["lo"], c2["lo"])
            hi = np.maximum(c1["hi"], c2["hi"])
            bloss = float(((hi - lo) / rng_v * w_num).sum())
        for c in cat_cols:
            anc = ancestor(list(c1["csets"][c] | c2["csets"][c]), hierarchies[c])
            bloss += (0.05 + weights[c]) * ((leaves[c].get(anc, 1) - 1) / max(leaves[c]["*"] - 1, 1))
        mb = bloss / w_sum
        ncp_inc = (n12 * mb - c1["n"] * c1["bloss"] - c2["n"] * c2["bloss"]) / n
        mcnt = c1["cnt"] + c2["cnt"]
        inf_drop = max(0.0, int(c1["cnt"].max() + c2["cnt"].max() - mcnt.max()) / n)
        lift_drop = max(0.0, max(c1["lift"], c2["lift"]) - _max_sa_lift(mcnt, n12, global_dist))
        util_cost = max(policy.target_weight, 0.25) * ig_loss + policy.ncp_weight * ncp_inc
        return float(util_cost / (1.0 + policy.risk_penalty * (20.0 * inf_drop + 2.0 * lift_drop)))

    cells = [make_cell(idx) for idx in leaves_dict.values()]

    # Satisfy (k, l, t) and min_size with minimum risk-adjusted utility cost
    while len(cells) > 1:
        viols = [violation(c["cnt"], c["n"]) for c in cells]
        worst_i = int(np.argmax(viols))
        if viols[worst_i] <= 1e-12:
            break
        ci = cells[worst_i]
        best_j, best_key = None, None
        for j, cj in enumerate(cells):
            if j == worst_i:
                continue
            mv = violation(ci["cnt"] + cj["cnt"], ci["n"] + cj["n"])
            v_drop = (viols[worst_i] + viols[j]) - mv
            cost = merge_cost(ci, cj)
            still = mv > 1e-12
            key = (1 if still else 0, mv if still else 0.0, cost, -v_drop)
            if best_key is None or key < best_key:
                best_key, best_j = key, j
        cj = cells[best_j]
        merged = make_cell(np.concatenate([ci["idx"], cj["idx"]]))
        cells.pop(max(worst_i, best_j))
        cells.pop(min(worst_i, best_j))
        cells.append(merged)

    # Enforce release-wide linkage and tightened inference limits with TDR privacy-cost ratio
    while len(cells) > 1:
        tot_inf = sum(int(c["cnt"].max()) for c in cells)
        need_inf = tot_inf > inf_limit
        need_cls = len(cells) > class_limit
        if not need_inf and not need_cls:
            break
        best_pair, best_key = None, None
        for i in range(len(cells)):
            for j in range(i + 1, len(cells)):
                ci, cj = cells[i], cells[j]
                mcnt = ci["cnt"] + cj["cnt"]
                inf_drop = int(ci["cnt"].max() + cj["cnt"].max() - mcnt.max())
                cost = merge_cost(ci, cj)
                if need_inf:
                    key = (0 if inf_drop > 0 else 1, cost / max(inf_drop, 1), cost)
                else:
                    key = (0, cost, -inf_drop)
                if best_key is None or key < best_key:
                    best_key, best_pair = key, (i, j)
        i, j = best_pair
        merged = make_cell(np.concatenate([cells[i]["idx"], cells[j]["idx"]]))
        cells.pop(j)
        cells.pop(i)
        cells.append(merged)

    return [c["idx"] for c in cells]


def safe_anonymity_partitions(
    sa: np.ndarray,
    target: np.ndarray,
    numeric: Dict[str, np.ndarray],
    categorical: Dict[str, np.ndarray],
    ranges: Dict[str, float],
    hierarchies: Dict[str, Dict[str, List[str]]],
    leaves: Dict[str, Dict[str, int]],
    *,
    k: int,
    sa_cardinality: int,
    policy: SafeAnonymityPolicy,
    feasible: Callable[[np.ndarray, int], bool],
    ancestor: Callable[[Sequence[str], Dict[str, List[str]]], str],
    label_gain: Callable[[np.ndarray, np.ndarray], float],
    l: int = 1,
    t: float = 1.0,
    l_mode: str = "distinct",
    emd_mode: str = "ordered",
    global_dist: np.ndarray | None = None,
) -> Tuple[List[np.ndarray], Set[str]]:
    """Run single-stage SafeAnonymity partitioning strictly on Train."""
    n = len(sa)
    root = np.arange(n, dtype=np.int64)
    root_counts = np.bincount(sa, minlength=sa_cardinality)
    root_correct = int(root_counts.max())
    if global_dist is None:
        global_dist = root_counts.astype(np.float64) / max(n, 1)

    class_limit = int(np.floor(policy.linkage_limit * n + 1e-9))
    raw_inf_limit = int(np.floor(policy.inference_limit * n + 1e-9))
    if class_limit < 1 or root_correct > raw_inf_limit:
        raise ValueError("The Train root exceeds the requested risk limit.")
    effective_inf_limit = max(root_correct, int(np.floor(policy.inference_limit * policy.inference_factor * n + 1e-9)))
    min_size = int(np.ceil(k * policy.size_factor))

    values_by_column = {**numeric, **categorical}
    if policy.use_qi_signal:
        signals = workload_signal(values_by_column, target)
        strongest = max(signals.values(), default=0.0)
        weights = {name: (sig / strongest if strongest > 0.0 else 1.0) for name, sig in signals.items()}
    else:
        weights = {name: 1.0 for name in values_by_column}

    if policy.weak_qi_fraction > 0.0:
        active = {name for name, w in weights.items() if w >= policy.weak_qi_fraction}
        if not active:
            active = set(values_by_column)
    else:
        active = set(values_by_column)
    weak_cols = set(values_by_column) - active

    if policy.strategy == "coalesce":
        parts = _coalesce_partitions(
            sa, target, numeric, categorical, ranges, hierarchies, leaves, weights, active,
            k=k, l=l, t=t, l_mode=l_mode, emd_mode=emd_mode, global_dist=global_dist,
            sa_cardinality=sa_cardinality, class_limit=class_limit, inf_limit=effective_inf_limit,
            min_size=min_size, policy=policy, feasible=feasible, ancestor=ancestor, label_gain=label_gain,
        )
        return parts, weak_cols

    # Direct single-stage privacy-efficiency best-first partitioning
    def candidates(indices: np.ndarray, counts: np.ndarray):
        sz = len(indices)
        if sz < 2 * min_size:
            return []
        p_lift = _max_sa_lift(counts, sz, global_dist)
        p_pros = 1.0 / sz
        options = []
        for col in active:
            w = weights[col]
            if col in numeric:
                x = numeric[col][indices]
                order = np.argsort(x, kind="mergesort")
                xs = x[order]
                diffs = np.flatnonzero(np.diff(xs)) + 1
                diffs = diffs[(diffs >= min_size) & (sz - diffs >= min_size)]
                if not len(diffs):
                    continue
                if len(diffs) > 24:
                    diffs = diffs[np.linspace(0, len(diffs) - 1, 24, dtype=int)]
                p_loss = float((xs[-1] - xs[0]) / max(ranges[col], 1e-12))
                if p_loss <= 0.0:
                    continue
                sa_oh = np.eye(sa_cardinality, dtype=np.int64)[sa[indices[order]]]
                sa_cs = np.cumsum(sa_oh, axis=0)
                y_cs = np.cumsum(target[indices[order]])
                y_tot = int(y_cs[-1])
                h_parent = _binary_entropy_counts(y_tot, sz)
                for r in diffs:
                    lc = sa_cs[r - 1]
                    rc = counts - lc
                    r_int = int(r)
                    n_r = sz - r_int
                    if not (feasible(lc, r_int) and feasible(rc, n_r)):
                        continue
                    l_loss = float((xs[r_int - 1] - xs[0]) / max(ranges[col], 1e-12))
                    r_loss = float((xs[-1] - xs[r_int]) / max(ranges[col], 1e-12))
                    red = (sz * p_loss - r_int * l_loss - n_r * r_loss) / sz
                    yl = int(y_cs[r_int - 1])
                    ig = h_parent - (r_int / sz) * _binary_entropy_counts(yl, r_int) - (n_r / sz) * _binary_entropy_counts(y_tot - yl, n_r)
                    util = (0.05 + w) * policy.ncp_weight * red + policy.target_weight * ig
                    if util <= 0.0:
                        continue
                    extra_inf = int(lc.max() + rc.max() - counts.max())
                    d_inf = max(0.0, extra_inf / sz)
                    d_lift = max(0.0, max(_max_sa_lift(lc, r_int, global_dist), _max_sa_lift(rc, n_r, global_dist)) - p_lift)
                    d_pros = max(0.0, (1.0 / min(r_int, n_r)) - p_pros)
                    denom = 1.0 + policy.risk_penalty * (2.0 * d_inf + d_lift + 2.0 * d_pros)
                    score = (sz * util) / denom
                    options.append((float(score), extra_inf, indices[order[:r_int]], lc.copy(), indices[order[r_int:]], rc.copy()))
            else:
                x = categorical[col][indices]
                if np.all(x == x[0]):
                    continue
                anc = ancestor(x, hierarchies[col])
                p_loss = (leaves[col].get(anc, 1) - 1) / max(leaves[col]["*"] - 1, 1)
                if p_loss <= 0.0:
                    continue
                for mask in categorical_masks(x, hierarchies[col], anc):
                    r_int = int(mask.sum())
                    n_r = sz - r_int
                    if min(r_int, n_r) < min_size:
                        continue
                    left, right = indices[mask], indices[~mask]
                    lc = np.bincount(sa[left], minlength=sa_cardinality)
                    rc = counts - lc
                    if not (feasible(lc, r_int) and feasible(rc, n_r)):
                        continue
                    la = ancestor(x[mask], hierarchies[col])
                    ra = ancestor(x[~mask], hierarchies[col])
                    l_loss = (leaves[col].get(la, 1) - 1) / max(leaves[col]["*"] - 1, 1)
                    r_loss = (leaves[col].get(ra, 1) - 1) / max(leaves[col]["*"] - 1, 1)
                    red = (sz * p_loss - r_int * l_loss - n_r * r_loss) / sz
                    ig = label_gain(target[left], target[right])
                    util = (0.05 + w) * policy.ncp_weight * red + policy.target_weight * ig
                    if util <= 0.0:
                        continue
                    extra_inf = int(lc.max() + rc.max() - counts.max())
                    d_inf = max(0.0, extra_inf / sz)
                    d_lift = max(0.0, max(_max_sa_lift(lc, r_int, global_dist), _max_sa_lift(rc, n_r, global_dist)) - p_lift)
                    d_pros = max(0.0, (1.0 / min(r_int, n_r)) - p_pros)
                    denom = 1.0 + policy.risk_penalty * (2.0 * d_inf + d_lift + 2.0 * d_pros)
                    score = (sz * util) / denom
                    options.append((float(score), extra_inf, left, lc, right, rc))
        options.sort(key=lambda o: (-o[0], o[1]))
        return options

    frontier = []
    partitions: Dict[int, np.ndarray] = {0: root}

    def enqueue(key: int, opts, budget: int) -> None:
        for pos, ch in enumerate(opts):
            if ch[1] <= budget:
                heapq.heappush(frontier, (-ch[0], key, pos, opts))
                return

    budget = effective_inf_limit - root_correct
    enqueue(0, candidates(root, root_counts), budget)
    next_key = 1
    while frontier and len(partitions) < class_limit:
        _, key, pos, opts = heapq.heappop(frontier)
        _, extra, left, lc, right, rc = opts[pos]
        if extra > budget:
            enqueue(key, opts[pos + 1:], budget)
            continue
        budget -= extra
        del partitions[key]
        for rows, cnt in ((left, lc), (right, rc)):
            partitions[next_key] = rows
            if len(partitions) < class_limit:
                enqueue(next_key, candidates(rows, cnt), budget)
            next_key += 1

    return list(partitions.values()), weak_cols
