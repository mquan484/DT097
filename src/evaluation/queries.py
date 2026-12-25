"""Workload-fixed count-query utility task for published (k, l, t) tables."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from src.anonymizers.anonymize import ReleasedEquivalenceModel
from src.config import DatasetSpec


@dataclass(frozen=True)
class CountQuery:
    """Conjunction count query over numerical QIs, categorical QIs, and optional SA."""

    query_id: str
    family: str
    num_ranges: Dict[str, Tuple[float, float]]
    cat_sets: Dict[str, Tuple[str, ...]]
    sa_values: Tuple[str, ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "query_id": self.query_id,
            "family": self.family,
            "num_ranges": {k: [float(v[0]), float(v[1])] for k, v in self.num_ranges.items()},
            "cat_sets": {k: list(v) for k, v in self.cat_sets.items()},
            "sa_values": list(self.sa_values),
        }

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "CountQuery":
        return cls(
            query_id=str(payload["query_id"]),
            family=str(payload["family"]),
            num_ranges={k: (float(v[0]), float(v[1])) for k, v in payload["num_ranges"].items()},
            cat_sets={k: tuple(str(x) for x in v) for k, v in payload["cat_sets"].items()},
            sa_values=tuple(str(x) for x in payload.get("sa_values", ())),
        )


def _dgh_leaf_map(spec: DatasetSpec) -> Dict[str, Dict[str, frozenset[str]]]:
    """Map every DGH ancestor node to its set of leaf category labels."""
    result: Dict[str, Dict[str, frozenset[str]]] = {}
    for col in spec.qi_cat:
        dgh = spec.dgh[col]
        rev: Dict[str, set[str]] = {}
        for leaf, path in dgh.items():
            for anc in path:
                rev.setdefault(anc, set()).add(str(leaf))
        rev.setdefault("*", set(str(k) for k in dgh.keys()))
        result[col] = {node: frozenset(leaves) for node, leaves in rev.items()}
    return result


def _public_numeric_domains(spec: DatasetSpec) -> Dict[str, Optional[np.ndarray]]:
    """Return sorted public numerical QI domains declared in DatasetSpec (zero raw Train leakage).

    For continuous numerical QIs not listed in `spec.num_domains`, returns None so interval
    overlap uses continuous uniform density `(inter_hi - inter_lo) / (ec_hi - ec_lo)`.
    """
    domains: Dict[str, Optional[np.ndarray]] = {}
    for col in spec.qi_num:
        declared = spec.num_domains.get(col) if getattr(spec, "num_domains", None) else None
        domains[col] = np.sort(np.asarray(declared, dtype=np.float64)) if declared else None
    return domains


def true_query_count(frame: pd.DataFrame, spec: DatasetSpec, query: CountQuery) -> int:
    """Exact count of records matching `query` on an ungeneralized table."""
    mask = np.ones(len(frame), dtype=bool)
    for col, (lo, hi) in query.num_ranges.items():
        vals = frame[col].to_numpy(dtype=np.float64)
        mask &= (vals >= lo - 1e-12) & (vals <= hi + 1e-12)
    for col, allowed in query.cat_sets.items():
        mask &= frame[col].astype(str).isin(allowed).to_numpy()
    if query.sa_values:
        mask &= frame[spec.sa_col].astype(str).isin(query.sa_values).to_numpy()
    return int(mask.sum())


def _numeric_overlap_fraction(
    ec_lo: float,
    ec_hi: float,
    q_lo: float,
    q_hi: float,
    domain: Optional[np.ndarray],
) -> float:
    """Uniform-assumption overlap fraction between an EC interval and a query interval."""
    if q_hi < ec_lo - 1e-12 or q_lo > ec_hi + 1e-12:
        return 0.0
    if domain is not None:
        in_ec = (domain >= ec_lo - 1e-12) & (domain <= ec_hi + 1e-12)
        n_ec = int(in_ec.sum())
        if n_ec == 0:
            return 1.0 if (ec_lo >= q_lo - 1e-12 and ec_hi <= q_hi + 1e-12) else 0.0
        in_q = in_ec & (domain >= q_lo - 1e-12) & (domain <= q_hi + 1e-12)
        return float(int(in_q.sum()) / n_ec)
    span = ec_hi - ec_lo
    if span <= 1e-12:
        return 1.0 if (q_lo - 1e-12 <= ec_lo <= q_hi + 1e-12) else 0.0
    inter_lo = max(ec_lo, q_lo)
    inter_hi = min(ec_hi, q_hi)
    if inter_hi < inter_lo:
        return 0.0
    if inter_hi == inter_lo:
        return 0.0
    return float((inter_hi - inter_lo) / span)


def _query_ec_fractions(
    release: ReleasedEquivalenceModel,
    query: CountQuery,
    leaf_map: Dict[str, Dict[str, frozenset[str]]],
    num_domains: Optional[Dict[str, Optional[np.ndarray]]],
) -> np.ndarray:
    """Compute each published class's contribution per SA count."""
    fractions = np.zeros(len(release.ec_sizes), dtype=float)
    for r in range(len(release.ec_sizes)):
        frac = 1.0
        bounds = release.ec_num_bounds[r]
        for col, (q_lo, q_hi) in query.num_ranges.items():
            ec_lo, ec_hi = bounds[col]
            dom = None if num_domains is None else num_domains.get(col)
            frac *= _numeric_overlap_fraction(ec_lo, ec_hi, q_lo, q_hi, dom)
            if frac <= 0.0:
                break
        if frac <= 0.0:
            continue
        cats = release.ec_cat_vals[r]
        for col, allowed in query.cat_sets.items():
            gen_node = cats[col]
            leaves = leaf_map[col].get(gen_node, leaf_map[col]["*"])
            if not leaves:
                frac = 0.0
                break
            matched = len(leaves.intersection(allowed))
            frac *= matched / len(leaves)
            if frac <= 0.0:
                break
        fractions[r] = frac
    return fractions


def count_query_sa_design(release: ReleasedEquivalenceModel, queries: Sequence[CountQuery]) -> np.ndarray:
    """Linear workload coefficients over class-by-SA counts on a fixed release geometry."""
    leaves = _dgh_leaf_map(release.spec)
    domains = _public_numeric_domains(release.spec)
    result = np.zeros((len(queries), len(release.ec_sizes), len(release.sa_to_idx)), dtype=float)
    for i, query in enumerate(queries):
        selected = [index for value, index in release.sa_to_idx.items() if not query.sa_values or value in query.sa_values]
        fractions = _query_ec_fractions(release, query, leaves, domains)
        result[i][:, selected] = fractions[:, None]
    return result


def estimate_query_count(
    release: ReleasedEquivalenceModel,
    query: CountQuery,
    leaf_map: Optional[Dict[str, Dict[str, frozenset[str]]]] = None,
    num_domains: Optional[Dict[str, Optional[np.ndarray]]] = None,
) -> float:
    """Estimate query count from a Train-side published table under uniform EC distribution."""
    if not release.is_feasible or not release.ec_sizes:
        return 0.0
    if leaf_map is None:
        leaf_map = _dgh_leaf_map(release.spec)
    sa_indices = [release.sa_to_idx[s] for s in query.sa_values if s in release.sa_to_idx]
    if query.sa_values and not sa_indices:
        return 0.0
    total = 0.0
    fractions = _query_ec_fractions(release, query, leaf_map, num_domains)
    for r, (ec_size, frac) in enumerate(zip(release.ec_sizes, fractions)):
        if sa_indices:
            sa_prob = float(release.ec_sa_probs[r, sa_indices].sum())
            frac *= sa_prob
        total += ec_size * frac
    return float(total)


def build_count_query_workload(
    train_df: pd.DataFrame,
    spec: DatasetSpec,
    n_queries: int = 120,
    seed: int = 42,
) -> List[CountQuery]:
    """Deterministically generate a fixed count-query workload from the Train schema and domain."""
    rng = np.random.default_rng(seed)
    num_vals = {col: np.sort(np.unique(train_df[col].to_numpy(dtype=np.float64))) for col in spec.qi_num}
    cat_vals = {col: sorted(train_df[col].astype(str).unique().tolist()) for col in spec.qi_cat}
    sa_vals = [str(v) for v in spec.sa_order if str(v) in set(train_df[spec.sa_col].astype(str).unique())]
    if not sa_vals:
        sa_vals = sorted(train_df[spec.sa_col].astype(str).unique().tolist())

    def sample_num_range(col: str) -> Tuple[float, float]:
        vals = num_vals[col]
        if len(vals) == 1:
            return float(vals[0]), float(vals[0])
        if len(vals) <= 12:
            i = int(rng.integers(0, len(vals)))
            width = int(rng.integers(0, max(1, len(vals) // 2)))
            j = min(len(vals) - 1, i + width)
            return float(vals[i]), float(vals[j])
        q1, q2 = sorted(rng.uniform(0.05, 0.95, size=2).tolist())
        if q2 - q1 < 0.15:
            q2 = min(1.0, q1 + 0.25)
        lo, hi = np.quantile(train_df[col].to_numpy(dtype=np.float64), [q1, q2])
        return float(lo), float(hi)

    def sample_cat_set(col: str) -> Tuple[str, ...]:
        vals = cat_vals[col]
        if len(vals) <= 1:
            return tuple(vals)
        size = int(rng.integers(1, max(2, len(vals))))
        chosen = sorted(rng.choice(vals, size=size, replace=False).tolist())
        return tuple(chosen)

    all_qi = list(spec.qi_num) + list(spec.qi_cat)
    queries: List[CountQuery] = []
    seen = set()
    families = ("qi1_sa", "qi2_sa", "qi2_only", "qi3_only")
    per_family = max(1, n_queries // len(families))

    for family in families:
        created = 0
        attempts = 0
        while created < per_family and attempts < per_family * 25:
            attempts += 1
            n_cols = 1 if family == "qi1_sa" else (2 if family in ("qi2_sa", "qi2_only") else min(3, len(all_qi)))
            chosen_cols = rng.choice(all_qi, size=min(n_cols, len(all_qi)), replace=False).tolist()
            n_ranges = {c: sample_num_range(c) for c in chosen_cols if c in spec.qi_num}
            c_sets = {c: sample_cat_set(c) for c in chosen_cols if c in spec.qi_cat}
            sa_q: Tuple[str, ...] = ()
            if family.endswith("_sa") and sa_vals:
                k_sa = 1 if len(sa_vals) <= 3 or rng.random() < 0.7 else 2
                sa_q = tuple(sorted(rng.choice(sa_vals, size=min(k_sa, len(sa_vals)), replace=False).tolist()))
            key = (
                family,
                tuple(sorted(n_ranges.items())),
                tuple(sorted(c_sets.items())),
                sa_q,
            )
            if key in seen:
                continue
            seen.add(key)
            qid = f"Q{len(queries) + 1:03d}"
            queries.append(CountQuery(qid, family, n_ranges, c_sets, sa_q))
            created += 1
    return queries


def evaluate_count_queries(
    train_df: pd.DataFrame,
    release: ReleasedEquivalenceModel,
    queries: Sequence[CountQuery],
    min_support: int = 25,
    sanity_fraction: float = 0.01,
) -> Dict[str, Any]:
    """Evaluate absolute and bounded/supported relative errors for a fixed count-query workload.

    Evaluation rules:
    - Estimation uses uniform distribution over each published EC's generalized numerical domain
      and DGH leaf set, multiplied by exact EC SA proportions.
    - Suppressed Train records are absent from the published table and naturally contribute error.
    - Small/zero true counts are handled via a sanity bound `s = max(1, round(sanity_fraction * N))`
      for bounded relative error AND reported separately from queries with `true_count >= min_support`.
    - Both absolute error (MAE, median AE, max AE, normalized MAE) and relative error are reported.
    """
    n_train = len(train_df)
    sanity_bound = max(1, int(round(sanity_fraction * n_train)))
    leaf_map = _dgh_leaf_map(release.spec)
    num_domains = _public_numeric_domains(release.spec)

    rows = []
    abs_errors = []
    bounded_rel_errors = []
    supported_rel_errors = []
    small_abs_errors = []

    for q in queries:
        true_c = true_query_count(train_df, release.spec, q)
        est_c = estimate_query_count(release, q, leaf_map=leaf_map, num_domains=num_domains)
        ae = abs(est_c - true_c)
        bre = ae / max(true_c, sanity_bound)
        abs_errors.append(ae)
        bounded_rel_errors.append(bre)
        if true_c >= min_support:
            sre = ae / true_c
            supported_rel_errors.append(sre)
        else:
            sre = None
            small_abs_errors.append(ae)
        rows.append({
            "query_id": q.query_id,
            "family": q.family,
            "true_count": true_c,
            "est_count": est_c,
            "abs_error": ae,
            "bounded_rel_error": bre,
            "supported_rel_error": sre,
        })

    abs_arr = np.asarray(abs_errors, dtype=np.float64)
    bre_arr = np.asarray(bounded_rel_errors, dtype=np.float64)
    sre_arr = np.asarray(supported_rel_errors, dtype=np.float64) if supported_rel_errors else np.array([np.nan])
    small_arr = np.asarray(small_abs_errors, dtype=np.float64) if small_abs_errors else np.array([0.0])

    return {
        "domain_source": "public_schema",
        "n_queries": len(queries),
        "min_support": int(min_support),
        "sanity_bound": int(sanity_bound),
        "n_supported_queries": int(len(supported_rel_errors)),
        "n_small_or_zero_queries": int(len(small_abs_errors)),
        "mae": float(np.mean(abs_arr)) if len(abs_arr) else 0.0,
        "median_ae": float(np.median(abs_arr)) if len(abs_arr) else 0.0,
        "max_ae": float(np.max(abs_arr)) if len(abs_arr) else 0.0,
        "nmae": float(np.mean(abs_arr) / max(n_train, 1)) if len(abs_arr) else 0.0,
        "bounded_mre": float(np.mean(bre_arr)) if len(bre_arr) else 0.0,
        "bounded_median_re": float(np.median(bre_arr)) if len(bre_arr) else 0.0,
        "supported_mre": float(np.nanmean(sre_arr)),
        "supported_median_re": float(np.nanmedian(sre_arr)),
        "small_query_mae": float(np.mean(small_arr)) if len(small_abs_errors) else 0.0,
        "per_query": rows,
    }
