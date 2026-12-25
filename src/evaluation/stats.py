"""Paired statistical inference for held-out utility predictions."""

from typing import Dict, List, Optional

import numpy as np


class _BootstrapBinaryMetrics:
    """Compute rank and threshold metrics from sample counts on a fixed Test set."""

    def __init__(self, y: np.ndarray, p: np.ndarray, threshold: float) -> None:
        self.order = np.argsort(-p, kind="stable")
        ordered_p = p[self.order]
        self.y = y[self.order]
        self.ends = np.r_[np.flatnonzero(ordered_p[1:] != ordered_p[:-1]), len(y) - 1]
        self.threshold_n = int((ordered_p >= threshold).sum())

    def calculate(self, sample_counts: np.ndarray) -> np.ndarray:
        counts = sample_counts[self.order]
        total = np.cumsum(counts)
        tp = np.cumsum(counts * self.y)
        positives = tp[-1]
        negatives = total[-1] - positives
        tp_ties = tp[self.ends]
        total_ties = total[self.ends]
        fp_ties = total_ties - tp_ties
        gained_tp = np.diff(tp_ties, prepend=0)
        gained_fp = np.diff(fp_ties, prepend=0)
        auc = np.dot(tp_ties - 0.5 * gained_tp, gained_fp) / (positives * negatives)
        precision = np.divide(tp_ties, total_ties, out=np.zeros_like(tp_ties, dtype=float), where=total_ties > 0)
        ap = np.dot(precision, gained_tp) / positives
        threshold_tp = tp[self.threshold_n - 1] if self.threshold_n else 0
        predicted_positives = total[self.threshold_n - 1] if self.threshold_n else 0
        threshold_tn = negatives - (predicted_positives - threshold_tp)
        macro_f1 = threshold_tp / (positives + predicted_positives) + threshold_tn / (
            negatives + total[-1] - predicted_positives
        )
        return np.array([auc, ap, macro_f1])


def _paired_bootstrap_ci(
    y: np.ndarray,
    p_a: np.ndarray,
    p_b: np.ndarray,
    tau_a: float,
    tau_b: float,
    n_boot: int = 2000,
    seed: int = 42,
    groups: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Resample paired Test rows or entire Test households at fixed Validation thresholds."""
    if len(y) != len(p_a) or len(y) != len(p_b) or len(np.unique(y)) != 2:
        raise ValueError("Paired bootstrap requires aligned probabilities and both classes.")
    if groups is not None and len(groups) != len(y):
        raise ValueError("Bootstrap groups must align with the Test set.")
    rng = np.random.default_rng(seed)
    if groups is None:
        group_index = np.arange(len(y))
    else:
        _, group_index = np.unique(groups, return_inverse=True)
    n_units = int(group_index.max()) + 1
    metrics_a = _BootstrapBinaryMetrics(y, p_a, tau_a)
    metrics_b = _BootstrapBinaryMetrics(y, p_b, tau_b)
    original_counts = np.ones(len(y), dtype=np.int64)
    observed = metrics_a.calculate(original_counts) - metrics_b.calculate(original_counts)
    deltas = np.empty((n_boot, 3))
    for b in range(n_boot):
        while True:
            unit_counts = np.bincount(rng.integers(n_units, size=n_units), minlength=n_units)
            counts = unit_counts[group_index]
            if counts[y == 1].sum() > 0 and counts[y == 0].sum() > 0:
                break
        deltas[b] = metrics_a.calculate(counts) - metrics_b.calculate(counts)
    lo, hi = np.percentile(deltas, [2.5, 97.5], axis=0)
    lower_tail = (deltas <= 0.0).mean(axis=0)
    upper_tail = (deltas >= 0.0).mean(axis=0)
    p_values = np.clip(2.0 * np.minimum(lower_tail, upper_tail), 1.0 / (n_boot + 1), 1.0)
    output = {}
    for i, name in enumerate(("auroc", "auprc", "macro_f1")):
        output[f"delta_{name}"] = float(observed[i])
        output[f"{name}_ci95_lo"] = float(lo[i])
        output[f"{name}_ci95_hi"] = float(hi[i])
        output[f"p_boot_{name}"] = float(p_values[i])
    return output


def _holm_bonferroni(pvals: List[float]) -> List[float]:
    m = len(pvals)
    if m == 0:
        return []
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, pvals[idx] * (m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj.tolist()
