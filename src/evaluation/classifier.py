"""Fixed predictive utility evaluator and runtime measurement."""

import time
from typing import Any, Dict, Optional, Tuple

import numpy as np
import psutil
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

CLASSIFIER_NAMES = ("GradientBoosting", "RandomForest", "LogisticRegression")


def find_optimal_val_threshold(y_val: np.ndarray, p_val: np.ndarray) -> Tuple[float, float, float]:
    """Select threshold tau* maximizing Validation Macro-F1 via exact NumPy confusion counts."""
    grid = np.unique(np.concatenate([np.linspace(0.01, 0.20, 39), np.linspace(0.20, 0.90, 71)]))
    y_pos = y_val == 1
    y_neg = ~y_pos
    n_pos = int(y_pos.sum())
    n_neg = int(y_neg.sum())
    n_tot = max(len(y_val), 1)
    best_tau, best_f1, best_acc = 0.5, -1.0, 0.0
    for tau in grid:
        pred = p_val >= tau
        tp = int((pred & y_pos).sum())
        fp = int((pred & y_neg).sum())
        fn = n_pos - tp
        tn = n_neg - fp
        d1 = 2 * tp + fp + fn
        d0 = 2 * tn + fn + fp
        f1 = 0.5 * ((2.0 * tp / d1 if d1 > 0 else 0.0) + (2.0 * tn / d0 if d0 > 0 else 0.0))
        if f1 > best_f1:
            best_f1 = f1
            best_tau = float(tau)
            best_acc = float((tp + tn) / n_tot)
    return best_tau, best_f1, best_acc


def get_process_rss_mb() -> float:
    """Return the current process resident memory in MiB."""
    return psutil.Process().memory_info().rss / (1024 ** 2)


def train_sklearn_model(
    model_name: str,
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_va: np.ndarray,
    y_va: np.ndarray,
    x_te: np.ndarray,
    seed: int,
    sample_weights_tr: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Fit a scikit-learn binary classifier on an anonymized release."""
    t0 = time.perf_counter()
    if model_name == "GradientBoosting":
        clf = HistGradientBoostingClassifier(
            max_iter=200,
            max_depth=6,
            learning_rate=0.06,
            min_samples_leaf=20,
            l2_regularization=1.0,
            random_state=seed,
        )
        clf.fit(x_tr, y_tr.astype(np.int64), sample_weight=sample_weights_tr)
    elif model_name == "RandomForest":
        clf = RandomForestClassifier(
            n_estimators=200,
            max_depth=12,
            min_samples_leaf=10,
            n_jobs=1,
            random_state=seed,
        )
        clf.fit(x_tr, y_tr.astype(np.int64), sample_weight=sample_weights_tr)
    elif model_name == "LogisticRegression":
        clf = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, C=1.0, random_state=seed)),
        ])
        fit_kwargs = {} if sample_weights_tr is None else {"clf__sample_weight": sample_weights_tr}
        clf.fit(x_tr, y_tr.astype(np.int64), **fit_kwargs)
    else:
        raise ValueError(f"Unknown utility evaluator {model_name!r}")

    train_time = float(time.perf_counter() - t0)
    p_val = clf.predict_proba(x_va)[:, 1].astype(np.float64)
    t_inf0 = time.perf_counter()
    p_test = clf.predict_proba(x_te)[:, 1].astype(np.float64)
    inf_ms_per_1k = float((time.perf_counter() - t_inf0) * 1000.0 / max(len(x_te) / 1000.0, 1e-6))
    tau_star, val_macro_f1, val_acc_star = find_optimal_val_threshold(y_va, p_val)
    return {
        "model": clf,
        "p_val": p_val,
        "p_test": p_test,
        "tau_star": tau_star,
        "val_acc_star": val_acc_star,
        "val_macro_f1": val_macro_f1,
        "train_time_sec": train_time,
        "inf_ms_per_1k": inf_ms_per_1k,
    }
