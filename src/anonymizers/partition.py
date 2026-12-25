"""Candidate numeric and taxonomy cuts for SafeAnonymity."""

import numpy as np


def numeric_masks(values: np.ndarray):
    """Use value boundaries so equal values are never arbitrarily split."""
    cuts = np.unique(np.quantile(values, [0.25, 0.50, 0.75], method="lower"))
    for cut in cuts:
        yield values <= cut


def categorical_masks(values: np.ndarray, hierarchy: dict[str, list[str]], ancestor: str):
    """Try isolating each immediate taxonomy child and a balanced child split."""
    labels, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    groups = []
    for label in labels:
        path = hierarchy.get(label, [label, "*"])
        level = path.index(ancestor) if ancestor in path else 0
        groups.append(path[max(0, level - 1)])
    children, child_index = np.unique(groups, return_inverse=True)
    row_group = child_index[inverse]
    totals = np.bincount(child_index, weights=counts, minlength=len(children))
    order = np.argsort(-totals, kind="stable")
    # Limit branching at high-cardinality taxonomy nodes.
    for j in order[:4 if len(children) > 2 else 1]:
        yield row_group == j
    if len(children) > 2:
        left = np.zeros(len(children), dtype=bool)
        left_count = right_count = 0
        for j in order:
            if left_count <= right_count:
                left[j] = True
                left_count += totals[j]
            else:
                right_count += totals[j]
        yield left[row_group]
