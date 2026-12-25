"""Published baseline anonymizer implementations (Mondrian, TDR, InfoGain Mondrian, MDAV-generic)."""

import importlib
import random
import sys
from dataclasses import dataclass

import numpy as np

from src.config import ROOT_DIR

AUTHOR_COMMIT = "160b63e973defe023357a0ca359e6223fb68573b"
AUTHOR_SOURCE = ROOT_DIR / "sources" / "k-AnonML"
AUTHOR_METHODS = {
    "paper_mondrian": ("basic_mondrian.mondrian", "mondrian"),
}
PUBLISHED_METHODS = {"paper_mondrian", "paper_tds", "paper_infogain", "paper_mdav"}


@dataclass
class ReleaseGroup:
    indices: np.ndarray
    numerical: dict
    categorical: dict

    @property
    def key(self):
        return tuple(self.numerical.values()) + tuple(self.categorical.values())


def group_release(groups):
    """Merge partitions that publish identical QI tuples."""
    by_key = {}
    for group in groups:
        by_key.setdefault(group.key, []).append(group)
    return [
        ReleaseGroup(np.concatenate([g.indices for g in same]), same[0].numerical, same[0].categorical)
        for same in by_key.values()
    ]


def _author_hierarchies(spec, num_arrays, cat_arrays):
    from basic_mondrian.models.gentree import GenTree
    from basic_mondrian.models.numrange import NumRange

    trees, columns = [], []
    for col in spec.qi_num:
        text = [str(float(value)) for value in num_arrays[col]]
        values, counts = np.unique(num_arrays[col], return_counts=True)
        sorted_text = [str(float(value)) for value in values]
        tree = NumRange(sorted_text, dict(zip(sorted_text, counts)))
        tree.range = tree.range or 1.0
        trees.append(tree)
        columns.append(text)
    for col in spec.qi_cat:
        paths = spec.dgh[col]
        observed = set(cat_arrays[col])
        if not observed <= paths.keys():
            raise ValueError(f"Unknown categories in {col}: {sorted(observed - paths.keys())}")
        nodes = {"*": GenTree("*")}
        for leaf, path in sorted(paths.items()):
            parent = nodes["*"]
            for name in reversed(path[1:-1]):
                if name not in nodes:
                    nodes[name] = GenTree(name, parent)
                parent = nodes[name]
            name = "leaf:" + leaf
            nodes[name] = GenTree(name, parent, isleaf=True)
        trees.append(nodes)
        columns.append(["leaf:" + value for value in cat_arrays[col]])
    return trees, columns


def author_release(method, spec, num_arrays, cat_arrays, k, seed):
    if not (AUTHOR_SOURCE / "LICENSE").is_file():
        raise FileNotFoundError(f"Missing Apache-2.0 k-AnonML checkout at {AUTHOR_COMMIT}: {AUTHOR_SOURCE}")
    checkout = str(AUTHOR_SOURCE)
    if checkout not in sys.path:
        sys.path.append(checkout)
    module_name, function = AUTHOR_METHODS[method]
    module = importlib.import_module(module_name)
    trees, columns = _author_hierarchies(spec, num_arrays, cat_arrays)
    qi_count = len(columns)
    rows = [list(values) + [index] for index, values in enumerate(zip(*columns))]
    state = random.getstate()
    module.IS_CAT.clear()
    split_numeric = module.split_numerical

    def check_numeric_split(*args):
        children = split_numeric(*args)
        return children if all(len(child) >= k for child in children) else []

    module.split_numerical = check_numeric_split
    random.seed(seed)
    try:
        published, _ = getattr(module, function)(trees, rows, k, qi_count, [qi_count])
    finally:
        random.setstate(state)
        module.split_numerical = split_numeric
    indices = [int(row[-1]) for row in published]
    if sorted(indices) != list(range(len(rows))):
        raise ValueError("Author implementation changed the set of source row positions.")
    by_key = {}
    for row in published:
        by_key.setdefault(tuple(row[:-1]), []).append(int(row[-1]))
    return [
        ReleaseGroup(
            np.asarray(members),
            {c: (float(raw.split(",")[0]), float(raw.split(",")[-1]))
             for c, raw in zip(spec.qi_num, key)},
            {c: raw.removeprefix("leaf:")
             for c, raw in zip(spec.qi_cat, key[len(spec.qi_num):])},
        )
        for key, members in by_key.items()
    ]


def infogain_partitions(spec, num_arrays, cat_arrays, target, k):
    """Greedy single-target conditional entropy minimization (LeFevre 2008 §3.1.1)."""
    _, targets = np.unique(target, return_inverse=True)
    target_count = int(targets.max() + 1)
    indicators = np.eye(target_count, dtype=np.int64)[targets]

    def unnormalized_entropy(counts):
        sizes = counts.sum(axis=-1, keepdims=True)
        with np.errstate(divide="ignore", invalid="ignore"):
            logs = np.log(np.divide(counts, sizes, out=np.ones_like(counts, dtype=float), where=counts > 0))
        return -(counts * logs).sum(axis=-1)

    states = [(np.arange(len(targets)), {col: "*" for col in spec.qi_cat})]
    leaves = []
    while states:
        idx, parents = states.pop()
        if len(idx) < 2 * k:
            leaves.append(idx)
            continue
        total = indicators[idx].sum(axis=0)
        incumbent = float(unnormalized_entropy(total))
        best = None
        for col in spec.qi_num:
            values = num_arrays[col][idx]
            order = np.argsort(values, kind="stable")
            ranks = np.flatnonzero(np.diff(values[order])) + 1
            ranks = ranks[(ranks >= k) & (len(idx) - ranks >= k)]
            if not len(ranks):
                continue
            accumulated = np.cumsum(indicators[idx[order]], axis=0)[ranks - 1]
            scores = unnormalized_entropy(accumulated) + unnormalized_entropy(total - accumulated)
            pos = int(scores.argmin())
            if scores[pos] < incumbent - 1e-9:
                incumbent = float(scores[pos])
                pivot = ranks[pos]
                best = [(idx[order[:pivot]], parents), (idx[order[pivot:]], parents)]
        for col in spec.qi_cat:
            parent = parents[col]
            paths = spec.dgh[col]
            unique = set(cat_arrays[col][idx])
            child = {}
            for leaf in unique:
                path = paths[leaf]
                offset = path.index(parent)
                child[leaf] = path[max(offset - 1, 0)]
            values = np.array([child[leaf] for leaf in cat_arrays[col][idx]])
            partitions = [(name, idx[values == name]) for name in np.unique(values)]
            if len(partitions) < 2 or any(len(rows) < k for _, rows in partitions):
                continue
            loss = sum(float(unnormalized_entropy(indicators[rows].sum(axis=0))) for _, rows in partitions)
            if loss < incumbent - 1e-9:
                incumbent = loss
                best = [(rows, {**parents, col: child_name}) for child_name, rows in partitions]
        if best is None:
            leaves.append(idx)
        else:
            states.extend(reversed(best))
    return leaves


def mdav_partitions(spec, nums, cats, k):
    """MDAV seed/nearest-neighbor microaggregation with mixed-QI encoding (Domingo-Ferrer & Torra 2005)."""
    features = []
    for col in spec.qi_num:
        values = nums[col]
        features.append(((values - values.mean()) / max(values.std(), 1e-12))[:, None])
    for col in spec.qi_cat:
        _, inverse = np.unique(cats[col], return_inverse=True)
        features.append(np.eye(inverse.max() + 1)[inverse] / np.sqrt(2))
    data = np.ascontiguousarray(np.concatenate(features, axis=1), dtype=np.float64)
    squared_norm = np.einsum("ij,ij->i", data, data)
    remaining = np.arange(len(data))
    clusters = []

    def distances(pivot):
        return squared_norm[remaining] - 2 * (data[remaining] @ pivot)

    def nearest(seed):
        nonlocal remaining
        d = distances(data[remaining[seed]])
        d[seed] = -1
        threshold = np.partition(d, k - 1)[k - 1]
        first = np.flatnonzero(d < threshold)
        ties = np.flatnonzero(d == threshold)[:k - len(first)]
        selected = np.concatenate((first, ties))
        clusters.append(remaining[selected])
        keep = np.ones(len(remaining), dtype=bool)
        keep[selected] = False
        remaining = remaining[keep]

    while len(remaining) >= 3 * k:
        first = distances(data[remaining].mean(axis=0)).argmax()
        far = distances(data[remaining[first]])
        far[first] = -1
        second = remaining[far.argmax()]
        nearest(first)
        position = np.flatnonzero(remaining == second)
        nearest(int(position[0]) if len(position) else distances(data[second]).argmax())
    if len(remaining) >= 2 * k:
        nearest(distances(data[remaining].mean(axis=0)).argmax())
    if len(remaining):
        clusters.append(remaining)
    return clusters


def tds_release(spec, nums, cats, target, k):
    """Top-down refinement with one joint QID (Fung, Wang & Yu 2007)."""
    from sklearn.metrics import mutual_info_score

    n, dimensions = len(target), len(spec.qi_cols)
    current = np.zeros((n, dimensions), dtype=np.int64)
    levels = {col: {0: np.arange(n)} for col in spec.qi_cols}
    labels = [
        {0: (float(nums[col].min()), float(nums[col].max())) if col in nums else "*"}
        for col in spec.qi_cols
    ]
    next_label = [1] * dimensions
    observed_min = n

    def children(col, indices, label):
        if col in cats:
            hierarchy = spec.dgh[col]
            keys = []
            for leaf in cats[col][indices]:
                path = hierarchy[leaf]
                offset = path.index(label)
                keys.append(path[max(0, offset - 1)])
            keys = np.asarray(keys)
        else:
            values = nums[col][indices]
            boundaries = np.unique(values)[:-1]
            if not len(boundaries):
                return [], 0.0
            order = np.argsort(values, kind="stable")
            limits = np.flatnonzero(np.diff(values[order])) + 1
            _, encoded = np.unique(target[indices], return_inverse=True)
            counts = np.cumsum(np.eye(int(encoded.max() + 1), dtype=int)[encoded[order]], axis=0)

            def contribution(count):
                probs = count / count.sum(axis=1, keepdims=True)
                return -(count * np.log(np.maximum(probs, 1e-15))).sum(axis=1)

            cut = boundaries[np.argmin(contribution(counts[limits - 1]) + contribution(counts[-1] - counts[limits - 1]))]
            keys = values > cut
        names, inverse = np.unique(keys, return_inverse=True)
        if len(names) < 2:
            return [], 0.0
        partitions = []
        for position, name in enumerate(names):
            rows = indices[inverse == position]
            value = (float(nums[col][rows].min()), float(nums[col][rows].max())) if col in nums else str(name)
            partitions.append((value, rows))
        return partitions, float(mutual_info_score(inverse, target[indices]))

    rejected = set()
    while True:
        best_score, best = 0.0, None
        for i, col in enumerate(spec.qi_cols):
            for label_id, indices in levels[col].items():
                if (i, label_id) in rejected:
                    continue
                if len(indices) < 2 * k or np.all(target[indices] == target[indices[0]]):
                    rejected.add((i, label_id))
                    continue
                parts, gain = children(col, indices, labels[i][label_id])
                if gain <= 1e-12:
                    rejected.add((i, label_id))
                    continue
                minimum = observed_min
                peers = np.arange(dimensions) != i
                for _, rows in parts:
                    if peers.any():
                        _, counts = np.unique(current[rows][:, peers], axis=0, return_counts=True)
                        minimum = min(minimum, int(counts.min()))
                    else:
                        minimum = min(minimum, len(rows))
                if minimum < k:
                    rejected.add((i, label_id))
                    continue
                score = gain / (1 + observed_min - minimum)
                if score > best_score:
                    best_score, best = score, (i, col, label_id, parts, minimum)
        if best is None:
            break
        i, col, label_id, parts, observed_min = best
        del levels[col][label_id]
        for value, rows in parts:
            new = next_label[i]
            current[rows, i] = new
            levels[col][new] = rows
            labels[i][new] = value
            next_label[i] += 1
    keys, inverse = np.unique(current, axis=0, return_inverse=True)
    order = np.argsort(inverse, kind="stable")
    groups = np.split(order, np.flatnonzero(np.diff(inverse[order])) + 1)
    result = []
    for key, rows in zip(keys, groups):
        values = [labels[i][value] for i, value in enumerate(key)]
        result.append(ReleaseGroup(rows, dict(zip(spec.qi_num, values)),
                                   dict(zip(spec.qi_cat, values[len(spec.qi_num):]))))
    return result
