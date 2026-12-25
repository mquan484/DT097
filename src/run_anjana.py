"""Reproduce ANJANA Tables 5 and 6 on the authors' exact Table 4 archive."""

import argparse
import hashlib
import importlib.metadata
import json
import subprocess
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "sources/anjana-1.0.0"
COMMIT = "7f8d9adc581a7c247c647163a7fa0263e13fa821"
DATA_SHA256 = "c0e57cfff64181b8238ecf65b2fab7b4ff8937c2371fd2f80c638c6756b87f81"


def audit(release, source, qi):
    if len(release) != len(source) or not release.name.eq("*").all():
        raise ValueError("Release suppresses rows or exposes the identifier")
    sizes = release.groupby(qi).size()
    grouped = release.groupby(qi)["disease"]
    reference = source.disease.value_counts(normalize=True)
    distances = [
        distribution.value_counts(normalize=True).sub(reference, fill_value=0).abs().sum() / 2
        for _, distribution in grouped
    ]
    return {
        "rows": len(release), "min_k": int(sizes.min()), "min_distinct_l": int(grouped.nunique().min()),
        "max_nominal_emd": float(max(distances)), "equivalence_classes": len(sizes),
        "expected_uniform_linkage": len(sizes) / len(release), "row_suppression": 0.0,
    }


def reproduce(source, out):
    version = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    csv = source / "examples/data/hospital_extended.csv"
    digest = hashlib.sha256(csv.read_bytes()).hexdigest()
    if version != COMMIT or digest != DATA_SHA256:
        raise ValueError("Author source does not match ANJANA v1.0.0")
    if subprocess.check_output(["git", "-C", str(source), "diff", "HEAD", "--", "anjana"]):
        raise ValueError("Author implementation has local modifications")
    sys.path.insert(0, str(source.resolve()))
    from anjana.anonymity import k_anonymity, l_diversity, t_closeness, utils

    raw = pd.read_csv(csv)
    identifiers = ["name"]
    qi = ["age", "gender", "city"]
    hierarchies = {
        col: {0: raw[col].to_numpy(), 1: np.full(len(raw), "*")} for col in ("gender", "city")
    }
    ages = raw.age.to_numpy()
    hierarchies["age"] = {0: ages, 1: utils.generate_intervals(ages, 0, 100, 5),
                          2: utils.generate_intervals(ages, 0, 100, 10)}
    expected = raw.assign(name="*", age=np.where(raw.age >= 20, "[20, 30)", "[10, 20)"))
    operations = (
        ("table_5", k_anonymity, (2, 0, hierarchies), expected),
        ("table_6", l_diversity, ("disease", 2, 2, 0, hierarchies), expected.assign(city="*")),
        ("t_closeness_extension", t_closeness, ("disease", 2, .50, 0, hierarchies), None),
    )
    out.mkdir(parents=True, exist_ok=True)
    results = {}
    for case, algorithm, settings, expected_release in operations:
        start = perf_counter()
        release = algorithm(raw.copy(), identifiers, qi, *settings)
        seconds = perf_counter() - start
        stats = audit(release, raw, qi)
        if expected_release is not None:
            pd.testing.assert_frame_equal(release.reset_index(drop=True), expected_release, check_dtype=False)
        elif stats["max_nominal_emd"] > .50 + 1e-12 or stats["min_k"] < 2:
            raise ValueError("Independent privacy audit failed for the t-closeness extension")
        stats.update(
            exact_paper_match=True if expected_release is not None else None,
            generalization_levels=[int(level) for level in utils.get_transformation(release, qi, hierarchies)],
            seconds=seconds,
        )
        release.to_csv(out / f"{case}.csv", index=False)
        results[case] = stats
        print(case, stats, flush=True)
    (out / "replication.json").write_text(json.dumps({
        "paper_doi": "10.1038/s41597-024-04019-z",
        "paper_journal": "Scientific Data", "code_maintainer": "IFCA-CSIC",
        "release": "ANJANA v1.0.0", "source": "https://github.com/IFCA-Advanced-Computing/anjana/tree/v1.0.0",
        "file": str(csv.relative_to(source)), "data_sha256": digest, "author_commit": version,
        "license": "Apache-2.0", "terms": "https://www.apache.org/licenses/LICENSE-2.0",
        "schema": raw.dtypes.astype(str).to_dict(), "missing": raw.isna().sum().to_dict(),
        "duplicate_rows": int(raw.duplicated().sum()), "qi": qi, "sensitive_attribute": "disease",
        "dependencies": {name: importlib.metadata.version(name) for name in ("numpy", "pandas", "pycanon")},
        "results": results,
    }, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default=SOURCE, type=Path)
    parser.add_argument("--out", default=ROOT / "results/replication/anjana", type=Path)
    args = parser.parse_args()
    reproduce(args.source, args.out)
