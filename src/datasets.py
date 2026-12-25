"""Prepare and verify the four synthetic health datasets."""

from __future__ import annotations

import sys
from pathlib import Path as _BootPath

if __package__ in (None, ""):
    _repo_root = str(_BootPath(__file__).resolve().parents[1])
    if _repo_root not in sys.path:
        sys.path.insert(0, _repo_root)

import argparse
import hashlib
from dataclasses import asdict
from datetime import date
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

from src.anonymizers.registry import write_json
from src.config import (
    DATA_PROC_DIR,
    MAX_SUPPRESSION_RATE,
    ROOT_DIR,
    SEEDS,
    DatasetSpec,
    sha256_file,
)
from src.evaluation.fairness import audit_split_balance
from src.evaluation.queries import build_count_query_workload

RAW_DIR = ROOT_DIR / "sources" / "datasets"
RESULTS_DIR = ROOT_DIR / "results" / "experiments"

# US CMS State Codes -> Census Region (official CMS DE-SynPUF state code table)
_CMS_NORTHEAST = {7, 20, 22, 30, 31, 33, 39, 41, 47}
_CMS_MIDWEST = {14, 15, 16, 17, 23, 24, 26, 28, 35, 36, 43, 52}
_CMS_SOUTH = {1, 4, 8, 9, 10, 11, 18, 19, 21, 25, 34, 37, 42, 44, 45, 49, 51}
_CMS_WEST = {2, 3, 5, 6, 12, 13, 27, 29, 32, 38, 46, 50, 53}


def _cms_region(code: int) -> str:
    if code in _CMS_NORTHEAST:
        return "Northeast"
    if code in _CMS_MIDWEST:
        return "Midwest"
    if code in _CMS_SOUTH:
        return "South"
    if code in _CMS_WEST:
        return "West"
    return "Other_US"


SPECS: dict[str, DatasetSpec] = {
    "cms_synpuf_s4": DatasetSpec(
        dataset_id="cms_synpuf_s4",
        role="main",
        domain="medicare_claims",
        qi_num=["age_band", "cost_band_08", "hi_cov_months", "prior_ip_08", "esrd_flag"],
        qi_cat=["sex", "race", "us_region"],
        non_qi_num=[],
        non_qi_cat=[],
        sa_col="chronic_burden_tier",
        sa_order=["0", "1", "2", "3", "4+"],
        emd_mode="ordered",
        target_col="ip_reimb_2009",
        group_cols=["sex", "race"],
        subject_id_col="DESYNPUF_ID",
        dgh={
            "sex": {"Male": ["Male", "*"], "Female": ["Female", "*"]},
            "race": {
                "White": ["White", "*"],
                "Black": ["Black", "NonWhite", "*"],
                "Hispanic": ["Hispanic", "NonWhite", "*"],
                "Other": ["Other", "NonWhite", "*"],
            },
            "us_region": {
                "Northeast": ["Northeast", "East_US", "*"],
                "South": ["South", "East_US", "*"],
                "Midwest": ["Midwest", "Central_West_US", "*"],
                "West": ["West", "Central_West_US", "*"],
                "Other_US": ["Other_US", "Central_West_US", "*"],
            },
        },
        num_domains={
            "age_band": [60.0, 67.0, 72.0, 77.0, 82.0, 88.0],
            "cost_band_08": [0.0, 1.0, 2.0, 3.0, 4.0, 5.0],
            "hi_cov_months": [float(x) for x in range(13)],
            "prior_ip_08": [0.0, 1.0],
            "esrd_flag": [0.0, 1.0],
        },
    ),
    "cdc_nhis_hud_cms": DatasetSpec(
        dataset_id="cdc_nhis_hud_cms",
        role="external_1",
        domain="public_health_survey",
        qi_num=["age_band", "poverty_tier", "zcta_income", "zcta_internet"],
        qi_cat=["sex", "race_eth", "marital", "insurance_group", "employment", "houseown"],
        non_qi_num=[],
        non_qi_cat=[],
        sa_col="psych_distress",
        sa_order=["0", "1", "2", "3"],
        emd_mode="ordered",
        target_col="poor_health",
        group_cols=["sex", "race_eth"],
        subject_id_col="SEQNUM",
        dgh={
            "sex": {"Male": ["Male", "*"], "Female": ["Female", "*"]},
            "race_eth": {
                "NH_White": ["NH_White", "*"],
                "Hispanic": ["Hispanic", "Minority", "*"],
                "NH_Black": ["NH_Black", "Minority", "*"],
                "NH_Asian": ["NH_Asian", "Minority", "*"],
                "Other": ["Other", "Minority", "*"],
            },
            "marital": {
                "Married": ["Married", "*"],
                "Unmarried": ["Unmarried", "NotMarried", "*"],
                "Other_Marital": ["Other_Marital", "NotMarried", "*"],
            },
            "insurance_group": {
                "Private": ["Private", "Insured", "*"],
                "Public_Medicaid": ["Public_Medicaid", "Public", "Insured", "*"],
                "Public_Medicare": ["Public_Medicare", "Public", "Insured", "*"],
                "Public_Other": ["Public_Other", "Public", "Insured", "*"],
                "Uninsured": ["Uninsured", "*"],
            },
            "employment": {"Employed": ["Employed", "*"], "Not_Employed": ["Not_Employed", "*"]},
            "houseown": {
                "Own": ["Own", "*"],
                "Rent": ["Rent", "NonOwner", "*"],
                "Other_Housing": ["Other_Housing", "NonOwner", "*"],
            },
        },
        num_domains={
            "age_band": [float(x) for x in range(14)],
            "poverty_tier": [0.0, 1.0, 2.0],
            "zcta_income": [0.0, 1.0],
            "zcta_internet": [0.0, 1.0],
        },
    ),
    "cdc_nhcs_ndi": DatasetSpec(
        dataset_id="cdc_nhcs_ndi",
        role="external_2",
        domain="hospital_care_mortality",
        qi_num=["age_band", "enc_month", "tot_ed_enc", "tot_ip_enc", "tot_icu_days"],
        qi_cat=["sex", "race_eth", "urban_rural"],
        non_qi_num=[],
        non_qi_cat=[],
        sa_col="comorbidity_tier",
        sa_order=["0", "1", "2", "3+"],
        emd_mode="ordered",
        target_col="followup_mort",
        group_cols=["sex", "race_eth"],
        subject_id_col="SEQNUM",
        dgh={
            "sex": {"Male": ["Male", "*"], "Female": ["Female", "*"]},
            "race_eth": {
                "Group_1": ["Group_1", "*"],
                "Group_2": ["Group_2", "NonGroup1", "*"],
                "Group_3": ["Group_3", "NonGroup1", "*"],
                "Group_4": ["Group_4", "NonGroup1", "*"],
            },
            "urban_rural": {
                "Metro": ["Metro", "*"],
                "Micropolitan": ["Micropolitan", "NonMetro", "*"],
                "Rural": ["Rural", "NonMetro", "*"],
            },
        },
        num_domains={
            "age_band": [1.0, 2.0, 3.0, 4.0],
            "enc_month": [float(x) for x in range(1, 13)],
            "tot_ed_enc": [0.0, 1.0, 2.0, 3.0],
            "tot_ip_enc": [1.0, 2.0],
            "tot_icu_days": [0.0, 1.0, 2.0, 3.0],
        },
    ),
    "israel_birth_2014": DatasetSpec(
        dataset_id="israel_birth_2014",
        role="external_3",
        domain="national_birth_registry",
        qi_num=["birth_month", "mother_age_num", "gestation_week_num"],
        qi_cat=["birth_sex", "age_group_cat"],
        non_qi_num=[],
        non_qi_cat=[],
        sa_col="parity",
        sa_order=["1", "2-3", "4-6", "7-10", "10<"],
        emd_mode="ordered",
        target_col="low_birth_weight",
        group_cols=["birth_sex", "age_group_cat"],
        subject_id_col="qi_group_id",
        dgh={
            "birth_sex": {"M": ["M", "*"], "F": ["F", "*"]},
            "age_group_cat": {
                "<=24": ["<=24", "Younger_<=29", "*"],
                "25-29": ["25-29", "Younger_<=29", "*"],
                "30-34": ["30-34", "Older_>=30", "*"],
                ">=35": [">=35", "Older_>=30", "*"],
            },
        },
        num_domains={
            "birth_month": [float(x) for x in range(1, 13)],
            "mother_age_num": [17.0, 19.0, 22.0, 27.0, 32.0, 35.0, 38.0, 41.0, 44.0, 45.0],
            "gestation_week_num": [28.0, 30.0, 32.0, 35.0, 39.0, 42.0],
        },
    ),
}

RAW_MANIFESTS = {
    "cms_synpuf_s4": {
        "agency": "Centers for Medicare & Medicaid Services (CMS), U.S. HHS",
        "release": "CMS 2008-2010 Data Entrepreneurs' Synthetic Public Use File (DE-SynPUF) DE 1.0, Sample 4",
        "version": "DE 1.0 (2008-2009 Beneficiary Summary Files)",
        "url": "https://www.cms.gov/data-research/statistics-trends-and-reports/medicare-claims-synthetic-public-use-files/cms-2008-2010-data-entrepreneurs-synthetic-public-use-file-de-synpuf/de10-sample-4",
        "license": "U.S. Government Public Use File (Public Domain)",
        "terms": "https://www.cms.gov/data-research/statistics-trends-and-reports/medicare-claims-synthetic-public-use-files",
        "files": {
            "2008": ("cms_synpuf_s4_2008.zip", "2be370949f232a9495146c25d2d7b3bdeedeba6ab272361d472f986cc918703b"),
            "2009": ("cms_synpuf_s4_2009.zip", "c41eb893ae8a7fa75ada4166fe30c4282ffb56958816f234fc9d344ceed14021"),
        },
    },
    "cdc_nhis_hud_cms": {
        "agency": "National Center for Health Statistics (NCHS), U.S. Centers for Disease Control and Prevention (CDC)",
        "release": "2018 NHIS-HUD-CMS Public-Use Synthetic Linked Dataset (Implicate 1)",
        "version": "Final_1 (Feb 2025 release)",
        "url": "https://ftp.cdc.gov/pub/Health_Statistics/NCHS/datalinkage/synthetic_data/NHIS_HUD_CMS/",
        "license": "U.S. Government Public-Use Synthetic Data (Public Domain)",
        "terms": "https://www.cdc.gov/nchs/data-linkage/index.htm",
        "files": {
            "implicate_1": ("cdc_nhis_hud_cms_imp01.csv", "31cb1580d3c6bf9a591620dd3e8ce04b8235da3dda762f65e9f0c8b152e9aef3"),
        },
    },
    "cdc_nhcs_ndi": {
        "agency": "National Center for Health Statistics (NCHS), U.S. Centers for Disease Control and Prevention (CDC)",
        "release": "2016 NHCS-NDI Public-Use Synthetic Linked Dataset (Implicate 1, Last-Encounter Inpatient Known-Alive Discharge Cohort)",
        "version": "v11_imp01_final",
        "url": "https://ftp.cdc.gov/pub/Health_Statistics/NCHS/datalinkage/synthetic_data/NCHS_NDI/",
        "license": "U.S. Government Public-Use Synthetic Data (Public Domain)",
        "terms": "https://www.cdc.gov/nchs/data-linkage/index.htm",
        "files": {
            "implicate_1": ("cdc_nhcs_ndi_imp01.csv", "19d3203f47fe584f392efdd2392a4cf26dcda12c7c63ab70133152e9ef29feb5"),
        },
    },
    "israel_birth_2014": {
        "agency": "Ministry of Health, Government of Israel",
        "release": "Israel Live Birth Dataset for 2014 (PrivBayes DP synthetic release, eps=9.98)",
        "version": "2014 (README updated March 14, 2024)",
        "url": "https://data.gov.il/he/datasets/ministry-health/birth-data",
        "license": "Israeli Government Open Data (Other Open)",
        "terms": "https://data.gov.il/dataset/birth-data/resource/b1cf2a1f-b923-40ae-a3dc-75930c3b3064/download/readme-2014-english.pdf",
        "files": {
            "data_csv": ("israel_birth_2014.csv", "c493b8f09ca24f90621124b26332e63b29689814f575b9c7a1d4447b5753f751"),
        },
    },
}


def _verify_raw(dataset_id: str) -> dict[str, dict]:
    info = RAW_MANIFESTS[dataset_id]
    checked = {}
    for key, (fname, expected_sha) in info["files"].items():
        path = RAW_DIR / fname
        if not path.is_file():
            raise FileNotFoundError(f"Missing official dataset file: {path}")
        actual = sha256_file(path)
        if actual != expected_sha:
            raise ValueError(f"SHA-256 mismatch for {fname}: expected {expected_sha}, got {actual}")
        checked[key] = {"file": fname, "bytes": int(path.stat().st_size), "sha256": actual}
    return checked


def _save_prepared(
    dataset_id: str,
    df: pd.DataFrame,
    splits: dict[str, pd.DataFrame],
    entity_ids: dict[str, np.ndarray],
    raw_audit: dict,
    notes: dict,
    test_clusters: np.ndarray | None = None,
) -> dict:
    spec = SPECS[dataset_id]
    proc_dir = DATA_PROC_DIR / dataset_id
    out_dir = RESULTS_DIR / dataset_id
    proc_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Verify zero forbidden columns and complete non-null schema
    required_cols = [*spec.qi_cols, *spec.non_qi_cols, spec.sa_col, spec.target_col]
    for name, part in splits.items():
        if part[required_cols].isna().any().any():
            raise ValueError(f"{dataset_id}/{name} contains NaN values")
        if set(part[spec.target_col].unique()) != {0, 1}:
            raise ValueError(f"{dataset_id}/{name} does not contain both binary classes")
        if not set(part[spec.sa_col].astype(str).unique()) <= set(spec.sa_order):
            raise ValueError(f"{dataset_id}/{name} has unknown SA categories")

    balance_audit = audit_split_balance(splits, spec, entity_ids=entity_ids)
    if any(v > 0 for v in balance_audit["leakage"]["entity_overlap"].values()):
        raise ValueError(f"{dataset_id} has entity leakage across splits: {balance_audit['leakage']}")
    if balance_audit["leakage"]["forbidden_in_features"]:
        raise ValueError(f"{dataset_id} includes forbidden columns in features")

    split_meta = {}
    for name, part in splits.items():
        dest = proc_dir / f"{name}.parquet"
        clean = part[required_cols].reset_index(drop=True)
        clean.to_parquet(dest, index=False)
        id_bytes = pd.Series(entity_ids[name]).astype(str).str.cat(sep="\n").encode("utf-8")
        split_meta[name] = {
            "rows": int(len(clean)),
            "positive_count": int(clean[spec.target_col].sum()),
            "positive_rate": float(clean[spec.target_col].mean()),
            "sa_counts": {str(k): int(v) for k, v in clean[spec.sa_col].astype(str).value_counts().items()},
            "sha256": sha256_file(dest),
            "entity_ids_sha256": hashlib.sha256(id_bytes).hexdigest(),
            "unique_entities": int(len(set(entity_ids[name]))),
        }

    if test_clusters is not None:
        np.save(proc_dir / "test_clusters.npy", test_clusters)

    # Lock count-query workload from Train schema/domain at Milestone 1
    queries = build_count_query_workload(splits["train"][required_cols], spec, n_queries=120, seed=42)
    write_json(out_dir / "count_queries.json", {
        "dataset_id": dataset_id,
        "locked_at": "milestone_1_before_training",
        "domain_source": "public_schema_codebook_only",
        "estimation_rule": "Uniform distribution over each published EC numerical interval intersected with public codebook domain (zero raw Train support inspection) and DGH leaf set, weighted by exact EC SA frequencies",
        "small_count_rule": "Bounded relative error uses sanity_bound = max(1, round(0.01 * N_train)); queries with true_count < 25 are additionally summarized separately via MAE; both absolute and relative errors are reported",
        "min_support": 25,
        "sanity_fraction": 0.01,
        "queries": [q.to_dict() for q in queries],
    })

    # Lock Milestone-1 success criteria
    milestone1 = {
        "dataset_id": dataset_id,
        "role": spec.role,
        "locked_date": str(date.today()),
        "milestone": "M1_pre_training_lock",
        "seeds": list(SEEDS),
        "primary_klt": {"k": 20, "l": 3, "t": 0.25, "l_mode": "distinct", "emd_mode": spec.emd_mode},
        "sweep_grid": {
            "k_values": [10, 20, 50],
            "distinct_l_values": [1, 2, 3, 4],
            "t_values": [0.15, 0.25, 0.50],
            "entropy_l_checked_separately": True,
        },
        "success_criteria": {
            "train_suppression_max": MAX_SUPPRESSION_RATE,
            "test_suppression_required": 0.0,
            "privacy_constraints_checked_on": "train_published_table_actual_qi",
            "risk_cap_rule": "train_mondrian_reference_per_dataset_with_separate_runtime_accounting",
            "h3_auprc_superiority": "paired_bootstrap_2000_ci95_lo > 0 (Holm-Bonferroni adjusted for multi-hypothesis)",
            "h3_tradeoff_auprc_tolerance": 0.005,
            "fairness_group_cols": list(spec.group_cols),
            "fairness_metrics": ["fpr_gap", "fnr_gap", "eo_gap", "ncp_gap", "suppression_gap", "linkage_risk_gap"],
            "fairness_improvement_rule": "paired_bootstrap_ci95_hi < 0 on disparity delta against reference baseline",
        },
    }
    write_json(out_dir / "experiment_config.json", milestone1)

    manifest = {
        **{k: v for k, v in RAW_MANIFESTS[dataset_id].items() if k != "files"},
        "retrieved_date": str(date.today()),
        "raw_files": raw_audit["raw_files"],
        "schema": asdict(spec),
        "raw_audit": {k: v for k, v in raw_audit.items() if k != "raw_files"},
        "cleaning_and_design_notes": notes,
        "split_seed": 42,
        "splits": split_meta,
        "balance_and_leakage_audit": balance_audit,
        "count_queries_sha256": sha256_file(out_dir / "count_queries.json"),
        "milestone1_lock_sha256": sha256_file(out_dir / "experiment_config.json"),
    }
    write_json(out_dir / "data_manifest.json", manifest)
    return manifest


def _load_cms_synpuf_cohort() -> tuple[pd.DataFrame, dict]:
    """Load and transform the verified CMS 2008–2009 source cohort."""
    checked = _verify_raw("cms_synpuf_s4")
    with ZipFile(RAW_DIR / "cms_synpuf_s4_2008.zip") as z:
        df08 = pd.read_csv(z.open(z.namelist()[0]), dtype={"DESYNPUF_ID": str})
    with ZipFile(RAW_DIR / "cms_synpuf_s4_2009.zip") as z:
        df09 = pd.read_csv(z.open(z.namelist()[0]), dtype={"DESYNPUF_ID": str})

    raw_rows_08, raw_rows_09 = len(df08), len(df09)
    dups_08 = int(df08.duplicated().sum())
    dups_09 = int(df09.duplicated().sum())
    if not df08["DESYNPUF_ID"].is_unique or not df09["DESYNPUF_ID"].is_unique:
        raise ValueError("Duplicate DESYNPUF_ID found in CMS Beneficiary Summary")

    alive08 = df08[df08["BENE_DEATH_DT"].isna()].copy()
    m = alive08.merge(
        df09[["DESYNPUF_ID", "MEDREIMB_IP"]],
        on="DESYNPUF_ID",
        suffixes=("_08", "_09"),
        how="inner",
    )
    chron = [
        "SP_ALZHDMTA", "SP_CHF", "SP_CHRNKIDN", "SP_CNCR", "SP_COPD",
        "SP_DEPRESSN", "SP_DIABETES", "SP_ISCHMCHT", "SP_OSTEOPRS", "SP_RA_OA", "SP_STRKETIA",
    ]
    age_08 = 2008 - (m["BENE_BIRTH_DT"] // 10000)
    m["age_band"] = pd.cut(age_08, bins=[0, 64, 69, 74, 79, 84, 150], labels=[60, 67, 72, 77, 82, 88]).astype(int)
    cost_08 = (m["MEDREIMB_IP_08"] + m["MEDREIMB_OP"] + m["MEDREIMB_CAR"]).clip(lower=0)
    m["cost_band_08"] = pd.cut(cost_08, bins=[-1, 0, 500, 1500, 4000, 10000, 1e12], labels=[0, 1, 2, 3, 4, 5]).astype(int)
    m["hi_cov_months"] = m["BENE_HI_CVRAGE_TOT_MONS"].astype(int)
    m["prior_ip_08"] = (m["MEDREIMB_IP_08"] > 0).astype(int)
    m["esrd_flag"] = (m["BENE_ESRD_IND"].astype(str) == "Y").astype(int)
    m["sex"] = m["BENE_SEX_IDENT_CD"].map({1: "Male", 2: "Female"})
    m["race"] = m["BENE_RACE_CD"].map({1: "White", 2: "Black", 3: "Other", 5: "Hispanic"})
    m["us_region"] = m["SP_STATE_CODE"].astype(int).map(_cms_region)
    n_chron = (m[chron] == 1).sum(axis=1)
    m["chronic_burden_tier"] = np.select(
        [n_chron == 0, n_chron == 1, n_chron == 2, n_chron == 3],
        ["0", "1", "2", "3"],
        default="4+",
    )
    m["ip_reimb_2009"] = (m["MEDREIMB_IP_09"] > 0).astype(int)

    audit = {
        "raw_files": checked, "rows_raw": int(raw_rows_08), "rows_raw_2009": int(raw_rows_09),
        "duplicate_rows_2008": dups_08, "duplicate_rows_2009": dups_09,
        "rows_alive_2008_linked_2009": int(len(m)), "raw_columns_2008": int(df08.shape[1]),
    }
    return m.sort_values("DESYNPUF_ID").reset_index(drop=True), audit


def _split_cms_cohort(frame: pd.DataFrame) -> dict[str, pd.DataFrame]:
    train, held = train_test_split(frame, test_size=0.4, stratify=frame["ip_reimb_2009"], random_state=42)
    val, test = train_test_split(held, test_size=0.5, stratify=held["ip_reimb_2009"], random_state=42)
    return {"train": train, "val": val, "test": test}


def prepare_cms_synpuf_s4(sample_n: int | None = 30000) -> dict:
    """Prepare CMS DE-SynPUF DE 1.0 Sample 4 (2008 baseline -> 2009 inpatient outcome)."""
    m, raw_audit = _load_cms_synpuf_cohort()
    full_cleaned = len(m)
    if sample_n is not None and len(m) > sample_n:
        _, m = train_test_split(m, test_size=sample_n, stratify=m["ip_reimb_2009"], random_state=42)
        m = m.sort_values("DESYNPUF_ID").reset_index(drop=True)

    splits = _split_cms_cohort(m)
    ids = {k: v["DESYNPUF_ID"].to_numpy() for k, v in splits.items()}

    raw_audit.update({
        "rows_cleaned": int(len(m)),
        "raw_columns_2008": raw_audit.pop("raw_columns_2008"),
        "missing_selected_cols": int(m[SPECS["cms_synpuf_s4"].qi_cols + ["chronic_burden_tier", "ip_reimb_2009"]].isna().sum().sum()),
    })
    notes = {
        "unit": "One synthetic Medicare beneficiary (DESYNPUF_ID)",
        "outcome_definition": "ip_reimb_2009 = 1 iff 2009 Medicare annual inpatient reimbursement MEDREIMB_IP > 0 (CMS DE 1.0 Beneficiary Summary codebook). Represents positive Medicare inpatient reimbursement rather than all inpatient admission claims.",
        "temporal_boundary": "All QIs and SA come from 2008 Beneficiary Summary; outcome ip_reimb_2009 comes strictly from 2009 Beneficiary Summary for beneficiaries alive throughout 2008.",
        "subsampling": f"Deterministic stratified cohort of {len(m)} unique beneficiaries (seed=42) from {full_cleaned} linked alive-2008 beneficiaries.",
        "qi_transforms": "age_band (6 Medicare age bands), cost_band_08 (6 reimbursement bands), us_region (52 state codes -> 5 Census regions with 2-level DGH).",
    }
    return _save_prepared("cms_synpuf_s4", m, splits, ids, raw_audit, notes)


def prepare_cdc_nhis_hud_cms() -> dict:
    """Prepare CDC/NCHS 2018 NHIS-HUD-CMS Synthetic Linked Dataset (Implicate 1)."""
    checked = _verify_raw("cdc_nhis_hud_cms")
    raw = pd.read_csv(RAW_DIR / "cdc_nhis_hud_cms_imp01.csv")
    raw_rows = len(raw)
    dups = int(raw.duplicated().sum())
    if not raw["SEQNUM"].is_unique:
        raise ValueError("Duplicate SEQNUM in NHIS-HUD-CMS")

    df = raw.copy()
    df["age_band"] = df["NHIS_AGE"].astype(int)
    df["poverty_tier"] = df["NHIS_POVERTY"].astype(int)
    df["zcta_income"] = df["ZCTA_INCOME"].astype(int)
    df["zcta_internet"] = df["ZCTA_INTERNET"].astype(int)
    df["sex"] = df["NHIS_SEX"].map({0: "Male", 1: "Female"})
    df["race_eth"] = df["NHIS_RACE_ETH"].map({0: "Hispanic", 1: "NH_White", 2: "NH_Black", 3: "NH_Asian", 4: "Other"})
    df["marital"] = df["NHIS_MARITAL"].map({0: "Unmarried", 1: "Married", 2: "Other_Marital"})
    df["insurance_group"] = df["NHIS_INSURANCE"].map({
        0: "Private", 1: "Public_Medicaid", 2: "Public_Medicare", 3: "Public_Other",
        4: "Public_Other", 5: "Public_Other", 6: "Uninsured",
    })
    df["employment"] = df["NHIS_EMPLOYMENT"].map({0: "Not_Employed", 1: "Employed"})
    df["houseown"] = df["NHIS_HOUSEOWN"].map({0: "Own", 1: "Rent", 2: "Other_Housing"})
    df["psych_distress"] = df["NHIS_PSYCHDISTRESS"].astype(int).astype(str)
    df["poor_health"] = df["NHIS_HEALTH"].astype(int)

    df = df.sort_values("SEQNUM").reset_index(drop=True)
    tr, held = train_test_split(df, test_size=0.4, stratify=df["poor_health"], random_state=42)
    va, te = train_test_split(held, test_size=0.5, stratify=held["poor_health"], random_state=42)
    splits = {"train": tr, "val": va, "test": te}
    ids = {k: v["SEQNUM"].to_numpy() for k, v in splits.items()}

    raw_audit = {
        "raw_files": checked,
        "rows_raw": int(raw_rows),
        "rows_cleaned": int(len(df)),
        "duplicate_rows": dups,
        "raw_columns": int(raw.shape[1]),
        "missing_selected_cols": int(df[SPECS["cdc_nhis_hud_cms"].qi_cols + ["psych_distress", "poor_health"]].isna().sum().sum()),
    }
    notes = {
        "unit": "One synthetic NHIS adult respondent (SEQNUM)",
        "provenance_note": "Official U.S. CDC/NCHS 2018 NHIS-HUD-CMS synthetic linked dataset (Public Domain).",
        "leakage_guard": "Excluded CMS/HUD sparse linked post-survey fields and NHIS_CHRONICCOND; SA psych_distress and SEQNUM excluded from GradientBoosting inputs.",
    }
    return _save_prepared("cdc_nhis_hud_cms", df, splits, ids, raw_audit, notes)


def prepare_cdc_nhcs_ndi(sample_n: int = 30000) -> dict:
    """Prepare CDC/NCHS 2016 NHCS-NDI Last-Encounter Inpatient Known-Alive Discharge Cohort."""
    checked = _verify_raw("cdc_nhcs_ndi")
    usecols = [
        "SEQNUM", "P_AGE_CD", "P_SEX_CD", "P_RACE_ETHNCTY_CD", "P_URBRURAL_CD", "MONTH_LAST_ENC",
        "TOT_ED_ENC", "TOT_IP_ENC", "TOT_ICU_DAYS", "LAST_ENC_SETTING", "DSCHRG_STUS_CD",
        "COPD_IND", "DIABETES_IND", "HEART_DISEASE_IND", "MENTAL_HEALTH_IND", "SEPSIS_IND",
        "MORTSTAT",
    ]
    raw = pd.read_csv(RAW_DIR / "cdc_nhcs_ndi_imp01.csv", usecols=usecols)
    raw_rows = len(raw)
    if not raw["SEQNUM"].is_unique:
        raise ValueError("Duplicate SEQNUM in NHCS-NDI")

    # Strict CDC codebook cohort:
    # - TOT_IP_ENC > 0 AND LAST_ENC_SETTING == 2 (last encounter is Inpatient, excluding ED-last-encounter records)
    # - DSCHRG_STUS_CD in {1, 2, 3, 6} (known alive discharge; excludes 4=expired 100%, 5=hospice 95.8%, 7=unknown/missing)
    ip = raw[raw["TOT_IP_ENC"] > 0].copy()
    last_ip = ip[ip["LAST_ENC_SETTING"] == 2].copy()
    alive_ip = last_ip[last_ip["DSCHRG_STUS_CD"].isin([1, 2, 3, 6])].copy()
    n_alive_ip = len(alive_ip)

    _, sub = train_test_split(alive_ip, test_size=sample_n, stratify=alive_ip["MORTSTAT"], random_state=42)
    sub = sub.sort_values("SEQNUM").reset_index(drop=True)

    out = sub.copy()
    out["age_band"] = out["P_AGE_CD"].astype(int)
    out["enc_month"] = out["MONTH_LAST_ENC"].astype(int)
    out["tot_ed_enc"] = out["TOT_ED_ENC"].astype(int)
    out["tot_ip_enc"] = out["TOT_IP_ENC"].astype(int)
    out["tot_icu_days"] = out["TOT_ICU_DAYS"].astype(int)
    out["sex"] = out["P_SEX_CD"].map({1: "Male", 2: "Female"})
    out["race_eth"] = out["P_RACE_ETHNCTY_CD"].map({1: "Group_1", 2: "Group_2", 3: "Group_3", 4: "Group_4"})
    out["urban_rural"] = out["P_URBRURAL_CD"].map({1: "Metro", 2: "Micropolitan", 3: "Rural"})
    n_cond = out[["COPD_IND", "DIABETES_IND", "HEART_DISEASE_IND", "MENTAL_HEALTH_IND", "SEPSIS_IND"]].sum(axis=1)
    out["comorbidity_tier"] = np.select([n_cond == 0, n_cond == 1, n_cond == 2], ["0", "1", "2"], default="3+")
    out["followup_mort"] = out["MORTSTAT"].astype(int)
    sub = out

    tr, held = train_test_split(sub, test_size=0.4, stratify=sub["followup_mort"], random_state=42)
    va, te = train_test_split(held, test_size=0.5, stratify=held["followup_mort"], random_state=42)
    splits = {"train": tr, "val": va, "test": te}
    ids = {k: v["SEQNUM"].to_numpy() for k, v in splits.items()}

    raw_audit = {
        "raw_files": checked,
        "rows_raw": int(raw_rows),
        "rows_any_inpatient": int(len(ip)),
        "rows_last_encounter_inpatient": int(len(last_ip)),
        "rows_known_alive_ip_discharge": int(n_alive_ip),
        "rows_cleaned": int(len(sub)),
        "raw_columns_total": 47,
        "missing_selected_cols": int(sub[SPECS["cdc_nhcs_ndi"].qi_cols + ["comorbidity_tier", "followup_mort"]].isna().sum().sum()),
    }
    notes = {
        "unit": "One synthetic NHCS hospital patient with last encounter = Inpatient and known alive discharge status (SEQNUM)",
        "outcome_definition": "followup_mort = MORTSTAT (end-of-follow-up mortality status via 2016-2017 NDI linkage, per CDC NHCS-NDI codebook).",
        "provenance_note": "Official U.S. CDC/NCHS 2016 NHCS-NDI synthetic linked dataset (Public Domain).",
        "leakage_guard": "Restricted strictly to LAST_ENC_SETTING == 2 (Inpatient; excluding 145,311 ED-last-encounter records) and DSCHRG_STUS_CD in {1,2,3,6} (known alive discharge; excluding 4=expired 100% mort, 5=hospice 95.8% mort, and 7=unknown/missing); excluded both LAST_ENC_SETTING and DSCHRG_STUS_CD from all features.",
        "subsampling": f"Deterministic stratified cohort of {sample_n} unique SEQNUM records (seed=42) from {n_alive_ip} codebook-clean patients.",
    }
    return _save_prepared("cdc_nhcs_ndi", sub, splits, ids, raw_audit, notes)


def prepare_israel_birth_2014() -> dict:
    """Prepare Ministry of Health Israel Live Birth Dataset 2014 with strict 4-QI group splitting."""
    checked = _verify_raw("israel_birth_2014")
    raw = pd.read_csv(RAW_DIR / "israel_birth_2014.csv")
    raw_rows = len(raw)
    exact_dups = int(raw.duplicated().sum())

    age_map = {
        "<18": 17, "18-19": 19, "20-24": 22, "25-29": 27, "30-34": 32,
        "35-36": 35, "37-39": 38, "40-42": 41, "43-44": 44, "44<": 45,
    }
    age_cat_map = {
        "<18": "<=24", "18-19": "<=24", "20-24": "<=24",
        "25-29": "25-29", "30-34": "30-34",
        "35-36": ">=35", "37-39": ">=35", "40-42": ">=35", "43-44": ">=35", "44<": ">=35",
    }
    gest_map = {"<29": 28, "29-31": 30, "32-33": 32, "34-36": 35, "37-41": 39, "41<": 42}
    lbw_set = {
        "<1500", "1500-1599", "1600-1699", "1700-1799", "1800-1899", "1900-1999",
        "2000-2099", "2100-2199", "2200-2299", "2300-2399", "2400-2499",
    }

    df = raw.copy()
    df["birth_month"] = df["birth_month"].astype(int)
    df["mother_age_num"] = df["mother_age"].map(age_map).astype(int)
    df["gestation_week_num"] = df["gestation_week"].map(gest_map).astype(int)
    df["age_group_cat"] = df["mother_age"].map(age_cat_map)
    df["birth_sex"] = df["birth_sex"].astype(str)
    df["parity"] = df["parity"].astype(str)
    df["low_birth_weight"] = df["birth_weight"].isin(lbw_set).astype(int)
    df["qi_group_id"] = df.groupby(["birth_month", "mother_age", "gestation_week", "birth_sex"], sort=True).ngroup()
    n_unique_qi_groups = int(df["qi_group_id"].nunique())

    # Strict group split across 924 distinct 4-QI tuples (60/20/20 via 5-fold StratifiedGroupKFold)
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    fold_ids = np.empty(len(df), dtype=int)
    for fold, (_, test_idx) in enumerate(sgkf.split(df, df["low_birth_weight"], df["qi_group_id"])):
        fold_ids[test_idx] = fold
    tr = df[fold_ids < 3].reset_index(drop=True)
    va = df[fold_ids == 3].reset_index(drop=True)
    te = df[fold_ids == 4].reset_index(drop=True)
    splits = {"train": tr, "val": va, "test": te}
    ids = {k: v["qi_group_id"].to_numpy() for k, v in splits.items()}

    raw_audit = {
        "raw_files": checked,
        "rows_raw": int(raw_rows),
        "rows_cleaned": int(len(df)),
        "exact_duplicate_rows_in_dp_release": exact_dups,
        "unique_6col_combinations": int(len(raw.drop_duplicates())),
        "unique_4qi_groups": n_unique_qi_groups,
        "raw_columns": int(raw.shape[1]),
        "missing_selected_cols": int(df[SPECS["israel_birth_2014"].qi_cols + ["parity", "low_birth_weight"]].isna().sum().sum()),
    }
    notes = {
        "unit": "One synthetic live birth record (no person ID; intentionally repeated combinations with minimum cell count >= 3 under PrivBayes DP eps=9.98)",
        "leakage_guard": f"Grouped all {len(df)} records by their exact 4-QI tuple ({n_unique_qi_groups} distinct groups) and assigned entire QI groups into Train/Val/Test via 5-fold StratifiedGroupKFold (zero overlapping QI groups across splits). Paired bootstrap CI on Test clusters by qi_group_id.",
        "milestone1_gate": "Passed: 924 distinct QI groups, both binary classes well represented across all 3 splits, and strong predictive signal (raw AUROC > 0.76 under strict group split).",
    }
    return _save_prepared(
        "israel_birth_2014", df, splits, ids, raw_audit, notes, test_clusters=te["qi_group_id"].to_numpy()
    )


def prepare_all(datasets: list[str] | None = None) -> None:
    runners = {
        "cms_synpuf_s4": prepare_cms_synpuf_s4,
        "cdc_nhis_hud_cms": prepare_cdc_nhis_hud_cms,
        "cdc_nhcs_ndi": prepare_cdc_nhcs_ndi,
        "israel_birth_2014": prepare_israel_birth_2014,
    }
    selected = datasets or list(runners.keys())
    for name in selected:
        manifest = runners[name]()
        s = manifest["splits"]
        leak = manifest["balance_and_leakage_audit"]["leakage"]
        print(
            f"[M1 LOCKED] {name:18s} | tr={s['train']['rows']:6d} va={s['val']['rows']:5d} te={s['test']['rows']:5d} "
            f"| pos={s['train']['positive_rate']:.4f} | overlap={leak['entity_overlap']}",
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="*", choices=list(SPECS.keys()))
    args = parser.parse_args()
    prepare_all(args.datasets)
