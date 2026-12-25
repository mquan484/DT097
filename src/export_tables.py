"""Aggregate cross-dataset results into clean CSV summary tables."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

if __package__ in (None, ""):
    _repo_root = str(Path(__file__).resolve().parents[1])
    if _repo_root not in sys.path:
        sys.path.insert(0, _repo_root)

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

from src.anonymizers.registry import DISPLAY_NAMES
from src.config import ROOT_DIR
from src.datasets import RESULTS_DIR
from src.run_experiments import SEEDS, _load_verified_dataset

DATASET_LABELS = {
    "cms_synpuf_s4": "CMS DE-SynPUF S4",
    "cdc_nhis_hud_cms": "CDC 2018 NHIS-HUD-CMS",
    "cdc_nhcs_ndi": "CDC 2016 NHCS-NDI",
    "israel_birth_2014": "Israel Live Birth 2014",
}

ABLATION_LABELS = {
    "FUM_FULL": "SafeAnonymity - Day du",
    "FUM_ALT_STRATEGY": "Doi chien luoc coalesce sang direct",
    "FUM_NO_QI_SIGNAL": "Bo trong so tin hieu QI (OOF)",
    "FUM_NO_RISK_PENALTY": "Bo he so phat rui ro suy dien SA",
    "FUM_NO_RISK_CAP": "Bo tran gioi han rui ro toan bang",
    "FUM_ALT_LABEL": "Giam trong so thong tin nhan",
}


def compare_israel_profile_weights() -> None:
    dataset = "israel_birth_2014"
    dataset_dir = RESULTS_DIR / dataset
    spec, frames, _, _, _ = _load_verified_dataset(dataset)
    test = frames["test"]
    target = test[spec.target_col].to_numpy(dtype=int)
    profile_columns = [*spec.qi_cols, spec.sa_col, spec.target_col]
    multiplicity = test.groupby(profile_columns, dropna=False)[spec.target_col].transform("size")
    profile_weights = 1.0 / multiplicity.to_numpy()
    locks = json.loads((dataset_dir / "val_thresholds_external.json").read_text(encoding="utf-8"))
    runs = pd.read_csv(dataset_dir / "external" / "runs.csv")
    rows = []
    for method in ("RAW", "B01", "FUM"):
        cases = runs[(runs["method_id"] == method) & (runs["status"] == "ok")].sort_values("seed")
        if set(cases["seed"]) != set(SEEDS) or len(cases) != len(SEEDS):
            raise ValueError(f"Missing a Test prediction seed for {dataset}/{method}")
        predictions = []
        for case in cases.itertuples():
            filename = f"{method}_{int(case.k)}_{int(case.l)}_{case.t:.2f}_{case.l_mode}_{int(case.seed)}.npz"
            with np.load(dataset_dir / "external" / "cases" / filename, allow_pickle=False) as data:
                np.testing.assert_array_equal(data["y"], target)
                predictions.append(data["p_test"])
        probability = np.mean(predictions, axis=0)
        threshold = locks["ensemble_thresholds"][method]["tau_star"]
        for weighting, weights in (("published_frequency", None), ("equal_analysis_profile", profile_weights)):
            rows.append({
                "method": DISPLAY_NAMES[method],
                "weighting": weighting,
                "test_rows": len(test),
                "total_weight": float(len(test) if weights is None else weights.sum()),
                "auprc": average_precision_score(target, probability, sample_weight=weights),
                "auroc": roc_auc_score(target, probability, sample_weight=weights),
                "macro_f1": f1_score(target, probability >= threshold, average="macro", sample_weight=weights),
            })
    pd.DataFrame(rows).to_csv(dataset_dir / "profile_weight_sensitivity.csv", index=False)


def export_classifier_summary(datasets: list[str]) -> Optional[pd.DataFrame]:
    clf_frames = []
    for ds in datasets:
        p = RESULTS_DIR / ds / "classifier_check.csv"
        if p.is_file():
            clf_frames.append(pd.read_csv(p))
    if not clf_frames:
        return None
    clf_all = pd.concat(clf_frames, ignore_index=True)
    clf_all = clf_all[clf_all["method_id"] != "RAW"].copy()
    clf_all["dataset_label"] = clf_all["dataset"].map(lambda d: DATASET_LABELS.get(d, d))
    clean_summary = pd.DataFrame({
        "dataset": clf_all["dataset_label"],
        "classifier": clf_all["classifier"],
        "eligible_rank": clf_all["eligible_rank"].apply(lambda v: int(v) if pd.notna(v) else None),
        "method": clf_all["method"],
        "auprc": clf_all["auprc"].round(4),
        "auroc": clf_all["auroc"].round(4),
        "macro_f1": clf_all["macro_f1"].round(4),
        "ap_std_seeds": clf_all["ap_std_seeds"].round(4),
        "train_seconds_mean": clf_all["train_seconds_mean"].round(2),
        "passes_risk_gate": clf_all["passes_risk_gate"],
    })
    clean_summary.to_csv(RESULTS_DIR / "classifier_check_summary.csv", index=False)
    return clf_all


def export_formatted_tables(datasets: list[str], tables_dir: Path, clf_all: Optional[pd.DataFrame]) -> None:
    tables_dir.mkdir(parents=True, exist_ok=True)

    anon_ids = [mid for mid in DISPLAY_NAMES if mid != "RAW"]

    # 1. Main CMS results table (5 anonymization methods)
    cms_df = pd.read_csv(RESULTS_DIR / "cms_synpuf_s4" / "summary.csv")
    cms_df = cms_df[cms_df["method_id"].isin(anon_ids)].copy()
    cms_out = pd.DataFrame({
        "Hang": cms_df["eligible_rank"].apply(lambda v: f"#{int(v)}" if pd.notna(v) else "—"),
        "Thuat_toan": cms_df["method_id"].map(DISPLAY_NAMES),
        "AUPRC": cms_df["ap"].round(4),
        "AUROC": cms_df["auc"].round(4),
        "Macro_F1": cms_df["macro_f1"].round(4),
        "Do_lech_chuan_3_seed": cms_df["ap_std_seeds"].round(4),
        "NCP": cms_df["ncp"].round(4),
        "CQ_MAE": cms_df["cq_mae"].round(1),
        "Rui_ro_lien_ket": cms_df["linkage"].round(6),
        "Rui_ro_cuc_dai": cms_df["prosecutor_max_risk"].round(6),
        "Suy_dien_SA": cms_df["inference"].round(4),
        "Suppression_Train_pct": (cms_df["train_suppression_max"] * 100).round(2),
        "Thoi_gian_s": cms_df["total_runtime"].round(2),
        "Dat_nguong_rui_ro": cms_df["passes_risk_gate"].map({True: "Đạt", False: "Không đạt"}),
    })
    cms_out.to_csv(tables_dir / "1_ket_qua_cms.csv", index=False, encoding="utf-8-sig")

    # 2. Cross-dataset summary table (4 datasets x 5 methods)
    all_rows = []
    for ds in datasets:
        df = pd.read_csv(RESULTS_DIR / ds / "summary.csv")
        df = df[df["method_id"].isin(anon_ids)]
        for _, r in df.iterrows():
            all_rows.append({
                "Bo_du_lieu": DATASET_LABELS.get(ds, ds),
                "Hang": f"#{int(r['eligible_rank'])}" if pd.notna(r["eligible_rank"]) else "—",
                "Thuat_toan": DISPLAY_NAMES[r["method_id"]],
                "AUPRC": round(float(r["ap"]), 4),
                "AUROC": round(float(r["auc"]), 4),
                "Macro_F1": round(float(r["macro_f1"]), 4),
                "NCP": round(float(r["ncp"]), 4),
                "CQ_MAE": round(float(r["cq_mae"]), 1),
                "Rui_ro_lien_ket": round(float(r["linkage"]), 6),
                "Rui_ro_cuc_dai": round(float(r["prosecutor_max_risk"]), 6),
                "Suy_dien_SA": round(float(r["inference"]), 4),
                "Suppression_Train_pct": round(float(r["train_suppression_max"]) * 100, 2),
                "Thoi_gian_s": round(float(r["total_runtime"]), 2),
                "Max_EO_Gap": round(float(r["max_eo_gap"]), 4),
                "Dat_nguong_rui_ro": "Đạt" if bool(r["passes_risk_gate"]) else "Không đạt",
            })
    pd.DataFrame(all_rows).to_csv(tables_dir / "2_tong_hop_4_bo_du_lieu.csv", index=False, encoding="utf-8-sig")

    # 3. Parameter sweep table (k, l, t, entropy-l) on CMS
    sw = pd.read_csv(RESULTS_DIR / "cms_synpuf_s4" / "sweep" / "runs.csv")
    sw_ok = sw[(sw["status"] == "ok") & (sw["method_id"].isin(DISPLAY_NAMES))]
    sw_agg = sw_ok.groupby(["k", "l", "l_mode", "t", "method_id"]).agg(
        AUPRC=("test_ap", "mean"),
        Macro_F1=("test_macro_f1", "mean"),
        NCP=("ncp", "mean"),
        CQ_MAE=("cq_mae", "mean"),
        Rui_ro_lien_ket=("expected_linkage_acc", "mean"),
        Rui_ro_cuc_dai=("prosecutor_max_risk", "mean"),
        Suy_dien_SA=("attr_inf_acc", "mean"),
        Thoi_gian_s=("anonymize_seconds", "mean"),
    ).reset_index()
    sw_agg["Thuat_toan"] = sw_agg["method_id"].map(DISPLAY_NAMES)
    sw_agg = sw_agg[[
        "k", "l", "l_mode", "t", "Thuat_toan",
        "AUPRC", "Macro_F1", "NCP", "CQ_MAE",
        "Rui_ro_lien_ket", "Rui_ro_cuc_dai", "Suy_dien_SA", "Thoi_gian_s",
    ]]
    for col in ("AUPRC", "Macro_F1", "NCP", "Suy_dien_SA"):
        sw_agg[col] = sw_agg[col].round(4)
    for col in ("Rui_ro_lien_ket", "Rui_ro_cuc_dai"):
        sw_agg[col] = sw_agg[col].round(6)
    sw_agg["CQ_MAE"] = sw_agg["CQ_MAE"].round(1)
    sw_agg["Thoi_gian_s"] = sw_agg["Thoi_gian_s"].round(2)
    sw_agg.to_csv(tables_dir / "3_quet_tham_so_klt_cms.csv", index=False, encoding="utf-8-sig")

    # 4. Ablation study table on CMS
    ab = pd.read_csv(RESULTS_DIR / "cms_synpuf_s4" / "ablation" / "runs.csv")
    ab_ok = ab[ab["status"] == "ok"]
    ab_agg = ab_ok.groupby("method_id").agg(
        AUPRC=("test_ap", "mean"),
        Macro_F1=("test_macro_f1", "mean"),
        NCP=("ncp", "mean"),
        CQ_MAE=("cq_mae", "mean"),
        Rui_ro_lien_ket=("expected_linkage_acc", "mean"),
        Rui_ro_cuc_dai=("prosecutor_max_risk", "mean"),
        Suy_dien_SA=("attr_inf_acc", "mean"),
        Thoi_gian_s=("anonymize_seconds", "mean"),
    ).reset_index()
    ab_agg["Bien_the"] = ab_agg["method_id"].map(lambda m: ABLATION_LABELS.get(m, m))
    ab_agg = ab_agg[[
        "Bien_the", "AUPRC", "Macro_F1", "NCP", "CQ_MAE",
        "Rui_ro_lien_ket", "Rui_ro_cuc_dai", "Suy_dien_SA", "Thoi_gian_s",
    ]]
    for col in ("AUPRC", "Macro_F1", "NCP", "Suy_dien_SA"):
        ab_agg[col] = ab_agg[col].round(4)
    for col in ("Rui_ro_lien_ket", "Rui_ro_cuc_dai"):
        ab_agg[col] = ab_agg[col].round(6)
    ab_agg["CQ_MAE"] = ab_agg["CQ_MAE"].round(1)
    ab_agg["Thoi_gian_s"] = ab_agg["Thoi_gian_s"].round(2)
    ab_agg.to_csv(tables_dir / "4_ablation_cms.csv", index=False, encoding="utf-8-sig")

    # 5. ANJANA v1.0.0 replication summary table
    rep_path = ROOT_DIR / "results" / "replication" / "anjana" / "replication.json"
    if rep_path.is_file():
        rep = json.loads(rep_path.read_text(encoding="utf-8"))
        rep_rows = []
        labels = {
            "table_5": "Tái lập k-anonymity ANJANA (k=2)",
            "table_6": "Tái lập l-diversity ANJANA (k=2, distinct l=2)",
            "t_closeness_extension": "Mở rộng t-closeness (k=2, l=2, t=0,50)",
        }
        for key, label in labels.items():
            r = rep["results"][key]
            rep_rows.append({
                "Thi_nghiem": label,
                "So_dong": r["rows"],
                "Khop_bai_goc": "Trùng khớp bài gốc" if r["exact_paper_match"] is True else "Mở rộng",
                "min_k": r["min_k"],
                "min_distinct_l": r["min_distinct_l"],
                "max_nominal_emd": round(float(r["max_nominal_emd"]), 4),
                "So_nhom_EC": r["equivalence_classes"],
                "Rui_ro_lien_ket": round(float(r["expected_uniform_linkage"]), 4),
                "Suppression_pct": round(float(r["row_suppression"]) * 100, 2),
                "Thoi_gian_s": round(float(r["seconds"]), 4),
            })
        pd.DataFrame(rep_rows).to_csv(tables_dir / "5_tai_lap_anjana.csv", index=False, encoding="utf-8-sig")

    # 6. Multi-classifier comparison table (GradientBoosting, RandomForest, LogisticRegression)
    if clf_all is not None:
        clf_table = pd.DataFrame({
            "Bo_du_lieu": clf_all["dataset_label"],
            "Bo_phan_loai": clf_all["classifier"],
            "Hang": clf_all["eligible_rank"].apply(lambda v: f"#{int(v)}" if pd.notna(v) else "—"),
            "Thuat_toan": clf_all["method"],
            "AUPRC": clf_all["auprc"].round(4),
            "AUROC": clf_all["auroc"].round(4),
            "Macro_F1": clf_all["macro_f1"].round(4),
            "Do_lech_chuan_3_seed": clf_all["ap_std_seeds"].round(4),
            "Thoi_gian_train_s": clf_all["train_seconds_mean"].round(2),
            "Dat_nguong_rui_ro": clf_all["passes_risk_gate"].map({True: "Đạt", False: "Không đạt"}),
        })
        clf_table.to_csv(tables_dir / "6_kiem_chung_da_mo_hinh.csv", index=False, encoding="utf-8-sig")

    # 7. Confusion matrix summary (3-seed ensemble at validation-locked threshold tau*)
    cm_rows = []
    for ds in datasets:
        ds_dir = RESULTS_DIR / ds
        phase = "main" if ds == "cms_synpuf_s4" else "external"
        locks = json.loads((ds_dir / f"val_thresholds_{phase}.json").read_text(encoding="utf-8"))
        runs = pd.read_csv(ds_dir / phase / "runs.csv")
        for mid in ("B01", "B07", "B08", "B09", "FUM"):
            sub = runs[(runs["method_id"] == mid) & (runs["status"] == "ok")].sort_values("seed")
            if len(sub) != len(SEEDS):
                continue
            preds, y_true = [], None
            for case in sub.itertuples():
                fn = f"{mid}_{int(case.k)}_{int(case.l)}_{case.t:.2f}_{case.l_mode}_{int(case.seed)}.npz"
                with np.load(ds_dir / phase / "cases" / fn, allow_pickle=False) as z:
                    y_true = z["y"].astype(int)
                    preds.append(z["p_test"])
            assert y_true is not None
            p_ens = np.mean(preds, axis=0)
            tau = float(locks["ensemble_thresholds"][mid]["tau_star"])
            pred = (p_ens >= tau).astype(int)
            tp = int(((y_true == 1) & (pred == 1)).sum())
            fp = int(((y_true == 0) & (pred == 1)).sum())
            tn = int(((y_true == 0) & (pred == 0)).sum())
            fn_cnt = int(((y_true == 1) & (pred == 0)).sum())
            prec = tp / max(tp + fp, 1)
            rec = tp / max(tp + fn_cnt, 1)
            fpr = fp / max(fp + tn, 1)
            fnr = fn_cnt / max(tp + fn_cnt, 1)
            cm_rows.append({
                "Bo_du_lieu": DATASET_LABELS.get(ds, ds),
                "Thuat_toan": DISPLAY_NAMES[mid],
                "So_mau_Test": len(y_true),
                "Nguong_tau": round(tau, 4),
                "TP": tp,
                "FP": fp,
                "TN": tn,
                "FN": fn_cnt,
                "Precision": round(prec, 4),
                "Recall_TPR": round(rec, 4),
                "FPR": round(fpr, 4),
                "FNR": round(fnr, 4),
                "Macro_F1": round(float(f1_score(y_true, pred, average="macro")), 4),
            })
    pd.DataFrame(cm_rows).to_csv(tables_dir / "7_ma_tran_nham_lan.csv", index=False, encoding="utf-8-sig")

    # 8. Split balance and leakage check table across Train/Val/Test
    bal_rows = []
    for ds in datasets:
        dm = json.loads((RESULTS_DIR / ds / "data_manifest.json").read_text(encoding="utf-8"))
        bal = dm["balance_and_leakage_audit"]
        overlap = sum(int(v) for v in bal["leakage"]["entity_overlap"].values())
        forb = len(bal["leakage"]["forbidden_in_features"])
        num_smds = bal.get("numeric_smd", {})
        max_smd_val = max((abs(v["train_vs_val_smd"]) for v in num_smds.values()), default=0.0)
        max_smd_test = max((abs(v["train_vs_test_smd"]) for v in num_smds.values()), default=0.0)
        for col, info in bal["categorical_balance"].items():
            bal_rows.append({
                "Bo_du_lieu": DATASET_LABELS.get(ds, ds),
                "Bien_kiem_dinh": col,
                "Train_rows": dm["splits"]["train"]["rows"],
                "Val_rows": dm["splits"]["val"]["rows"],
                "Test_rows": dm["splits"]["test"]["rows"],
                "Trung_lap_giua_tap": overlap,
                "Cot_cam_trong_QI": forb,
                "Kiem_dinh": info["discrepancy_test"],
                "p_value": round(float(info["discrepancy_p_value"]), 4),
                "Cramers_V": round(float(info["cramers_v"]), 4),
                "Lech_ty_le_max": round(float(info["max_prop_diff"]), 4),
                "Max_SMD_Train_Val": round(float(max_smd_val), 4),
                "Max_SMD_Train_Test": round(float(max_smd_test), 4),
            })
    pd.DataFrame(bal_rows).to_csv(tables_dir / "8_kiem_dinh_can_bang_du_lieu.csv", index=False, encoding="utf-8-sig")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tables-dir", type=Path, default=None, help="Optional directory to also export formatted CSV tables.")
    args = parser.parse_args()

    datasets = ["cms_synpuf_s4", "cdc_nhis_hud_cms", "cdc_nhcs_ndi", "israel_birth_2014"]
    rows = []
    for ds in datasets:
        out_dir = RESULTS_DIR / ds
        summary_csv = out_dir / "summary.csv"
        stats_json = out_dir / "paired_statistics.json"
        if not summary_csv.is_file():
            continue
        df = pd.read_csv(summary_csv)
        stats = json.loads(stats_json.read_text(encoding="utf-8"))
        for mid in ("B01", "B07", "B08", "B09", "FUM"):
            sub = df[df["method_id"] == mid]
            if sub.empty:
                continue
            r = sub.iloc[0]
            rows.append({
                "dataset": DATASET_LABELS.get(ds, ds),
                "method": DISPLAY_NAMES[mid],
                "auprc": round(float(r["ap"]), 4),
                "auroc": round(float(r["auc"]), 4),
                "macro_f1": round(float(r["macro_f1"]), 4),
                "ncp": round(float(r["ncp"]), 4),
                "cq_mae": round(float(r["cq_mae"]), 1),
                "cq_bounded_mre": round(float(r["cq_bounded_mre"]), 4),
                "linkage": round(float(r["linkage"]), 6),
                "prosecutor_max_risk": round(float(r["prosecutor_max_risk"]), 6),
                "sa_inference": round(float(r["inference"]), 4),
                "train_suppression": round(float(r["train_suppression_max"]), 4),
                "total_runtime_s": round(float(r["total_runtime"]), 2),
                "max_eo_gap": round(float(r["max_eo_gap"]), 4),
                "passes_risk_gate": bool(r["passes_risk_gate"]),
                "best_val_ref": DISPLAY_NAMES.get(stats["best_eligible_val_baseline"], stats["best_eligible_val_baseline"]),
            })

    if not rows:
        raise RuntimeError("No completed dataset summaries found.")

    if (RESULTS_DIR / "israel_birth_2014" / "summary.csv").is_file():
        compare_israel_profile_weights()
    cross = pd.DataFrame(rows)
    cross.to_csv(RESULTS_DIR / "cross_dataset_summary.csv", index=False)
    clf_all = export_classifier_summary(datasets)
    if args.tables_dir is not None:
        export_formatted_tables(datasets, args.tables_dir, clf_all)
        print(f"SAVED {RESULTS_DIR / 'cross_dataset_summary.csv'} and tables in {args.tables_dir}")
    else:
        print(f"SAVED {RESULTS_DIR / 'cross_dataset_summary.csv'}")


if __name__ == "__main__":
    main()
