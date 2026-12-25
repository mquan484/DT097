"""Generate the seven summary figures (300 DPI) from exported CSV tables."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TABLES = ROOT / "assets" / "tables"
DEFAULT_OUT = ROOT / "assets" / "figures"

DATASETS = ["cms_synpuf_s4", "cdc_nhis_hud_cms", "cdc_nhcs_ndi", "israel_birth_2014"]
DS_LABEL = {
    "cms_synpuf_s4": "CMS DE-SynPUF S4",
    "cdc_nhis_hud_cms": "CDC NHIS-HUD-CMS",
    "cdc_nhcs_ndi": "CDC NHCS-NDI",
    "israel_birth_2014": "Israel Live Birth 2014",
}
DS_TABLE_KEY = {
    "cms_synpuf_s4": "CMS DE-SynPUF S4",
    "cdc_nhis_hud_cms": "CDC 2018 NHIS-HUD-CMS",
    "cdc_nhcs_ndi": "CDC 2016 NHCS-NDI",
    "israel_birth_2014": "Israel Live Birth 2014",
}
METHOD_ORDER = [
    "SafeAnonymity",
    "Top-Down Refinement (TDR)",
    "Mondrian",
    "InfoGain Mondrian",
    "MDAV-generic",
]
COLORS = {
    "SafeAnonymity": "#1f77b4",
    "Top-Down Refinement (TDR)": "#2ca02c",
    "Mondrian": "#ff7f0e",
    "InfoGain Mondrian": "#9467bd",
    "MDAV-generic": "#d62728",
}


def setup_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "grid.linestyle": "--",
        "legend.frameon": True,
        "legend.framealpha": 0.9,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    })


def save_fig(fig: plt.Figure, out_dir: Path, filename: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / filename
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"SAVED {path.name}", flush=True)


def plot_cms_tradeoff(tables_dir: Path, out_dir: Path) -> None:
    df = pd.read_csv(tables_dir / "1_ket_qua_cms.csv")
    df = df[df["Thuat_toan"].isin(METHOD_ORDER)].copy()
    fig, ax = plt.subplots(figsize=(8.0, 5.2))
    mondrian_sa = float(df[df["Thuat_toan"] == "Mondrian"]["Suy_dien_SA"].iloc[0])
    ax.axvline(
        mondrian_sa,
        color="#7f7f7f",
        linestyle="--",
        linewidth=1.1,
        label=f"Ngưỡng SA Inference không dùng nhãn ({mondrian_sa:.4f})",
    )

    offsets = {
        "SafeAnonymity": (8, 6),
        "Top-Down Refinement (TDR)": (8, -12),
        "Mondrian": (8, 6),
        "InfoGain Mondrian": (8, 6),
        "MDAV-generic": (8, -11),
    }
    for _, r in df.iterrows():
        m = r["Thuat_toan"]
        ax.scatter(
            r["Suy_dien_SA"],
            r["AUPRC"],
            s=78,
            color=COLORS[m],
            marker="o",
            edgecolor="black",
            linewidth=0.6,
            zorder=4,
        )
        dx, dy = offsets.get(m, (6, 6))
        ax.annotate(m, (r["Suy_dien_SA"], r["AUPRC"]), xytext=(dx, dy), textcoords="offset points", fontsize=9.2)

    ax.set_xlabel("SA Inference Accuracy")
    ax.set_ylabel("Test AUPRC")
    ax.set_title("Quan hệ giữa SA Inference Accuracy và AUPRC trên CMS DE-SynPUF S4")
    ax.set_xlim(0.36, 0.62)
    ax.set_ylim(0.14, 0.30)
    ax.legend(loc="upper right", fontsize=8.8)
    fig.tight_layout()
    save_fig(fig, out_dir, "01_danh_doi_rieng_tu_tien_ich_cms.png")


def plot_auprc_4_datasets(tables_dir: Path, out_dir: Path) -> None:
    df = pd.read_csv(tables_dir / "2_tong_hop_4_bo_du_lieu.csv")
    x = np.arange(len(DATASETS))
    w = 0.155
    fig, ax = plt.subplots(figsize=(11.2, 5.0))
    for j, m in enumerate(METHOD_ORDER):
        vals = [
            float(df[(df["Bo_du_lieu"] == DS_TABLE_KEY[ds]) & (df["Thuat_toan"] == m)]["AUPRC"].iloc[0])
            for ds in DATASETS
        ]
        pos = x + (j - (len(METHOD_ORDER) - 1) / 2) * w
        bars = ax.bar(pos, vals, width=w * 0.90, label=m, color=COLORS[m])
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.006, f"{v:.3f}", ha="center", va="bottom", fontsize=7.6, rotation=90)

    ax.set_xticks(x)
    ax.set_xticklabels([DS_LABEL[d] for d in DATASETS])
    ax.set_ylabel("Test AUPRC")
    ax.set_ylim(0, 0.54)
    ax.set_title("So sánh Test AUPRC của 5 thuật toán ẩn danh trên 4 bộ dữ liệu")
    ax.legend(ncol=3, loc="upper left", fontsize=8.8)
    fig.tight_layout()
    save_fig(fig, out_dir, "02_so_sanh_auprc_4_bo_du_lieu.png")


def plot_sensitivity_t_cms(tables_dir: Path, out_dir: Path) -> None:
    df = pd.read_csv(tables_dir / "3_quet_tham_so_klt_cms.csv")
    sub = df[(df["k"] == 20) & (df["l"] == 3) & (df["l_mode"] == "distinct")].copy()
    t_vals = [0.15, 0.25, 0.50]
    x = np.arange(len(t_vals))
    markers = {
        "SafeAnonymity": "o",
        "Top-Down Refinement (TDR)": "s",
        "Mondrian": "^",
        "InfoGain Mondrian": "D",
        "MDAV-generic": "v",
    }

    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.6))
    for m in METHOD_ORDER:
        mdf = sub[sub["Thuat_toan"] == m]
        auprc_y = [float(mdf[mdf["t"].round(2) == tv]["AUPRC"].iloc[0]) for tv in t_vals]
        sa_y = [float(mdf[mdf["t"].round(2) == tv]["Suy_dien_SA"].iloc[0]) for tv in t_vals]
        lw = 2.4 if m == "SafeAnonymity" else 1.7
        ms = 7.0 if m == "SafeAnonymity" else 5.8
        axes[0].plot(x, auprc_y, marker=markers[m], color=COLORS[m], linewidth=lw, markersize=ms, label=m)
        axes[1].plot(x, sa_y, marker=markers[m], color=COLORS[m], linewidth=lw, markersize=ms, label=m)

    axes[0].set_xticks(x)
    axes[0].set_xticklabels([f"t = {tv:.2f}" for tv in t_vals])
    axes[0].set_ylabel("Test AUPRC")
    axes[0].set_ylim(0.14, 0.32)
    axes[0].set_title("(a) Test AUPRC theo ngưỡng t-closeness")

    axes[1].set_xticks(x)
    axes[1].set_xticklabels([f"t = {tv:.2f}" for tv in t_vals])
    axes[1].set_ylabel("SA Inference Accuracy")
    axes[1].set_ylim(0.35, 0.70)
    axes[1].set_title("(b) SA Inference Accuracy theo ngưỡng t-closeness")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=8.8, bbox_to_anchor=(0.5, -0.06))
    fig.suptitle("Độ nhạy của 5 thuật toán theo ngưỡng t-closeness trên CMS DE-SynPUF S4 (k = 20, distinct l = 3)", fontsize=11.0, y=1.01)
    fig.tight_layout(rect=(0.0, 0.06, 1.0, 0.96))
    save_fig(fig, out_dir, "03_do_nhay_tham_so_t_cms.png")


def plot_ablation(tables_dir: Path, out_dir: Path) -> None:
    ab = pd.read_csv(tables_dir / "4_ablation_cms.csv")
    label_map = {
        "SafeAnonymity - Day du": "SafeAnonymity (đầy đủ)",
        "Doi chien luoc coalesce sang direct": "Đổi nhánh coalesce → direct",
        "Bo trong so tin hieu QI (OOF)": "Bỏ trọng số OOF QI",
        "Bo he so phat rui ro suy dien SA": "Bỏ phạt SA Inference",
        "Bo tran gioi han rui ro toan bang": "Bỏ trần rủi ro toàn bảng",
        "Giam trong so thong tin nhan": "Giảm trọng số nhãn (2.0 → 0.5)",
    }
    ab["Label"] = ab["Bien_the"].map(lambda s: label_map.get(s, s))
    order = [
        "SafeAnonymity (đầy đủ)",
        "Giảm trọng số nhãn (2.0 → 0.5)",
        "Bỏ phạt SA Inference",
        "Bỏ trần rủi ro toàn bảng",
        "Bỏ trọng số OOF QI",
        "Đổi nhánh coalesce → direct",
    ]
    ab = ab.set_index("Label").loc[order].reset_index()

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6), sharey=True)
    y = np.arange(len(ab))

    ax = axes[0]
    bars = ax.barh(y, ab["AUPRC"], height=0.55, color="#1f77b4")
    for b, v in zip(bars, ab["AUPRC"]):
        ax.text(v + 0.004, b.get_y() + b.get_height() / 2, f"{v:.4f}", va="center", fontsize=8.8)
    ax.set_yticks(y)
    ax.set_yticklabels(ab["Label"], fontsize=9.2)
    ax.invert_yaxis()
    ax.set_xlabel("Test AUPRC")
    ax.set_title("(a) Test AUPRC")
    ax.set_xlim(0, 0.32)

    ax2 = axes[1]
    bars2 = ax2.barh(y, ab["Suy_dien_SA"], height=0.55, color="#ff7f0e")
    for b, v in zip(bars2, ab["Suy_dien_SA"]):
        ax2.text(v + 0.007, b.get_y() + b.get_height() / 2, f"{v:.4f}", va="center", fontsize=8.8)
    ax2.set_xlabel("SA Inference Accuracy")
    ax2.set_title("(b) SA Inference Accuracy")
    ax2.set_xlim(0, 0.62)

    fig.suptitle("Kết quả Ablation Study của SafeAnonymity trên CMS DE-SynPUF S4", fontsize=11.5, y=1.02)
    fig.tight_layout()
    save_fig(fig, out_dir, "04_ablation_cms.png")


def _plot_cm(ax: plt.Axes, r: pd.Series, title: str) -> None:
    mat = np.array([[int(r["TN"]), int(r["FP"])], [int(r["FN"]), int(r["TP"])]], dtype=float)
    pct = mat / np.maximum(mat.sum(axis=1, keepdims=True), 1.0) * 100.0
    ax.imshow(pct, cmap="Blues", vmin=0, vmax=100)
    tags = [["TN", "FP"], ["FN", "TP"]]
    for i in range(2):
        for j in range(2):
            color = "white" if pct[i, j] > 55 else "black"
            ax.text(
                j, i,
                f"{tags[i][j]}: {int(mat[i, j]):,}\n({pct[i, j]:.1f}%)".replace(",", "."),
                ha="center", va="center", color=color, fontsize=9,
            )
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Negative (0)", "Positive (1)"])
    ax.set_yticklabels(["Negative (0)", "Positive (1)"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"{title}\nRecall={r['Recall_TPR']:.3f}, FPR={r['FPR']:.3f}, Macro-F1={r['Macro_F1']:.4f}", fontsize=9.5)
    ax.grid(False)


def plot_cm_cms_compare(tables_dir: Path, out_dir: Path) -> None:
    cm = pd.read_csv(tables_dir / "7_ma_tran_nham_lan.csv")
    sub = cm[cm["Bo_du_lieu"] == DS_TABLE_KEY["cms_synpuf_s4"]]
    picks = ["SafeAnonymity", "Top-Down Refinement (TDR)", "Mondrian", "MDAV-generic"]
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 9.0))
    for ax, m in zip(axes.flat, picks):
        r = sub[sub["Thuat_toan"] == m].iloc[0]
        _plot_cm(ax, r, f"{m} (τ* = {r['Nguong_tau']:.3f})")
    fig.suptitle("Confusion Matrix trên CMS DE-SynPUF S4 (Test N = 6.000)", fontsize=12, y=1.01)
    fig.tight_layout()
    save_fig(fig, out_dir, "05_ma_tran_nham_lan_cms.png")


def plot_multi_classifier(tables_dir: Path, out_dir: Path) -> None:
    df = pd.read_csv(tables_dir / "6_kiem_chung_da_mo_hinh.csv")
    clfs = ["GradientBoosting", "RandomForest", "LogisticRegression"]
    x = np.arange(len(clfs))
    w = 0.155

    fig, axes = plt.subplots(2, 2, figsize=(11.8, 7.6))
    for ax, ds in zip(axes.flat, DATASETS):
        sub = df[df["Bo_du_lieu"] == DS_TABLE_KEY[ds]]
        for j, m in enumerate(METHOD_ORDER):
            vals = [
                float(sub[(sub["Bo_phan_loai"] == c) & (sub["Thuat_toan"] == m)]["AUPRC"].iloc[0])
                for c in clfs
            ]
            pos = x + (j - (len(METHOD_ORDER) - 1) / 2) * w
            ax.bar(pos, vals, width=w * 0.90, label=m, color=COLORS[m])
        ax.set_xticks(x)
        ax.set_xticklabels(clfs, fontsize=9.0)
        ax.set_ylabel("Test AUPRC")
        ax.set_title(DS_LABEL[ds], fontsize=10.5)
        ymax = float(sub["AUPRC"].max())
        ax.set_ylim(0.0, min(0.55, ymax * 1.18))

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, fontsize=8.8, bbox_to_anchor=(0.5, 0.995))
    fig.suptitle("Đối chiếu Test AUPRC của 5 thuật toán ẩn danh trên 3 họ bộ phân loại học máy", fontsize=11.5, y=1.035)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    save_fig(fig, out_dir, "06_kiem_chung_da_mo_hinh.png")


def plot_runtime(tables_dir: Path, out_dir: Path) -> None:
    df = pd.read_csv(tables_dir / "2_tong_hop_4_bo_du_lieu.csv")
    x = np.arange(len(DATASETS))
    w = 0.165
    fig, ax = plt.subplots(figsize=(11.8, 5.0))
    for j, m in enumerate(METHOD_ORDER):
        vals = [
            float(df[(df["Bo_du_lieu"] == DS_TABLE_KEY[ds]) & (df["Thuat_toan"] == m)]["Thoi_gian_s"].iloc[0])
            for ds in DATASETS
        ]
        pos = x + (j - (len(METHOD_ORDER) - 1) / 2) * w
        bars = ax.bar(pos, vals, width=w * 0.88, label=m, color=COLORS[m])
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v * 1.09, f"{v:.1f}s", ha="center", va="bottom", fontsize=7.8, rotation=0)

    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels([DS_LABEL[d] for d in DATASETS])
    ax.set_ylabel("Runtime (giây, thang log)")
    ax.set_title("Thời gian ẩn danh (Runtime) trên 4 bộ dữ liệu")
    ax.set_ylim(0.5, 160)
    ax.legend(ncol=3, loc="upper left", fontsize=8.8)
    fig.tight_layout()
    save_fig(fig, out_dir, "07_thoi_gian_thuc_thi.png")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tables-dir", type=Path, default=DEFAULT_TABLES, help="Directory with exported CSV tables.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT, help="Output directory for PNG figures.")
    args = parser.parse_args()

    setup_style()
    plot_cms_tradeoff(args.tables_dir, args.out_dir)
    plot_auprc_4_datasets(args.tables_dir, args.out_dir)
    plot_sensitivity_t_cms(args.tables_dir, args.out_dir)
    plot_ablation(args.tables_dir, args.out_dir)
    plot_cm_cms_compare(args.tables_dir, args.out_dir)
    plot_multi_classifier(args.tables_dir, args.out_dir)
    plot_runtime(args.tables_dir, args.out_dir)


if __name__ == "__main__":
    main()
