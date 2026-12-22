"""Generate publication-quality Chapter 4 figures and print summary tables."""

import csv
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

DIVP_OUT = Path(__file__).resolve().parent.parent / "outputs"
FIG_OUT = Path(r"D:\Uni_Materials\TGMT\DIP_PROJECT\1.1 Doc\figures")
PREVIEW_OUT = Path(r"C:\Users\PC\.gemini\antigravity\brain\81a63e83-4ac3-4f12-a40e-db7d5f037267\scratch\ch4_previews")

FIG_OUT.mkdir(parents=True, exist_ok=True)
PREVIEW_OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 150,
    "savefig.dpi": 300,
})

COLOR_SIGLIP = "#D55E00"     # Okabe-Ito Vermillion (Cam đỏ)
COLOR_MEDSIGLIP = "#009E73"  # Okabe-Ito Bluish Green (Xanh ngọc)
COLOR_ZS = "#E69F00"         # Okabe-Ito Orange (Vàng cam)
COLOR_FS = "#009E73"         # Okabe-Ito Bluish Green (Xanh ngọc)
COLOR_LP = "#0072B2"         # Okabe-Ito Blue (Xanh dương)
COLOR_POS = "#009E73"
COLOR_NEG = "#B91C1C"        # Dark Red for alert annotation

DATASET_ORDER = [
    ("pneumoniamnist", "PneumoniaMNIST\n(X-quang, 28×28)"),
    ("dermamnist", "DermaMNIST\n(Da liễu, 28×28)"),
    ("bloodmnist", "BloodMNIST\n(Huyết học, 28×28)"),
    ("retinamnist", "RetinaMNIST\n(Nhãn khoa, 28×28)"),
    ("pad_ufes_20", "PAD-UFES-20\n(Da liễu lâm sàng)"),
    ("breakhis", "BreakHis 8-lớp\n(Mô bệnh học)"),
    ("breakhis_binary", "BreakHis Nhị phân\n(Mô bệnh học)"),
    ("kvasir_v2", "Kvasir-v2\n(Nội soi tiêu hóa)"),
    ("isic_2019", "ISIC 2019\n(Soi da dermoscopy)"),
    ("aptos_2019", "APTOS 2019\n(Đáy mắt ĐTĐ)"),
    ("rsna_binary", "RSNA Nhị phân\n(X-quang DICOM)"),
    ("rsna_3class", "RSNA 3-lớp\n(X-quang DICOM)"),
]

SHORT_LABELS = {
    "pneumoniamnist": "PneumoniaMNIST",
    "dermamnist": "DermaMNIST",
    "bloodmnist": "BloodMNIST",
    "retinamnist": "RetinaMNIST",
    "pad_ufes_20": "PAD-UFES-20",
    "breakhis": "BreakHis (8-lớp)",
    "breakhis_binary": "BreakHis (Nhị phân)",
    "kvasir_v2": "Kvasir-v2",
    "isic_2019": "ISIC 2019",
    "aptos_2019": "APTOS 2019",
    "rsna_binary": "RSNA (Nhị phân)",
    "rsna_3class": "RSNA (3-lớp)",
}


def load_csv_by_key(path: Path):
    rows = {}
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows[(r["Dataset"], r["Model"])] = r
    return rows


def load_all_fewshot_v2():
    sources = [
        ("SigLIP-400M", DIVP_OUT / "lowres_medmnist_siglip_400m/output/few_shot_siglip_400m.json"),
        ("MedSigLIP", DIVP_OUT / "lowres_medmnist_medsiglip/output/few_shot_medsiglip.json"),
        ("SigLIP-400M", DIVP_OUT / "highres_pad_breakhis_kvasir_siglip_400m/output/few_shot_siglip_400m.json"),
        ("MedSigLIP", DIVP_OUT / "highres_pad_breakhis_kvasir_medsiglip/output/few_shot_medsiglip.json"),
        ("SigLIP-400M", DIVP_OUT / "highres_isic_aptos_siglip_400m/output/few_shot_siglip_400m.json"),
        ("MedSigLIP", DIVP_OUT / "highres_isic_aptos_medsiglip/output/few_shot_medsiglip.json"),
        ("SigLIP-400M", DIVP_OUT / "highres_rsna_dicom_siglip_400m/output/few_shot_siglip_400m.json"),
        ("MedSigLIP", DIVP_OUT / "highres_rsna_dicom_medsiglip/output/few_shot_medsiglip.json"),
    ]
    merged = {}
    for model, path in sources:
        data = json.loads(path.read_text(encoding="utf-8"))
        for ds, vals in data.items():
            merged[(ds, model)] = vals
    return merged


def save_fig(fig, stem: str):
    pdf_path = FIG_OUT / f"{stem}.pdf"
    png_path = PREVIEW_OUT / f"{stem}.png"
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.08)
    fig.savefig(png_path, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    print(f"[OK] Saved {pdf_path.name} and preview PNG")


def plot_fig1_lp_auroc(v2):
    """Figure 4.1: Horizontal grouped bar chart of LP AUROC across all 12 tasks."""
    datasets = [d for d, _ in DATASET_ORDER][::-1]
    labels = [SHORT_LABELS[d] for d in datasets]

    sig_vals = [float(v2[(d, "SigLIP-400M")]["LP_AUROC"]) for d in datasets]
    med_vals = [float(v2[(d, "MedSigLIP")]["LP_AUROC"]) for d in datasets]

    # Add a clear gap between High-Res (0..7) and MedMNIST (8..11)
    y = np.array([i if i < 8 else i + 0.8 for i in range(len(datasets))], dtype=float)
    h = 0.36

    fig, ax = plt.subplots(figsize=(9.5, 6.8))
    ax.barh(y - h / 2, sig_vals, height=h, color=COLOR_SIGLIP, label="SigLIP-400M (nền tổng quát)")
    ax.barh(y + h / 2, med_vals, height=h, color=COLOR_MEDSIGLIP, label="MedSigLIP (thích nghi y khoa)")

    ax.axhline(7.85, color="#94A3B8", linestyle="--", linewidth=1.0)
    ax.text(0.51, 8.05, "Nhóm ảnh thu nhỏ (28×28)", fontsize=8.5, color="#475569", style="italic")
    ax.text(0.51, 7.52, "Nhóm ảnh độ phân giải cao (MedSigLIP thắng 8/8)", fontsize=8.5, color="#006D50", style="italic", weight="bold")

    for yi, sv, mv in zip(y, sig_vals, med_vals):
        ax.text(sv + 0.004, yi - h / 2, f"{sv:.4f}", va="center", fontsize=7.8, color="#9A3412", weight="bold" if sv > mv else "normal")
        ax.text(mv + 0.004, yi + h / 2, f"{mv:.4f}", va="center", fontsize=7.8, color="#006D50", weight="bold" if mv > sv else "normal")

    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlim(0.50, 1.07)
    ax.set_ylim(-0.6, y[-1] + 0.7)
    ax.set_xlabel("Linear Probe AUROC")
    ax.set_title("So sánh hiệu năng Linear Probe (AUROC) trên 12 tác vụ y khoa", pad=28)
    ax.grid(axis="x", linestyle=":", alpha=0.5)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.06), ncol=2, frameon=True, facecolor="white", edgecolor="#E2E8F0")

    save_fig(fig, "hinh_4_1_lp_auroc_comparison")


def plot_fig2_delta_highres(v2):
    """Figure 4.2: Delta AUROC (MedSigLIP - SigLIP-400M) on 8 High-Res tasks for ZS, FS20, LP."""
    highres = [
        "rsna_binary", "rsna_3class", "aptos_2019", "isic_2019",
        "pad_ufes_20", "breakhis", "breakhis_binary", "kvasir_v2"
    ]
    labels = [SHORT_LABELS[d] for d in highres]

    d_zs = [float(v2[(d, "MedSigLIP")]["ZS_Medical_AUROC"]) - float(v2[(d, "SigLIP-400M")]["ZS_Medical_AUROC"]) for d in highres]
    d_fs = [float(v2[(d, "MedSigLIP")]["FS20_AUROC"]) - float(v2[(d, "SigLIP-400M")]["FS20_AUROC"]) for d in highres]
    d_lp = [float(v2[(d, "MedSigLIP")]["LP_AUROC"]) - float(v2[(d, "SigLIP-400M")]["LP_AUROC"]) for d in highres]

    x = np.arange(len(highres))
    w = 0.26

    fig, ax = plt.subplots(figsize=(10.2, 4.6))
    ax.bar(x - w, d_zs, width=w, color=COLOR_ZS, label="Zero-Shot (Medical Prompt)")
    ax.bar(x, d_fs, width=w, color=COLOR_FS, label="Few-Shot (20-shot)")
    ax.bar(x + w, d_lp, width=w, color=COLOR_LP, label="Linear Probe (Toàn bộ tập train)")

    ax.axhline(0.0, color="#334155", linewidth=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylabel(r"$\Delta$ AUROC (MedSigLIP $-$ SigLIP-400M)")
    ax.set_title("Mức cải thiện AUROC của MedSigLIP so với SigLIP-400M trên 8 tác vụ độ phân giải cao", pad=28)
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.08), ncol=3, frameon=True, facecolor="white", edgecolor="#E2E8F0")

    for bars in ax.containers:
        for bar in bars:
            val = bar.get_height()
            offset = 0.005 if val >= 0 else -0.006
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                val + offset,
                f"{val:+.3f}",
                ha="center",
                va="bottom" if val >= 0 else "top",
                fontsize=7.4,
                rotation=90,
                color="#1E293B",
            )
    ax.set_ylim(-0.16, 0.23)
    save_fig(fig, "hinh_4_2_delta_auroc_highres")


def plot_fig3_fewshot_curves(fs):
    """Figure 4.3: 2x4 Few-Shot learning curves (k=1,5,10,20) for 8 High-Res tasks."""
    highres = [
        "rsna_binary", "rsna_3class", "aptos_2019", "isic_2019",
        "pad_ufes_20", "breakhis", "breakhis_binary", "kvasir_v2"
    ]
    ks = [1, 5, 10, 20]

    fig, axes = plt.subplots(2, 4, figsize=(12.5, 6.0), sharex=True)
    axes = axes.flatten()

    for idx, ds in enumerate(highres):
        ax = axes[idx]
        for model, color, marker, ls in [
            ("SigLIP-400M", COLOR_SIGLIP, "s", "--"),
            ("MedSigLIP", COLOR_MEDSIGLIP, "o", "-"),
        ]:
            means = np.array([fs[(ds, model)][str(k)]["auroc_mean"] for k in ks])
            stds = np.array([fs[(ds, model)][str(k)]["auroc_std"] for k in ks])
            ax.plot(ks, means, marker=marker, linestyle=ls, color=color, linewidth=1.8, markersize=5, label=model)
            ax.fill_between(ks, means - stds, means + stds, color=color, alpha=0.14)

        ax.set_title(SHORT_LABELS[ds], fontsize=10)
        ax.set_xticks(ks)
        ax.grid(True, linestyle=":", alpha=0.5)
        if idx >= 4:
            ax.set_xlabel("Số mẫu mỗi lớp (k-shot)")
        if idx % 4 == 0:
            ax.set_ylabel("AUROC (mean ± std)")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=True, facecolor="white", bbox_to_anchor=(0.5, 1.03))
    fig.suptitle("Đường cong học ít mẫu Few-Shot (5 seeds) trên 8 tác vụ độ phân giải cao", y=1.08, fontsize=12, fontweight="bold")
    fig.tight_layout()
    save_fig(fig, "hinh_4_3_fewshot_curves")


def plot_fig4_resolution_and_shortcut(v1, v2):
    """Figure 4.4: (a) Low-Res vs High-Res Ophthalmology; (b) RSNA v1 shortcut vs v2 DICOM."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2))

    # Panel (a): Ophthalmology Low-Res (RetinaMNIST) vs High-Res (APTOS 2019)
    cats = ["RetinaMNIST\n(28×28, LP)", "RetinaMNIST\n(28×28, FS20)", "APTOS 2019\n(High-Res, LP)", "APTOS 2019\n(High-Res, FS20)"]
    sig_a = [
        float(v2[("retinamnist", "SigLIP-400M")]["LP_AUROC"]),
        float(v2[("retinamnist", "SigLIP-400M")]["FS20_AUROC"]),
        float(v2[("aptos_2019", "SigLIP-400M")]["LP_AUROC"]),
        float(v2[("aptos_2019", "SigLIP-400M")]["FS20_AUROC"]),
    ]
    med_a = [
        float(v2[("retinamnist", "MedSigLIP")]["LP_AUROC"]),
        float(v2[("retinamnist", "MedSigLIP")]["FS20_AUROC"]),
        float(v2[("aptos_2019", "MedSigLIP")]["LP_AUROC"]),
        float(v2[("aptos_2019", "MedSigLIP")]["FS20_AUROC"]),
    ]
    x1 = np.arange(len(cats))
    w = 0.34
    ax1.bar(x1 - w / 2, sig_a, width=w, color=COLOR_SIGLIP, label="SigLIP-400M")
    ax1.bar(x1 + w / 2, med_a, width=w, color=COLOR_MEDSIGLIP, label="MedSigLIP")
    for i, (s, m) in enumerate(zip(sig_a, med_a)):
        ax1.text(i - w / 2, s + 0.01, f"{s:.3f}", ha="center", fontsize=8, weight="bold" if s > m else "normal", color="#9A3412" if s > m else "black")
        ax1.text(i + w / 2, m + 0.01, f"{m:.3f}", ha="center", fontsize=8, weight="bold" if m > s else "normal", color="#006D50" if m > s else "black")
    ax1.set_xticks(x1)
    ax1.set_xticklabels(cats, fontsize=8.5)
    ax1.set_ylim(0.55, 1.05)
    ax1.set_ylabel("AUROC")
    ax1.set_title("(a) Tác động độ phân giải (Nhãn khoa)")
    ax1.grid(axis="y", linestyle=":", alpha=0.5)

    # Panel (b): RSNA Shortcut Artifact (JPEG/PNG thứ cấp) vs Real Performance (DICOM gốc)
    cats_b = ["RSNA Nhị phân\n(JPEG/PNG)", "RSNA Nhị phân\n(DICOM gốc)", "RSNA 3-lớp\n(JPEG/PNG)", "RSNA 3-lớp\n(DICOM gốc)"]
    sig_b = [
        float(v1[("rsna_binary", "SigLIP-400M")]["LP_AUROC"]),
        float(v2[("rsna_binary", "SigLIP-400M")]["LP_AUROC"]),
        float(v1[("rsna_3class", "SigLIP-400M")]["LP_AUROC"]),
        float(v2[("rsna_3class", "SigLIP-400M")]["LP_AUROC"]),
    ]
    med_b = [
        float(v1[("rsna_binary", "MedSigLIP")]["LP_AUROC"]),
        float(v2[("rsna_binary", "MedSigLIP")]["LP_AUROC"]),
        float(v1[("rsna_3class", "MedSigLIP")]["LP_AUROC"]),
        float(v2[("rsna_3class", "MedSigLIP")]["LP_AUROC"]),
    ]
    x2 = np.arange(len(cats_b))
    ax2.bar(x2 - w / 2, sig_b, width=w, color=COLOR_SIGLIP, label="SigLIP-400M")
    ax2.bar(x2 + w / 2, med_b, width=w, color=COLOR_MEDSIGLIP, label="MedSigLIP")
    for i, (s, m) in enumerate(zip(sig_b, med_b)):
        ax2.text(i - w / 2, s + 0.01, f"{s:.3f}", ha="center", fontsize=8)
        ax2.text(i + w / 2, m + 0.01, f"{m:.3f}", ha="center", fontsize=8, weight="bold" if m > s else "normal", color="#006D50" if m > s else "black")
    ax2.annotate("Shortcut artifact\n(1.000 giả tạo)", xy=(0.17, 1.005), xytext=(1.15, 1.02),
                 arrowprops=dict(arrowstyle="->", color=COLOR_NEG, lw=1.1),
                 fontsize=8, color=COLOR_NEG, fontweight="bold")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(cats_b, fontsize=8.5)
    ax2.set_ylim(0.55, 1.12)
    ax2.set_ylabel("Linear Probe AUROC")
    ax2.set_title("(b) Loại bỏ Shortcut Artifact trên RSNA")
    ax2.grid(axis="y", linestyle=":", alpha=0.5)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.04), ncol=2, frameon=True, facecolor="white", edgecolor="#E2E8F0")
    fig.tight_layout()
    save_fig(fig, "hinh_4_4_resolution_and_shortcut")


def print_fewshot_summary(fs):
    print("\n=== FEW-SHOT SUMMARY (AUROC mean ± std) ===")
    for ds, _ in DATASET_ORDER:
        for model in ["SigLIP-400M", "MedSigLIP"]:
            vals = fs[(ds, model)]
            row = [f"{ds:16s}", f"{model:11s}"]
            for k in ["1", "5", "10", "20"]:
                d = vals[k]
                row.append(f"k={k}: {d['auroc_mean']:.4f}±{d['auroc_std']:.4f}")
            print(" | ".join(row))


def main():
    v1 = load_csv_by_key(DIVP_OUT / "benchmark_comparison_preliminary.csv")
    v2 = load_csv_by_key(DIVP_OUT / "benchmark_comparison.csv")
    fs = load_all_fewshot_v2()

    print_fewshot_summary(fs)
    plot_fig1_lp_auroc(v2)
    plot_fig2_delta_highres(v2)
    plot_fig3_fewshot_curves(fs)
    plot_fig4_resolution_and_shortcut(v1, v2)


if __name__ == "__main__":
    main()
