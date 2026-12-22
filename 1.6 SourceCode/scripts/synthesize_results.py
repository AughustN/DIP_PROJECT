"""Synthesizes MedSigLIP vs SigLIP-400M results across all completed waves."""

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "outputs"

SOURCES_FINAL = [
    ("Low-Res (28x28)", "SigLIP-400M", OUT_DIR / "lowres_medmnist_siglip_400m/output/results_siglip_400m.csv", OUT_DIR / "lowres_medmnist_siglip_400m/output/few_shot_siglip_400m.json"),
    ("Low-Res (28x28)", "MedSigLIP", OUT_DIR / "lowres_medmnist_medsiglip/output/results_medsiglip.csv", OUT_DIR / "lowres_medmnist_medsiglip/output/few_shot_medsiglip.json"),
    ("High-Res", "SigLIP-400M", OUT_DIR / "highres_pad_breakhis_kvasir_siglip_400m/output/results_siglip_400m.csv", OUT_DIR / "highres_pad_breakhis_kvasir_siglip_400m/output/few_shot_siglip_400m.json"),
    ("High-Res", "MedSigLIP", OUT_DIR / "highres_pad_breakhis_kvasir_medsiglip/output/results_medsiglip.csv", OUT_DIR / "highres_pad_breakhis_kvasir_medsiglip/output/few_shot_medsiglip.json"),
    ("High-Res", "SigLIP-400M", OUT_DIR / "highres_isic_aptos_siglip_400m/output/results_siglip_400m.csv", OUT_DIR / "highres_isic_aptos_siglip_400m/output/few_shot_siglip_400m.json"),
    ("High-Res", "MedSigLIP", OUT_DIR / "highres_isic_aptos_medsiglip/output/results_medsiglip.csv", OUT_DIR / "highres_isic_aptos_medsiglip/output/few_shot_medsiglip.json"),
    ("High-Res (RSNA DICOM)", "SigLIP-400M", OUT_DIR / "highres_rsna_dicom_siglip_400m/output/results_siglip_400m.csv", OUT_DIR / "highres_rsna_dicom_siglip_400m/output/few_shot_siglip_400m.json"),
    ("High-Res (RSNA DICOM)", "MedSigLIP", OUT_DIR / "highres_rsna_dicom_medsiglip/output/results_medsiglip.csv", OUT_DIR / "highres_rsna_dicom_medsiglip/output/few_shot_medsiglip.json"),
]


def synthesize(sources, out_csv: Path):
    merged_rows = []
    for wave, model, csv_path, json_path in sources:
        if not csv_path.exists():
            print(f"[WARN] Missing {csv_path}")
            continue
        fs_data = json.loads(json_path.read_text(encoding="utf-8")) if json_path.exists() else {}
        with open(csv_path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                ds = row["Dataset"]
                fs20 = fs_data.get(ds, {}).get("20", {})
                row["Wave"] = wave
                row["FS20_BACC"] = f"{fs20['bacc_mean']:.4f}" if "bacc_mean" in fs20 else ""
                row["FS20_AUROC"] = f"{fs20['auroc_mean']:.4f}" if "auroc_mean" in fs20 and fs20["auroc_mean"] == fs20["auroc_mean"] else ""
                merged_rows.append(row)

    fieldnames = [
        "Wave", "Model", "Dataset", "Modality", "Train_N", "Test_N",
        "ZS_Generic_BACC", "ZS_Generic_AUROC", "ZS_Medical_BACC", "ZS_Medical_AUROC",
        "LP_BACC", "LP_AUROC", "LP_AUPRC", "LP_F1", "Best_C", "FS20_BACC", "FS20_AUROC"
    ]
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(merged_rows)

    print(f"[OK] Saved merged CSV ({len(merged_rows)} rows) to {out_csv}")


def main():
    synthesize(SOURCES_FINAL, OUT_DIR / "benchmark_comparison.csv")


if __name__ == "__main__":
    main()
