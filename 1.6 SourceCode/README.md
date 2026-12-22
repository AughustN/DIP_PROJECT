# MedSigLIP vs. SigLIP-400M Medical Benchmark

Mã nguồn, cấu hình, notebook thực nghiệm và kết quả đối chứng trực tiếp giữa **SigLIP-400M** (`google/siglip-so400m-patch14-384`, mô hình nền tổng quát) và **MedSigLIP** (`google/medsiglip-448`, biến thể thích nghi miền y khoa) trên **12 tác vụ phân loại ảnh y khoa** thuộc **6 chuyên khoa**.

---

## 1. Cấu trúc thư mục (`Structure`)

```text
1.6 SourceCode/
├── configs/                                      # Cấu hình mô hình, bộ dữ liệu và prompt y khoa
│   ├── datasets.yaml                             # Đặc tả tên lớp, chuyên khoa, nguồn Kaggle/HF
│   ├── models.yaml                               # Thông số SigLIP-400M (384x384) & MedSigLIP (448x448)
│   └── prompts.yaml                              # Mẫu prompt chuẩn hóa theo chuyên khoa
├── src/                                          # Thư viện lõi (Python modules)
│   ├── models/model_loader.py                    # DualEncoderWrapper: nạp mô hình, trích xuất embedding
│   ├── evaluation/zero_shot.py                   # build_text_classifier, evaluate_zero_shot
│   ├── evaluation/linear_probe.py                # train_linear_probe, run_few_shot_probing
│   └── utils/metrics.py                          # compute_metrics (AUROC, BACC, AUPRC, Macro-F1)
├── scripts/                                      # Script tự động hóa & phân tích kết quả
│   ├── generate_lowres_medmnist_notebooks.py             # Sinh notebook benchmark cho 4 tập Low-Res (28x28)
│   ├── generate_highres_pad_breakhis_kvasir_notebooks.py # Sinh notebook cho PAD-UFES-20, BreakHis, Kvasir-v2
│   ├── generate_highres_isic_aptos_notebooks.py          # Sinh notebook cho ISIC 2019, APTOS 2019
│   ├── generate_highres_rsna_dicom_notebooks.py          # Sinh notebook giải mã DICOM gốc cho RSNA Pneumonia
│   ├── manage_datasets.py                                # Pipeline tải & đẩy dataset lên Kaggle
│   ├── synthesize_results.py                             # Tổng hợp CSV & JSON thành bảng benchmark_comparison.csv
│   └── plot_chapter4_figures.py                          # Vẽ 4 biểu đồ định lượng Chương 4 (bảng màu Okabe-Ito)
├── notebooks/                                    # 8 notebook thực nghiệm Kaggle + kernel-metadata.json
│   ├── lowres_medmnist_medsiglip/
│   ├── lowres_medmnist_siglip_400m/
│   ├── highres_pad_breakhis_kvasir_medsiglip/
│   ├── highres_pad_breakhis_kvasir_siglip_400m/
│   ├── highres_isic_aptos_medsiglip/
│   ├── highres_isic_aptos_siglip_400m/
│   ├── highres_rsna_dicom_medsiglip/
│   └── highres_rsna_dicom_siglip_400m/
├── outputs/                                      # Kết quả thực nghiệm chính thức (.csv, .json, .log)
│   ├── benchmark_comparison.csv                  # Bảng tổng hợp chính thức (24 dòng = 12 tasks x 2 models)
│   ├── benchmark_comparison_preliminary.csv      # Bảng kết quả thử nghiệm sơ bộ (đối chứng RSNA shortcut)
│   └── <experiment_name>/output/                 # Kết quả chi tiết từng tác vụ & Few-Shot 5 seeds
├── LICENSE
└── README.md
```

---

## 2. Giao thức đánh giá & bộ dữ liệu

### Mô hình đối chứng
- **SigLIP-400M** (`google/siglip-so400m-patch14-384`): kiến trúc ViT-SO400M, đầu vào `384×384`, embedding `1152`-d, public repo.
- **MedSigLIP** (`google/medsiglip-448`): kiến trúc ViT-SO400M, đầu vào `448×448`, embedding `1152`-d, gated repo trên Hugging Face (cần `HF_TOKEN` sau khi chấp nhận điều khoản sử dụng).

### Quy chuẩn thực nghiệm
1. **Tiền xử lý ảnh**: Resize nội suy `bilinear` (`align_corners=False`, `antialias=False`) và chuẩn hóa `[0, 1] -> [-1, 1]` khớp `preprocessor_config.json` của Google.
2. **Zero-Shot**: Chấm điểm bằng hàm Sigmoid gốc của SigLIP (`sigmoid(exp(logit_scale) * (x @ y.T) + logit_bias)`) với prompt y khoa chuẩn hóa theo MedGemma Appendix A3 & ELIXR.
3. **Linear Probe**: `LogisticRegression` với lưới tìm kiếm `C_grid = [1e-4, ..., 1e4]` chọn trên tập validation.
4. **Few-Shot**: Đánh giá tại `k ∈ {1, 5, 10, 20}` mẫu/lớp, lặp qua **5 seeds** (`42..46`) để lấy `mean ± std`.
5. **Chống rò rỉ dữ liệu & shortcut**:
   - `pad_ufes_20`, `breakhis`, `breakhis_binary`, `rsna_binary`, `rsna_3class` đều chia tách theo `patient_id` / `patientId`.
   - `rsna_binary` và `rsna_3class` giải mã trực tiếp ảnh **DICOM gốc** bằng `pydicom` (xử lý `MONOCHROME1`).

### 12 tác vụ đánh giá (10 bộ dữ liệu)

| Nhóm | Tác vụ | Chuyên khoa | Số class | Train | Val | Test | Tổng ảnh | Cách chia & Định dạng |
| :--- | :--- | :--- | :---: | ---: | ---: | ---: | ---: | :--- |
| **Low-Res (`28×28`)** | `pneumoniamnist` | X-quang ngực | 2 | 4.708 | 524 | 624 | 5.856 | Split gốc MedMNIST (`.npz`) |
| **Low-Res (`28×28`)** | `dermamnist` | Da liễu | 7 | 7.007 | 1.003 | 2.005 | 10.015 | Split gốc MedMNIST (`.npz`) |
| **Low-Res (`28×28`)** | `bloodmnist` | Huyết học | 8 | 11.959 | 1.712 | 3.421 | 17.092 | Split gốc MedMNIST (`.npz`) |
| **Low-Res (`28×28`)** | `retinamnist` | Nhãn khoa | 5 | 1.080 | 120 | 400 | 1.600 | Split gốc MedMNIST (`.npz`) |
| **High-Res** | `pad_ufes_20` | Da liễu lâm sàng | 6 | 1.491 | 347 | 460 | 2.298 | Patient-grouped 70/15/15 (PNG) |
| **High-Res** | `breakhis` | Mô bệnh học vú | 8 | 5.146 | 1.425 | 1.338 | 7.909 | Patient-grouped đủ 8 lớp (PNG) |
| **High-Res** | `breakhis_binary` | Mô bệnh học vú | 2 | 5.146 | 1.425 | 1.338 | 7.909 | Chung tập ảnh `breakhis` (PNG) |
| **High-Res** | `kvasir_v2` | Nội soi tiêu hóa | 8 | 5.600 | 1.200 | 1.200 | 8.000 | Stratified 70/15/15 (JPG) |
| **High-Res** | `isic_2019` | Da liễu (Dermoscopy) | 8 | 17.731 | 3.800 | 3.800 | 25.331 | Stratified 70/15/15, bỏ `UNK` (JPG) |
| **High-Res** | `aptos_2019` | Nhãn khoa (Đáy mắt) | 5 | 2.930 | 366 | 366 | 3.662 | Split gốc `train_1/valid/test` (PNG) |
| **High-Res** | `rsna_binary` | X-quang ngực | 2 | 18.678 | 4.003 | 4.003 | 26.684 | Patient-split 70/15/15 (DICOM gốc) |
| **High-Res** | `rsna_3class` | X-quang ngực | 3 | 18.678 | 4.003 | 4.003 | 26.684 | Chung nguồn DICOM `rsna_binary` |

Danh sách link tải trực tiếp toàn bộ dữ liệu được lưu tại [../1.5 Data/dataset_sources.txt](../1.5%20Data/dataset_sources.txt).

---

## 3. Hướng dẫn cài đặt và chạy

### 3.1. Cài đặt môi trường cục bộ (Python 3.11+)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install torch transformers accelerate scikit-learn pydicom pyyaml matplotlib numpy pillow
```

### 3.2. Chạy trích xuất & đánh giá trên Kaggle GPU (T4)
1. Sinh lại các bộ notebook từ `scripts/` (nếu chỉnh sửa cấu hình):
   ```powershell
   python scripts\generate_lowres_medmnist_notebooks.py
   python scripts\generate_highres_pad_breakhis_kvasir_notebooks.py
   python scripts\generate_highres_isic_aptos_notebooks.py
   python scripts\generate_highres_rsna_dicom_notebooks.py
   ```
2. Đẩy notebook tương ứng trong `notebooks/<ten_experiment>/` lên Kaggle bằng `kaggle kernels push`.
3. Với `google/medsiglip-448` (gated repo), bật Secret **`HF_TOKEN`** trong phần *Add-ons → Secrets* trên giao diện Kaggle trước khi chạy *Save & Run All*.

### 3.3. Tổng hợp kết quả và vẽ biểu đồ báo cáo
Sau khi có các file `.csv` và `.json` trong `outputs/<ten_experiment>/output/`:
```powershell
# Tổng hợp toàn bộ kết quả thành outputs/benchmark_comparison.csv
python scripts\synthesize_results.py

# Sinh 4 biểu đồ vector (.pdf) vào ../1.1 Doc/figures/
python scripts\plot_chapter4_figures.py
```

---

## 4. Tóm tắt kết quả chính (`outputs/benchmark_comparison.csv`)

- **Tổng quan trên 12 tác vụ**: MedSigLIP vượt SigLIP-400M trên **10/12 tác vụ** về Linear Probe AUROC, **10/12 tác vụ** về Few-Shot 20 AUROC, và **8/12 tác vụ** về Zero-Shot AUROC.
- **Trên 8/8 tác vụ ảnh độ phân giải cao**: MedSigLIP thắng tuyệt đối ở cả **Linear Probe AUROC** và **Few-Shot 20 AUROC**:

| Tác vụ | Chuyên khoa | ZS AUROC (S / M) | LP AUROC (S / M) | FS20 AUROC (S / M) |
| :--- | :--- | :---: | :---: | :---: |
| `rsna_binary` (DICOM) | X-quang ngực | 0,6912 / 0,6842 *(BACC: 0,5008 / **0,7434**)* | 0,8593 / **0,8945** | 0,8255 / **0,8542** |
| `rsna_3class` (DICOM) | X-quang ngực | 0,5901 / **0,6454** | 0,8630 / **0,8954** | 0,7932 / **0,8419** |
| `aptos_2019` | Nhãn khoa (Đáy mắt) | 0,5827 / **0,6439** | 0,9209 / **0,9507** | 0,8714 / **0,9367** |
| `isic_2019` | Da liễu (Dermoscopy) | **0,6939** / 0,6828 | 0,9463 / **0,9541** | 0,8505 / **0,8574** |
| `pad_ufes_20` | Da liễu lâm sàng | 0,7390 / **0,8719** | 0,9321 / **0,9335** | 0,8928 / **0,9099** |
| `breakhis` (8-lớp) | Mô bệnh học | 0,5177 / **0,5761** | 0,7829 / **0,8200** | 0,7266 / **0,7861** |
| `breakhis_binary` | Mô bệnh học | 0,4311 / **0,5915** | 0,9152 / **0,9422** | 0,8311 / **0,8880** |
| `kvasir_v2` | Nội soi tiêu hóa | **0,7349** / 0,6357 | 0,9954 / **0,9960** | 0,9807 / **0,9881** |

*(Ghi chú: `S` = SigLIP-400M, `M` = MedSigLIP; trên nhóm ảnh thu nhỏ `28×28`, chi tiết đầy đủ xem trong [outputs/benchmark_comparison.csv](outputs/benchmark_comparison.csv)).*
