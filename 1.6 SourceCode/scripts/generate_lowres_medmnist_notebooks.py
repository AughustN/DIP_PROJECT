import json
from pathlib import Path

MODELS_CONFIG = {
    "siglip_400m": {
        "display_name": "SigLIP-400M",
        "model_id": "google/siglip-so400m-patch14-384",
        "kernel_id": "todatto/siglip-400m-medmnist-benchmark",
        "kernel_title": "SigLIP-400M MedMNIST Benchmark",
        "nb_filename": "kaggle_siglip_400m_benchmark.ipynb",
        "is_gated": False,
    },
    "medsiglip": {
        "display_name": "MedSigLIP",
        "model_id": "google/medsiglip-448",
        "kernel_id": "todatto/medsiglip-medmnist-benchmark",
        "kernel_title": "MedSigLIP MedMNIST Benchmark",
        "nb_filename": "kaggle_medsiglip_benchmark.ipynb",
        "is_gated": True,
    },
}


def build_notebook(model_key: str, cfg: dict) -> dict:
    display_name = cfg["display_name"]
    model_id = cfg["model_id"]
    is_gated = cfg["is_gated"]

    auth_cell_source = (
        "# 2. Hugging Face Authentication (Required for gated google/medsiglip-448)\n"
        "from huggingface_hub import login\n\n"
        "hf_token = os.environ.get(\"HF_TOKEN\", \"\")\n"
        "try:\n"
        "    from kaggle_secrets import UserSecretsClient\n"
        "    hf_token = UserSecretsClient().get_secret(\"HF_TOKEN\") or hf_token\n"
        "except Exception:\n"
        "    pass\n\n"
        "if hf_token:\n"
        "    login(token=hf_token)\n"
        "    print(\"[SUCCESS] Authenticated to Hugging Face!\")\n"
        "else:\n"
        "    raise RuntimeError(\"HF_TOKEN not found in Kaggle Secrets.\")\n"
        if is_gated
        else
        "# 2. Hugging Face Authentication (Optional for public SigLIP-400M)\n"
        "from huggingface_hub import login\n\n"
        "hf_token = os.environ.get(\"HF_TOKEN\", \"\")\n"
        "try:\n"
        "    from kaggle_secrets import UserSecretsClient\n"
        "    hf_token = UserSecretsClient().get_secret(\"HF_TOKEN\") or hf_token\n"
        "except Exception:\n"
        "    pass\n\n"
        "if hf_token:\n"
        "    login(token=hf_token)\n"
        "    print(\"[SUCCESS] Authenticated to Hugging Face!\")\n"
        "else:\n"
        "    print(\"[INFO] Running without HF_TOKEN (SigLIP-400M is public).\")\n"
    )

    cells = [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                f"# {display_name} MedMNIST v2 Benchmark (v2 Remediation)\n",
                f"Model: `{model_id}`\n\n",
                "### Fixes & Standardizations Applied:\n",
                "- **Bilinear GPU Resize** (`antialias=False`) matching Google's official MedSigLIP evaluation.\n",
                "- **Native SigLIP Sigmoid Scoring** using `model.logit_scale` and `model.logit_bias`.\n",
                "- **Official Google Prompts** (MedGemma Technical Report Appendix A3 & ELIXR).\n",
                "- **Expanded Linear Probe `C_grid`** up to `10000.0`."
            ],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# 1. Environment Setup\n",
                "!pip install -q \"transformers>=4.40.0\" accelerate scikit-learn matplotlib seaborn\n\n",
                "import os, glob, json, time, urllib.request\n",
                "from pathlib import Path\n",
                "import numpy as np\n",
                "import pandas as pd\n",
                "import matplotlib.pyplot as plt\n",
                "import seaborn as sns\n\n",
                "import torch\n",
                "import torch.nn.functional as F\n",
                "from torch.utils.data import Dataset, DataLoader\n",
                "from transformers import AutoModel, AutoProcessor\n",
                "from sklearn.linear_model import LogisticRegression\n",
                "from sklearn.preprocessing import label_binarize\n",
                "from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score, average_precision_score\n\n",
                "device = \"cuda\" if torch.cuda.is_available() else \"cpu\"\n",
                "print(f\"[OK] PyTorch: {torch.__version__} | Device: {device} | GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'None'}\")"
            ],
        },
        {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [auth_cell_source]},
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# 3. Metrics Engine\n",
                "def compute_metrics(y_true, y_pred, y_prob=None, num_classes=None):\n",
                "    y_true = np.asarray(y_true).ravel()\n",
                "    y_pred = np.asarray(y_pred).ravel()\n",
                "    if num_classes is None:\n",
                "        num_classes = len(np.unique(y_true))\n",
                "    res = {\n",
                "        \"accuracy\": float(accuracy_score(y_true, y_pred)),\n",
                "        \"balanced_accuracy\": float(balanced_accuracy_score(y_true, y_pred)),\n",
                "        \"macro_f1\": float(f1_score(y_true, y_pred, average=\"macro\", zero_division=0)),\n",
                "    }\n",
                "    if y_prob is not None:\n",
                "        y_prob = np.asarray(y_prob)\n",
                "        try:\n",
                "            if num_classes == 2:\n",
                "                prob_col = y_prob[:, 1] if y_prob.ndim == 2 and y_prob.shape[1] >= 2 else y_prob.ravel()\n",
                "                res[\"macro_auroc\"] = float(roc_auc_score(y_true, prob_col))\n",
                "                res[\"macro_auprc\"] = float(average_precision_score(y_true, prob_col))\n",
                "            else:\n",
                "                y_bin = label_binarize(y_true, classes=list(range(num_classes)))\n",
                "                res[\"macro_auroc\"] = float(roc_auc_score(y_bin, y_prob, average=\"macro\", multi_class=\"ovr\"))\n",
                "                res[\"macro_auprc\"] = float(average_precision_score(y_bin, y_prob, average=\"macro\"))\n",
                "        except Exception:\n",
                "            res[\"macro_auroc\"] = float(\"nan\")\n",
                "            res[\"macro_auprc\"] = float(\"nan\")\n",
                "    else:\n",
                "        res[\"macro_auroc\"] = float(\"nan\")\n",
                "        res[\"macro_auprc\"] = float(\"nan\")\n",
                "    return res"
            ],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# 4. Fast DataLoader & GPU-Resized Dual-Encoder Wrapper (Bilinear, antialias=False)\n",
                "class NpzImageDataset(Dataset):\n",
                "    def __init__(self, images_arr):\n",
                "        self.images = images_arr\n\n",
                "    def __len__(self):\n",
                "        return len(self.images)\n\n",
                "    def __getitem__(self, idx):\n",
                "        img = self.images[idx]\n",
                "        if img.ndim == 2:\n",
                "            img = np.repeat(img[..., np.newaxis], 3, axis=-1)\n",
                "        elif img.shape[-1] == 1:\n",
                "            img = np.repeat(img, 3, axis=-1)\n",
                "        return torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1)\n\n\n",
                "class FastDualEncoderWrapper:\n",
                "    def __init__(self, model_id, device=\"cuda\"):\n",
                "        self.model_id = model_id\n",
                "        self.device = device\n",
                "        if torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8:\n",
                "            self.dtype = torch.bfloat16\n",
                "        elif torch.cuda.is_available():\n",
                "            self.dtype = torch.float16\n",
                "        else:\n",
                "            self.dtype = torch.float32\n\n",
                "        print(f\"[*] Loading {model_id} on {device} ({self.dtype})...\")\n",
                "        self.processor = AutoProcessor.from_pretrained(model_id)\n",
                "        self.model = AutoModel.from_pretrained(\n",
                "            model_id, torch_dtype=self.dtype, low_cpu_mem_usage=True\n",
                "        ).to(self.device)\n",
                "        self.model.eval()\n\n",
                "        # Extract native SigLIP logit_scale and logit_bias\n",
                "        ls = getattr(self.model, \"logit_scale\", None)\n",
                "        lb = getattr(self.model, \"logit_bias\", None)\n",
                "        self.logit_scale = float(ls.detach().cpu().item()) if ls is not None else float(np.log(100.0))\n",
                "        self.logit_bias = float(lb.detach().cpu().item()) if lb is not None else 0.0\n\n",
                "        img_proc = self.processor.image_processor\n",
                "        size_cfg = getattr(img_proc, \"size\", {})\n",
                "        self.image_size = size_cfg.get(\"height\", 448 if \"448\" in model_id else 384)\n",
                "        mean = getattr(img_proc, \"image_mean\", [0.5, 0.5, 0.5])\n",
                "        std = getattr(img_proc, \"image_std\", [0.5, 0.5, 0.5])\n",
                "        self.mean = torch.tensor(mean, device=self.device, dtype=torch.float32).view(1, 3, 1, 1)\n",
                "        self.std = torch.tensor(std, device=self.device, dtype=torch.float32).view(1, 3, 1, 1)\n",
                "        print(f\"[OK] Target: {self.image_size}x{self.image_size} (bilinear) | logit_scale={self.logit_scale:.4f}, logit_bias={self.logit_bias:.4f}\")\n\n",
                "    @torch.inference_mode()\n",
                "    def encode_images_array(self, images_arr, batch_size=128, num_workers=4):\n",
                "        ds = NpzImageDataset(images_arr)\n",
                "        loader = DataLoader(\n",
                "            ds, batch_size=batch_size, shuffle=False,\n",
                "            num_workers=num_workers, pin_memory=(self.device == \"cuda\"),\n",
                "            persistent_workers=(num_workers > 0),\n",
                "        )\n",
                "        all_features = []\n",
                "        for imgs_u8 in loader:\n",
                "            x = imgs_u8.to(self.device, non_blocking=True).float() / 255.0\n",
                "            if x.shape[-2] != self.image_size or x.shape[-1] != self.image_size:\n",
                "                x = F.interpolate(\n",
                "                    x, size=(self.image_size, self.image_size),\n",
                "                    mode=\"bilinear\", align_corners=False, antialias=False,\n",
                "                )\n",
                "            x = ((x - self.mean) / self.std).to(self.dtype)\n",
                "            if hasattr(self.model, \"get_image_features\"):\n",
                "                feats = self.model.get_image_features(pixel_values=x)\n",
                "            else:\n",
                "                feats = self.model.vision_model(pixel_values=x)[1]\n",
                "            if hasattr(feats, \"pooler_output\"):\n",
                "                feats = feats.pooler_output\n",
                "            all_features.append(F.normalize(feats.float(), p=2, dim=-1).cpu())\n",
                "        return torch.cat(all_features, dim=0)\n\n",
                "    @torch.inference_mode()\n",
                "    def encode_text(self, text_list):\n",
                "        inputs = self.processor(\n",
                "            text=text_list, padding=\"max_length\", truncation=True, max_length=64, return_tensors=\"pt\"\n",
                "        ).to(self.device)\n",
                "        if hasattr(self.model, \"get_text_features\"):\n",
                "            feats = self.model.get_text_features(**inputs)\n",
                "        else:\n",
                "            feats = self.model.text_model(**inputs)[1]\n",
                "        if hasattr(feats, \"pooler_output\"):\n",
                "            feats = feats.pooler_output\n",
                "        return F.normalize(feats.float(), p=2, dim=-1)"
            ],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# 5. Official Google Prompts, Sigmoid Zero-Shot & Expanded Linear Probe\n",
                "DATASET_CLASS_PROMPTS = {\n",
                "    \"pneumoniamnist\": [\n",
                "        [\"Chest X-ray with clear lung fields and no acute disease\", \"normal chest radiograph without pneumonia\"],\n",
                "        [\"Chest X-ray showing focal consolidation indicative of pneumonia\", \"chest radiograph with lung opacity consistent with pneumonia\"],\n",
                "    ],\n",
                "    \"dermamnist\": [\n",
                "        [c, f\"a dermatoscopic photograph showing {c}\", f\"a clinical photograph of a skin lesion showing features characteristic of {c}\"]\n",
                "        for c in [\"actinic keratosis\", \"basal cell carcinoma\", \"benign keratosis\", \"dermatofibroma\", \"melanocytic nevus\", \"melanoma\", \"vascular lesion\"]\n",
                "    ],\n",
                "    \"bloodmnist\": [\n",
                "        [f\"peripheral blood smear microscopy image showing a {c}\", f\"stained blood cell micrograph of {c}\"]\n",
                "        for c in [\"basophil\", \"eosinophil\", \"erythroblast\", \"immature granulocyte\", \"lymphocyte\", \"monocyte\", \"neutrophil\", \"platelet\"]\n",
                "    ],\n",
                "    \"retinamnist\": [\n",
                "        [\"diabetic retinopathy severity: none\"],\n",
                "        [\"diabetic retinopathy severity: mild\"],\n",
                "        [\"diabetic retinopathy severity: moderate\"],\n",
                "        [\"diabetic retinopathy severity: severe\"],\n",
                "        [\"diabetic retinopathy severity: proliferative\"],\n",
                "    ],\n",
                "}\n\n",
                "def build_classifier_from_prompts(wrapper, per_class_prompts):\n",
                "    embeddings = []\n",
                "    for prompts in per_class_prompts:\n",
                "        p_feats = wrapper.encode_text(prompts)\n",
                "        embeddings.append(F.normalize(p_feats.mean(dim=0), p=2, dim=-1))\n",
                "    return torch.stack(embeddings, dim=0)\n\n",
                "def evaluate_zero_shot_sigmoid(image_embeddings, text_classifier, y_true, logit_scale, logit_bias):\n",
                "    image_embeddings = image_embeddings.to(text_classifier.device).float()\n",
                "    sims = torch.matmul(image_embeddings, text_classifier.float().T)\n",
                "    logits = sims * float(np.exp(logit_scale)) + float(logit_bias)\n",
                "    probs = torch.sigmoid(logits)\n",
                "    y_pred = torch.argmax(logits, dim=-1).cpu().numpy()\n",
                "    y_prob = probs.cpu().numpy()\n",
                "    return compute_metrics(y_true, y_pred, y_prob, num_classes=text_classifier.shape[0]), y_pred, y_prob\n\n",
                "def train_linear_probe(X_train, y_train, X_val, y_val, X_test, y_test, C_grid=[1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0, 10000.0]):\n",
                "    best_score = -1.0\n",
                "    best_clf = None\n",
                "    num_classes = len(np.unique(np.concatenate([y_train, y_val, y_test])))\n",
                "    for c in C_grid:\n",
                "        clf = LogisticRegression(C=c, max_iter=1000, solver=\"lbfgs\", random_state=42)\n",
                "        clf.fit(X_train, y_train)\n",
                "        val_bacc = compute_metrics(\n",
                "            y_val, clf.predict(X_val), clf.predict_proba(X_val), num_classes=num_classes\n",
                "        )[\"balanced_accuracy\"]\n",
                "        if val_bacc > best_score:\n",
                "            best_score = val_bacc\n",
                "            best_clf = clf\n",
                "    test_metrics = compute_metrics(\n",
                "        y_test, best_clf.predict(X_test), best_clf.predict_proba(X_test), num_classes=num_classes\n",
                "    )\n",
                "    test_metrics[\"best_C\"] = best_clf.C\n",
                "    return test_metrics, best_clf\n\n",
                "def run_few_shot_probing(X_train, y_train, X_test, y_test, shots=[1, 5, 10, 20], seeds=[42, 43, 44, 45, 46]):\n",
                "    classes = np.unique(y_train)\n",
                "    results = {}\n",
                "    for k in shots:\n",
                "        bacc_list, auroc_list = [], []\n",
                "        for seed in seeds:\n",
                "            rng = np.random.RandomState(seed)\n",
                "            idx = []\n",
                "            for c in classes:\n",
                "                c_idx = np.where(y_train == c)[0]\n",
                "                idx.extend(rng.choice(c_idx, size=min(k, len(c_idx)), replace=False))\n",
                "            clf = LogisticRegression(C=10.0, max_iter=1000, solver=\"lbfgs\", random_state=seed)\n",
                "            clf.fit(X_train[idx], y_train[idx])\n",
                "            m = compute_metrics(y_test, clf.predict(X_test), clf.predict_proba(X_test), num_classes=len(classes))\n",
                "            bacc_list.append(m[\"balanced_accuracy\"])\n",
                "            if not np.isnan(m[\"macro_auroc\"]):\n",
                "                auroc_list.append(m[\"macro_auroc\"])\n",
                "        results[str(k)] = {\n",
                "            \"bacc_mean\": float(np.mean(bacc_list)), \"bacc_std\": float(np.std(bacc_list)),\n",
                "            \"auroc_mean\": float(np.mean(auroc_list)) if auroc_list else float(\"nan\"),\n",
                "            \"auroc_std\": float(np.std(auroc_list)) if auroc_list else float(\"nan\"),\n",
                "        }\n",
                "    return results"
            ],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# 6. Dataset Locator (100% Full Splits, Excluding pathmnist)\n",
                "DATASET_MODALITIES = {\n",
                "    \"pneumoniamnist\": \"radiology\",\n",
                "    \"dermamnist\": \"dermatology\",\n",
                "    \"bloodmnist\": \"hematology\",\n",
                "    \"retinamnist\": \"ophthalmology\",\n",
                "}\n\n",
                "npz_candidates = glob.glob(\"/kaggle/input/**/*.npz\", recursive=True)\n",
                "if npz_candidates:\n",
                "    DATASET_DIR = Path(npz_candidates[0]).parent\n",
                "    print(f\"[*] Found MedMNIST dataset mounted at: {DATASET_DIR}\")\n",
                "else:\n",
                "    DATASET_DIR = Path(\"./medmnist_data\")\n",
                "    DATASET_DIR.mkdir(parents=True, exist_ok=True)\n",
                "    base_hf_url = \"https://huggingface.co/datasets/albertvillanova/medmnist-v2/resolve/main/data\"\n",
                "    for ds in DATASET_MODALITIES.keys():\n",
                "        dst = DATASET_DIR / f\"{ds}.npz\"\n",
                "        if not dst.exists():\n",
                "            urllib.request.urlretrieve(f\"{base_hf_url}/{ds}.npz\", dst)"
            ],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                f"# 7. Execute Remediated Benchmark for {display_name}\n",
                "os.makedirs(\"/kaggle/working/output\", exist_ok=True)\n",
                f"MODEL_NAME = \"{display_name}\"\n",
                f"MODEL_KEY = \"{model_key}\"\n",
                f"MODEL_ID = \"{model_id}\"\n\n",
                "wrapper = FastDualEncoderWrapper(MODEL_ID, device=device)\n",
                "results = []\n",
                "few_shot_all = {}\n\n",
                "for ds_name, modality in DATASET_MODALITIES.items():\n",
                "    npz_file = DATASET_DIR / f\"{ds_name}.npz\"\n",
                "    if not npz_file.exists():\n",
                "        npz_file = DATASET_DIR / f\"{ds_name}_224.npz\"\n",
                "    if not npz_file.exists():\n",
                "        continue\n\n",
                "    data = np.load(npz_file)\n",
                "    tr_imgs, y_train = data[\"train_images\"], data[\"train_labels\"].ravel()\n",
                "    va_imgs, y_val = data[\"val_images\"], data[\"val_labels\"].ravel()\n",
                "    te_imgs, y_test = data[\"test_images\"], data[\"test_labels\"].ravel()\n\n",
                "    print(f\"\\n[*] Benchmarking {ds_name} ({modality}) | Train={len(tr_imgs)}, Val={len(va_imgs)}, Test={len(te_imgs)}\")\n",
                "    t0 = time.time()\n",
                "    X_train = wrapper.encode_images_array(tr_imgs, batch_size=128, num_workers=4).numpy()\n",
                "    X_val = wrapper.encode_images_array(va_imgs, batch_size=128, num_workers=4).numpy()\n",
                "    X_test = wrapper.encode_images_array(te_imgs, batch_size=128, num_workers=4).numpy()\n",
                "    print(f\"    -> Bilinear GPU extraction finished in {time.time() - t0:.1f}s\")\n\n",
                "    np.savez_compressed(\n",
                "        f\"/kaggle/working/output/{MODEL_KEY}_{ds_name}_v2_embeddings.npz\",\n",
                "        X_train=X_train, y_train=y_train, X_val=X_val, y_val=y_val, X_test=X_test, y_test=y_test,\n",
                "    )\n\n",
                "    clf_med = build_classifier_from_prompts(wrapper, DATASET_CLASS_PROMPTS[ds_name])\n",
                "    m_zs, _, _ = evaluate_zero_shot_sigmoid(torch.from_numpy(X_test), clf_med, y_test, wrapper.logit_scale, wrapper.logit_bias)\n",
                "    print(f\"    -> Zero-Shot Sigmoid: BACC={m_zs['balanced_accuracy']:.4f} | AUROC={m_zs['macro_auroc']:.4f}\")\n\n",
                "    m_lp, _ = train_linear_probe(X_train, y_train, X_val, y_val, X_test, y_test)\n",
                "    print(f\"    -> Linear Probe (C={m_lp['best_C']}): BACC={m_lp['balanced_accuracy']:.4f} | AUROC={m_lp['macro_auroc']:.4f} | F1={m_lp['macro_f1']:.4f}\")\n\n",
                "    fs_res = run_few_shot_probing(X_train, y_train, X_test, y_test)\n",
                "    few_shot_all[ds_name] = fs_res\n\n",
                "    results.append({\n",
                "        \"Model\": MODEL_NAME, \"Dataset\": ds_name, \"Modality\": modality,\n",
                "        \"Train_N\": len(y_train), \"Test_N\": len(y_test),\n",
                "        \"ZS_Medical_BACC\": m_zs[\"balanced_accuracy\"], \"ZS_Medical_AUROC\": m_zs[\"macro_auroc\"],\n",
                "        \"LP_BACC\": m_lp[\"balanced_accuracy\"], \"LP_AUROC\": m_lp[\"macro_auroc\"],\n",
                "        \"LP_AUPRC\": m_lp[\"macro_auprc\"], \"LP_F1\": m_lp[\"macro_f1\"], \"Best_C\": m_lp[\"best_C\"],\n",
                "    })\n\n",
                "df_res = pd.DataFrame(results)\n",
                "df_res.to_csv(f\"/kaggle/working/output/results_{MODEL_KEY}_v2.csv\", index=False)\n",
                "with open(f\"/kaggle/working/output/few_shot_{MODEL_KEY}_v2.json\", \"w\") as f:\n",
                "    json.dump(few_shot_all, f, indent=2)\n",
                "display(df_res)\n",
                "print(\"[SUCCESS] V2 MedMNIST outputs exported!\")"
            ],
        },
    ]

    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.10.12"},
        },
        "nbformat": 4,
        "nbformat_minor": 4,
    }


def main():
    base_dir = Path("D:/Uni_Materials/TGMT/DIVP-Project/notebooks")
    for model_key, cfg in MODELS_CONFIG.items():
        out_dir = base_dir / model_key
        out_dir.mkdir(parents=True, exist_ok=True)
        nb_path = out_dir / cfg["nb_filename"]
        with open(nb_path, "w", encoding="utf-8") as f:
            json.dump(build_notebook(model_key, cfg), f, indent=2)
        meta = {
            "id": cfg["kernel_id"],
            "title": cfg["kernel_title"],
            "code_file": cfg["nb_filename"],
            "language": "python",
            "kernel_type": "notebook",
            "is_private": "true",
            "enable_gpu": "true",
            "enable_tpu": "false",
            "enable_internet": "true",
            "dataset_sources": ["todatto/medmnist-v2-suite"],
            "competition_sources": [],
            "kernel_sources": [],
            "model_sources": [],
        }
        with open(out_dir / "kernel-metadata.json", "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)
        print(f"[OK] Regenerated {nb_path}")


if __name__ == "__main__":
    main()
