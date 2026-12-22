import json
from pathlib import Path

MODELS_CONFIG = {
    "highres_w3_siglip_400m": {
        "display_name": "SigLIP-400M",
        "model_key": "siglip_400m",
        "model_id": "google/siglip-so400m-patch14-384",
        "kernel_id": "todatto/highres-w3-siglip-400m-benchmark",
        "kernel_title": "HighRes W3 SigLIP-400M Benchmark",
        "nb_filename": "kaggle_highres_w3_siglip_400m.ipynb",
        "is_gated": False,
    },
    "highres_w3_medsiglip": {
        "display_name": "MedSigLIP",
        "model_key": "medsiglip",
        "model_id": "google/medsiglip-448",
        "kernel_id": "todatto/highres-w3-medsiglip-benchmark",
        "kernel_title": "HighRes W3 MedSigLIP Benchmark",
        "nb_filename": "kaggle_highres_w3_medsiglip.ipynb",
        "is_gated": True,
    },
}

COMPETITION_SOURCES = [
    "rsna-pneumonia-detection-challenge",
]


def build_notebook(cfg: dict) -> dict:
    display_name = cfg["display_name"]
    model_key = cfg["model_key"]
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
                f"# {display_name} Wave 3 RSNA Original DICOM Benchmark (v2 Remediation)\n",
                f"Model: `{model_id}`\n\n",
                "- **Clean Source**: Original competition DICOMs (`rsna-pneumonia-detection-challenge`) via `pydicom` (eliminates shortcut artifacts).\n",
                "- **Bilinear Resize (`antialias=False`)** + **Native SigLIP Sigmoid Scoring** (`logit_scale`, `logit_bias`).\n",
                "- **Official ELIXR/MedSigLIP Radiology Prompts** + **Expanded `C_grid`** up to `10000.0`."
            ],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# 1. Environment Setup\n",
                "!pip install -q \"transformers>=4.40.0\" accelerate scikit-learn pydicom\n\n",
                "import os, glob, json, time\n",
                "from pathlib import Path\n",
                "import numpy as np\n",
                "import pandas as pd\n",
                "import pydicom\n",
                "from PIL import Image\n\n",
                "import torch\n",
                "import torch.nn.functional as F\n",
                "from torch.utils.data import Dataset, DataLoader\n",
                "from transformers import AutoModel, AutoProcessor\n",
                "from sklearn.linear_model import LogisticRegression\n",
                "from sklearn.model_selection import StratifiedShuffleSplit\n",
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
                "# 4. Original DICOM Dataset & Bilinear GPU Wrapper\n",
                "class DicomPathDataset(Dataset):\n",
                "    def __init__(self, dcm_paths, pre_size=512):\n",
                "        self.dcm_paths = dcm_paths\n",
                "        self.pre_size = pre_size\n\n",
                "    def __len__(self):\n",
                "        return len(self.dcm_paths)\n\n",
                "    def __getitem__(self, idx):\n",
                "        ds = pydicom.dcmread(self.dcm_paths[idx])\n",
                "        arr = ds.pixel_array.astype(np.float32)\n",
                "        if getattr(ds, \"PhotometricInterpretation\", \"\") == \"MONOCHROME1\":\n",
                "            arr = arr.max() - arr\n",
                "        a_min, a_max = arr.min(), arr.max()\n",
                "        if a_max > a_min:\n",
                "            arr = (arr - a_min) / (a_max - a_min) * 255.0\n",
                "        else:\n",
                "            arr = np.zeros_like(arr)\n",
                "        img = Image.fromarray(arr.astype(np.uint8)).convert(\"RGB\")\n",
                "        if img.size != (self.pre_size, self.pre_size):\n",
                "            img = img.resize((self.pre_size, self.pre_size), Image.BILINEAR)\n",
                "        rgb = np.asarray(img, dtype=np.uint8)\n",
                "        return torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1)\n\n\n",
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
                "    def encode_dicom_paths(self, dcm_paths, batch_size=64, num_workers=4):\n",
                "        ds = DicomPathDataset(dcm_paths, pre_size=512)\n",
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
                "# 5. Original RSNA DICOM Loader & Stratified 70/15/15 Split\n",
                "def load_rsna_original_dicoms():\n",
                "    lbl_files = glob.glob(\"/kaggle/input/**/stage_2_train_labels.csv\", recursive=True)\n",
                "    cls_files = glob.glob(\"/kaggle/input/**/stage_2_detailed_class_info.csv\", recursive=True)\n",
                "    if not lbl_files or not cls_files:\n",
                "        return None\n",
                "    df_lbl = pd.read_csv(lbl_files[0]).drop_duplicates(subset=[\"patientId\"])\n",
                "    df_cls = pd.read_csv(cls_files[0]).drop_duplicates(subset=[\"patientId\"])\n",
                "    df = pd.merge(df_lbl[[\"patientId\", \"Target\"]], df_cls[[\"patientId\", \"class\"]], on=\"patientId\", how=\"inner\")\n\n",
                "    root = Path(lbl_files[0]).parent\n",
                "    dcm_map = {p.stem: str(p) for p in root.rglob(\"*.dcm\") if \"train\" in str(p.parent).lower()}\n",
                "    if not dcm_map:\n",
                "        dcm_map = {p.stem: str(p) for p in root.rglob(\"*.dcm\")}\n\n",
                "    class_map = {\"Normal\": 0, \"No Lung Opacity / Not Normal\": 1, \"Lung Opacity\": 2}\n",
                "    paths, y_bin, y_3cls = [], [], []\n",
                "    for _, r in df.iterrows():\n",
                "        pid, cls_str = str(r[\"patientId\"]), str(r[\"class\"])\n",
                "        if pid in dcm_map and cls_str in class_map:\n",
                "            paths.append(dcm_map[pid]); y_bin.append(int(r[\"Target\"])); y_3cls.append(class_map[cls_str])\n\n",
                "    paths, y_bin, y_3cls = np.asarray(paths), np.asarray(y_bin, dtype=int), np.asarray(y_3cls, dtype=int)\n",
                "    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=42)\n",
                "    train_val_idx, test_idx = next(sss1.split(paths, y_3cls))\n",
                "    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=0.15 / 0.85, random_state=43)\n",
                "    tr_rel, va_rel = next(sss2.split(paths[train_val_idx], y_3cls[train_val_idx]))\n",
                "    tr_idx, va_idx = train_val_idx[tr_rel], train_val_idx[va_rel]\n",
                "    return {\n",
                "        \"paths\": (paths[tr_idx].tolist(), paths[va_idx].tolist(), paths[test_idx].tolist()),\n",
                "        \"y_bin\": (y_bin[tr_idx], y_bin[va_idx], y_bin[test_idx]),\n",
                "        \"y_3cls\": (y_3cls[tr_idx], y_3cls[va_idx], y_3cls[test_idx]),\n",
                "    }"
            ],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# 6. Official ELIXR/MedSigLIP Prompts, Sigmoid Zero-Shot & Linear Probe\n",
                "RSNA_PROMPTS = {\n",
                "    \"rsna_binary\": [\n",
                "        [\"Chest X-ray with clear lung fields and no acute disease\", \"normal chest radiograph without pneumonia\"],\n",
                "        [\"Chest X-ray showing focal consolidation indicative of pneumonia\", \"chest radiograph with lung opacity consistent with pneumonia\"],\n",
                "    ],\n",
                "    \"rsna_3class\": [\n",
                "        [\"Chest X-ray with clear lung fields and no acute disease\", \"normal chest radiograph\"],\n",
                "        [\"abnormal chest X-ray without lung opacity or pneumonia\"],\n",
                "        [\"Chest X-ray showing focal consolidation indicative of pneumonia\", \"chest radiograph with lung opacity\"],\n",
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
                "    best_score, best_clf = -1.0, None\n",
                "    num_classes = len(np.unique(np.concatenate([y_train, y_val, y_test])))\n",
                "    for c in C_grid:\n",
                "        clf = LogisticRegression(C=c, max_iter=1000, solver=\"lbfgs\", random_state=42)\n",
                "        clf.fit(X_train, y_train)\n",
                "        val_bacc = compute_metrics(y_val, clf.predict(X_val), clf.predict_proba(X_val), num_classes=num_classes)[\"balanced_accuracy\"]\n",
                "        if val_bacc > best_score:\n",
                "            best_score, best_clf = val_bacc, clf\n",
                "    test_metrics = compute_metrics(y_test, best_clf.predict(X_test), best_clf.predict_proba(X_test), num_classes=num_classes)\n",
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
                f"# 7. Execute Wave 3 Original DICOM Benchmark for {display_name}\n",
                "os.makedirs(\"/kaggle/working/output\", exist_ok=True)\n",
                f"MODEL_NAME, MODEL_KEY, MODEL_ID = \"{display_name}\", \"{model_key}\", \"{model_id}\"\n",
                "wrapper = FastDualEncoderWrapper(MODEL_ID, device=device)\n",
                "rsna = load_rsna_original_dicoms()\n",
                "if rsna is None:\n",
                "    raise RuntimeError(\"Original RSNA DICOM competition data not found in /kaggle/input!\")\n\n",
                "tr_p, va_p, te_p = rsna[\"paths\"]\n",
                "print(f\"\\n[*] Benchmarking RSNA Original DICOMs | Train={len(tr_p)}, Val={len(va_p)}, Test={len(te_p)}\")\n",
                "t0 = time.time()\n",
                "X_train = wrapper.encode_dicom_paths(tr_p, batch_size=64, num_workers=4).numpy()\n",
                "X_val = wrapper.encode_dicom_paths(va_p, batch_size=64, num_workers=4).numpy()\n",
                "X_test = wrapper.encode_dicom_paths(te_p, batch_size=64, num_workers=4).numpy()\n",
                "print(f\"    -> Bilinear GPU DICOM extraction took {time.time() - t0:.1f}s\")\n\n",
                "y_tr_bin, y_va_bin, y_te_bin = rsna[\"y_bin\"]\n",
                "y_tr_3c, y_va_3c, y_te_3c = rsna[\"y_3cls\"]\n",
                "np.savez_compressed(f\"/kaggle/working/output/w3_{MODEL_KEY}_rsna_v2_embeddings.npz\", X_train=X_train, y_tr_bin=y_tr_bin, y_tr_3c=y_tr_3c, X_val=X_val, y_va_bin=y_va_bin, y_va_3c=y_va_3c, X_test=X_test, y_te_bin=y_te_bin, y_te_3c=y_te_3c)\n\n",
                "TASKS = [\n",
                "    (\"rsna_binary\", y_tr_bin, y_va_bin, y_te_bin),\n",
                "    (\"rsna_3class\", y_tr_3c, y_va_3c, y_te_3c),\n",
                "]\n",
                "results, few_shot_all = [], {}\n",
                "for tname, y_train, y_val, y_test in TASKS:\n",
                "    clf_med = build_classifier_from_prompts(wrapper, RSNA_PROMPTS[tname])\n",
                "    m_zs, _, _ = evaluate_zero_shot_sigmoid(torch.from_numpy(X_test), clf_med, y_test, wrapper.logit_scale, wrapper.logit_bias)\n",
                "    m_lp, _ = train_linear_probe(X_train, y_train, X_val, y_val, X_test, y_test)\n",
                "    fs_res = run_few_shot_probing(X_train, y_train, X_test, y_test)\n",
                "    few_shot_all[tname] = fs_res\n",
                "    print(f\"    -> [{tname}] ZS: BACC={m_zs['balanced_accuracy']:.4f}, AUROC={m_zs['macro_auroc']:.4f} | LP (C={m_lp['best_C']}): BACC={m_lp['balanced_accuracy']:.4f}, AUROC={m_lp['macro_auroc']:.4f}\")\n",
                "    results.append({\n",
                "        \"Model\": MODEL_NAME, \"Dataset\": tname, \"Modality\": \"radiology\",\n",
                "        \"Train_N\": len(y_train), \"Test_N\": len(y_test),\n",
                "        \"ZS_Medical_BACC\": m_zs[\"balanced_accuracy\"], \"ZS_Medical_AUROC\": m_zs[\"macro_auroc\"],\n",
                "        \"LP_BACC\": m_lp[\"balanced_accuracy\"], \"LP_AUROC\": m_lp[\"macro_auroc\"],\n",
                "        \"LP_AUPRC\": m_lp[\"macro_auprc\"], \"LP_F1\": m_lp[\"macro_f1\"], \"Best_C\": m_lp[\"best_C\"],\n",
                "    })\n\n",
                "df_res = pd.DataFrame(results)\n",
                "df_res.to_csv(f\"/kaggle/working/output/w3_results_{MODEL_KEY}_v2.csv\", index=False)\n",
                "with open(f\"/kaggle/working/output/w3_few_shot_{MODEL_KEY}_v2.json\", \"w\") as f:\n",
                "    json.dump(few_shot_all, f, indent=2)\n",
                "display(df_res)\n",
                "print(\"[SUCCESS] V2 Wave 3 outputs exported!\")"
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
    for folder_name, cfg in MODELS_CONFIG.items():
        out_dir = base_dir / folder_name
        out_dir.mkdir(parents=True, exist_ok=True)
        nb_path = out_dir / cfg["nb_filename"]
        with open(nb_path, "w", encoding="utf-8") as f:
            json.dump(build_notebook(cfg), f, indent=2)
        meta = {
            "id": cfg["kernel_id"], "title": cfg["kernel_title"], "code_file": cfg["nb_filename"],
            "language": "python", "kernel_type": "notebook", "is_private": "true",
            "enable_gpu": "true", "enable_tpu": "false", "enable_internet": "true",
            "dataset_sources": [], "competition_sources": COMPETITION_SOURCES, "kernel_sources": [], "model_sources": [],
        }
        with open(out_dir / "kernel-metadata.json", "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)
        print(f"[OK] Regenerated {nb_path}")


if __name__ == "__main__":
    main()
