import json
from pathlib import Path

MODELS_CONFIG = {
    "highres_w1_siglip_400m": {
        "display_name": "SigLIP-400M",
        "model_key": "siglip_400m",
        "model_id": "google/siglip-so400m-patch14-384",
        "kernel_id": "todatto/highres-w1-siglip-400m-benchmark",
        "kernel_title": "HighRes W1 SigLIP-400M Benchmark",
        "nb_filename": "kaggle_highres_w1_siglip_400m.ipynb",
        "is_gated": False,
    },
    "highres_w1_medsiglip": {
        "display_name": "MedSigLIP",
        "model_key": "medsiglip",
        "model_id": "google/medsiglip-448",
        "kernel_id": "todatto/highres-w1-medsiglip-benchmark",
        "kernel_title": "HighRes W1 MedSigLIP Benchmark",
        "nb_filename": "kaggle_highres_w1_medsiglip.ipynb",
        "is_gated": True,
    },
}

DATASET_SOURCES = [
    "mahdavi1202/skin-cancer",
    "ambarish/breakhis",
    "plhalvorsen/kvasir-v2-a-gastrointestinal-tract-dataset",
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
                f"# {display_name} Wave 1 High-Resolution Benchmark (v2 Remediation)\n",
                f"Model: `{model_id}`\n\n",
                "- **Bilinear Resize (`antialias=False`)** matching Google's MedSigLIP evaluation.\n",
                "- **Native SigLIP Sigmoid Scoring** (`logit_scale`, `logit_bias`).\n",
                "- **BreakHis Fixed Split** (guarantees all 8 classes in Train & Test) + **BreakHis Binary (Benign vs Malignant)**.\n",
                "- **Expanded `C_grid`** up to `10000.0`."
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
                "import os, glob, json, time\n",
                "from pathlib import Path\n",
                "import numpy as np\n",
                "import pandas as pd\n",
                "from PIL import Image\n\n",
                "import torch\n",
                "import torch.nn.functional as F\n",
                "from torch.utils.data import Dataset, DataLoader\n",
                "from transformers import AutoModel, AutoProcessor\n",
                "from sklearn.linear_model import LogisticRegression\n",
                "from sklearn.model_selection import StratifiedShuffleSplit, StratifiedGroupKFold\n",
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
                "# 4. High-Res ImagePathDataset & Bilinear GPU Wrapper\n",
                "class ImagePathDataset(Dataset):\n",
                "    def __init__(self, image_paths, pre_size=512):\n",
                "        self.image_paths = image_paths\n",
                "        self.pre_size = pre_size\n\n",
                "    def __len__(self):\n",
                "        return len(self.image_paths)\n\n",
                "    def __getitem__(self, idx):\n",
                "        img = Image.open(self.image_paths[idx]).convert(\"RGB\")\n",
                "        if img.size != (self.pre_size, self.pre_size):\n",
                "            img = img.resize((self.pre_size, self.pre_size), Image.BILINEAR)\n",
                "        arr = np.asarray(img, dtype=np.uint8)\n",
                "        return torch.from_numpy(np.ascontiguousarray(arr)).permute(2, 0, 1)\n\n\n",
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
                "    def encode_image_paths(self, image_paths, batch_size=64, num_workers=4):\n",
                "        ds = ImagePathDataset(image_paths, pre_size=512)\n",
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
                "# 5. Wave 1 Loaders (with Guaranteed All-Class Patient-Grouped Split for BreakHis)\n",
                "def find_input_root(keyword):\n",
                "    for p in glob.glob(\"/kaggle/input/**/*\", recursive=True):\n",
                "        if os.path.isdir(p) and keyword in os.path.basename(p).lower():\n",
                "            return Path(p)\n",
                "    return None\n\n",
                "def split_70_15_15(paths, labels, groups=None, seed=42):\n",
                "    paths = np.asarray(paths)\n",
                "    labels = np.asarray(labels)\n",
                "    num_cls = len(np.unique(labels))\n",
                "    if groups is not None:\n",
                "        groups = np.asarray(groups)\n",
                "        # Search seeds/folds so that all classes appear in train, val, and test\n",
                "        for s in range(seed, seed + 30):\n",
                "            sgkf1 = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=s)\n",
                "            for train_val_idx, test_idx in sgkf1.split(paths, labels, groups):\n",
                "                if len(np.unique(labels[test_idx])) < num_cls:\n",
                "                    continue\n",
                "                sgkf2 = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=s + 100)\n",
                "                for tr_rel, va_rel in sgkf2.split(paths[train_val_idx], labels[train_val_idx], groups[train_val_idx]):\n",
                "                    tr_idx, va_idx = train_val_idx[tr_rel], train_val_idx[va_rel]\n",
                "                    if len(np.unique(labels[tr_idx])) == num_cls and len(np.unique(labels[va_idx])) == num_cls:\n",
                "                        return paths[tr_idx].tolist(), labels[tr_idx], paths[va_idx].tolist(), labels[va_idx], paths[test_idx].tolist(), labels[test_idx]\n",
                "    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=seed)\n",
                "    train_val_idx, test_idx = next(sss1.split(paths, labels))\n",
                "    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=0.15 / 0.85, random_state=seed + 1)\n",
                "    tr_rel, va_rel = next(sss2.split(paths[train_val_idx], labels[train_val_idx]))\n",
                "    tr_idx, va_idx = train_val_idx[tr_rel], train_val_idx[va_rel]\n",
                "    return paths[tr_idx].tolist(), labels[tr_idx], paths[va_idx].tolist(), labels[va_idx], paths[test_idx].tolist(), labels[test_idx]\n\n",
                "def load_pad_ufes_20():\n",
                "    root = find_input_root(\"skin-cancer\")\n",
                "    if root is None: return None\n",
                "    meta_files = list(root.rglob(\"metadata.csv\"))\n",
                "    if not meta_files: return None\n",
                "    df = pd.read_csv(meta_files[0])\n",
                "    img_map = {p.name: str(p) for p in root.rglob(\"*.png\")}\n",
                "    label_map = {\"ACK\": \"actinic keratosis\", \"BCC\": \"basal cell carcinoma\", \"MEL\": \"melanoma\", \"NEV\": \"melanocytic nevus\", \"SCC\": \"squamous cell carcinoma\", \"SEK\": \"seborrheic keratosis\"}\n",
                "    classes = list(label_map.values())\n",
                "    cls_to_idx = {k: i for i, k in enumerate(label_map.keys())}\n",
                "    paths, labels, groups = [], [], []\n",
                "    for _, row in df.iterrows():\n",
                "        img_id, diag = str(row[\"img_id\"]), str(row[\"diagnostic\"])\n",
                "        if img_id in img_map and diag in cls_to_idx:\n",
                "            paths.append(img_map[img_id]); labels.append(cls_to_idx[diag]); groups.append(str(row[\"patient_id\"]))\n",
                "    return {\"classes\": classes, \"splits\": split_70_15_15(paths, labels, groups)}\n\n",
                "def load_breakhis():\n",
                "    root = find_input_root(\"breakhis\")\n",
                "    if root is None: return None\n",
                "    subtype_map = {\n",
                "        \"adenosis\": \"benign adenosis\", \"fibroadenoma\": \"benign fibroadenoma\",\n",
                "        \"phyllodes_tumor\": \"benign phyllodes tumor\", \"tubular_adenoma\": \"benign tubular adenoma\",\n",
                "        \"ductal_carcinoma\": \"malignant ductal carcinoma\", \"lobular_carcinoma\": \"malignant lobular carcinoma\",\n",
                "        \"mucinous_carcinoma\": \"malignant mucinous carcinoma\", \"papillary_carcinoma\": \"malignant papillary carcinoma\",\n",
                "    }\n",
                "    classes = list(subtype_map.values())\n",
                "    key_to_idx = {k: i for i, k in enumerate(subtype_map.keys())}\n",
                "    paths, labels, groups = [], [], []\n",
                "    for p in root.rglob(\"*.png\"):\n",
                "        matched = [k for k in key_to_idx if k in p.parts]\n",
                "        if matched:\n",
                "            k = matched[0]\n",
                "            paths.append(str(p)); labels.append(key_to_idx[k]); groups.append(p.parent.parent.name)\n",
                "    if not paths: return None\n",
                "    return {\"classes\": classes, \"splits\": split_70_15_15(paths, labels, groups)}\n\n",
                "def load_kvasir_v2():\n",
                "    root = find_input_root(\"kvasir\")\n",
                "    if root is None: return None\n",
                "    folder_map = {\n",
                "        \"dyed-lifted-polyps\": \"dyed lifted polyp\", \"dyed-resection-margins\": \"dyed resection margin\",\n",
                "        \"esophagitis\": \"esophagitis\", \"normal-cecum\": \"normal cecum\", \"normal-pylorus\": \"normal pylorus\",\n",
                "        \"normal-z-line\": \"normal z-line\", \"polyps\": \"colorectal polyp\", \"ulcerative-colitis\": \"ulcerative colitis\",\n",
                "    }\n",
                "    classes = list(folder_map.values())\n",
                "    key_to_idx = {k: i for i, k in enumerate(folder_map.keys())}\n",
                "    paths, labels = [], []\n",
                "    for p in root.rglob(\"*.jpg\"):\n",
                "        if p.parent.name in key_to_idx:\n",
                "            paths.append(str(p)); labels.append(key_to_idx[p.parent.name])\n",
                "    if not paths: return None\n",
                "    return {\"classes\": classes, \"splits\": split_70_15_15(paths, labels, groups=None)}"
            ],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# 6. Official Google Prompts, Sigmoid Zero-Shot & Linear Probe\n",
                "def get_prompts(ds_name, classes):\n",
                "    if ds_name == \"pad_ufes_20\":\n",
                "        return [[c, f\"a clinical photograph of a skin lesion showing features characteristic of {c}\"] for c in classes]\n",
                "    elif ds_name == \"breakhis\":\n",
                "        return [[f\"{c} on histopathology slide\", f\"H&E stained breast histopathology tissue section showing {c}\"] for c in classes]\n",
                "    elif ds_name == \"breakhis_binary\":\n",
                "        return [\n",
                "            [\"Benign breast tumor on histopathology slide\", \"H&E stained benign breast tissue without carcinoma\"],\n",
                "            [\"Malignant breast carcinoma on histopathology slide\", \"High-grade invasive breast carcinoma on H&E histopathology slide\"],\n",
                "        ]\n",
                "    else:  # kvasir_v2\n",
                "        return [[f\"endoscopy image showing {c} in the gastrointestinal tract\", f\"gastrointestinal endoscopic view of {c}\"] for c in classes]\n\n",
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
                f"# 7. Execute Wave 1 V2 Benchmark for {display_name}\n",
                "os.makedirs(\"/kaggle/working/output\", exist_ok=True)\n",
                f"MODEL_NAME, MODEL_KEY, MODEL_ID = \"{display_name}\", \"{model_key}\", \"{model_id}\"\n",
                "wrapper = FastDualEncoderWrapper(MODEL_ID, device=device)\n",
                "LOADERS = {\"pad_ufes_20\": (load_pad_ufes_20, \"dermatology_clinical\"), \"breakhis\": (load_breakhis, \"histopathology\"), \"kvasir_v2\": (load_kvasir_v2, \"endoscopy\")}\n",
                "results, few_shot_all = [], {}\n\n",
                "for ds_name, (loader_fn, modality) in LOADERS.items():\n",
                "    bundle = loader_fn()\n",
                "    if bundle is None: continue\n",
                "    tr_p, y_train, va_p, y_val, te_p, y_test = bundle[\"splits\"]\n",
                "    classes = bundle[\"classes\"]\n",
                "    print(f\"\\n[*] Benchmarking {ds_name} | Train={len(tr_p)}, Val={len(va_p)}, Test={len(te_p)} | Test classes={len(np.unique(y_test))}/{len(classes)}\")\n",
                "    t0 = time.time()\n",
                "    X_train = wrapper.encode_image_paths(tr_p, batch_size=64, num_workers=4).numpy()\n",
                "    X_val = wrapper.encode_image_paths(va_p, batch_size=64, num_workers=4).numpy()\n",
                "    X_test = wrapper.encode_image_paths(te_p, batch_size=64, num_workers=4).numpy()\n",
                "    print(f\"    -> Bilinear GPU extraction took {time.time() - t0:.1f}s\")\n\n",
                "    np.savez_compressed(f\"/kaggle/working/output/w1_{MODEL_KEY}_{ds_name}_v2_embeddings.npz\", X_train=X_train, y_train=y_train, X_val=X_val, y_val=y_val, X_test=X_test, y_test=y_test)\n\n",
                "    def eval_task(t_name, y_tr, y_va, y_te, cls_list):\n",
                "        clf_med = build_classifier_from_prompts(wrapper, get_prompts(t_name, cls_list))\n",
                "        m_zs, _, _ = evaluate_zero_shot_sigmoid(torch.from_numpy(X_test), clf_med, y_te, wrapper.logit_scale, wrapper.logit_bias)\n",
                "        m_lp, _ = train_linear_probe(X_train, y_tr, X_val, y_va, X_test, y_te)\n",
                "        fs_res = run_few_shot_probing(X_train, y_tr, X_test, y_te)\n",
                "        few_shot_all[t_name] = fs_res\n",
                "        print(f\"    -> [{t_name}] ZS: BACC={m_zs['balanced_accuracy']:.4f}, AUROC={m_zs['macro_auroc']:.4f} | LP (C={m_lp['best_C']}): BACC={m_lp['balanced_accuracy']:.4f}, AUROC={m_lp['macro_auroc']:.4f}\")\n",
                "        results.append({\n",
                "            \"Model\": MODEL_NAME, \"Dataset\": t_name, \"Modality\": modality,\n",
                "            \"Train_N\": len(y_tr), \"Test_N\": len(y_te),\n",
                "            \"ZS_Medical_BACC\": m_zs[\"balanced_accuracy\"], \"ZS_Medical_AUROC\": m_zs[\"macro_auroc\"],\n",
                "            \"LP_BACC\": m_lp[\"balanced_accuracy\"], \"LP_AUROC\": m_lp[\"macro_auroc\"],\n",
                "            \"LP_AUPRC\": m_lp[\"macro_auprc\"], \"LP_F1\": m_lp[\"macro_f1\"], \"Best_C\": m_lp[\"best_C\"],\n",
                "        })\n\n",
                "    eval_task(ds_name, y_train, y_val, y_test, classes)\n",
                "    if ds_name == \"breakhis\":\n",
                "        # Also evaluate BreakHis Binary (Benign 0-3 vs Malignant 4-7)\n",
                "        eval_task(\"breakhis_binary\", (y_train >= 4).astype(int), (y_val >= 4).astype(int), (y_test >= 4).astype(int), [\"benign\", \"malignant\"])\n\n",
                "df_res = pd.DataFrame(results)\n",
                "df_res.to_csv(f\"/kaggle/working/output/w1_results_{MODEL_KEY}_v2.csv\", index=False)\n",
                "with open(f\"/kaggle/working/output/w1_few_shot_{MODEL_KEY}_v2.json\", \"w\") as f:\n",
                "    json.dump(few_shot_all, f, indent=2)\n",
                "display(df_res)\n",
                "print(\"[SUCCESS] V2 Wave 1 outputs exported!\")"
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
            "dataset_sources": DATASET_SOURCES, "competition_sources": [], "kernel_sources": [], "model_sources": [],
        }
        with open(out_dir / "kernel-metadata.json", "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)
        print(f"[OK] Regenerated {nb_path}")


if __name__ == "__main__":
    main()
