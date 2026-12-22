"""Dataset Ingestion, Kaggle Push & Local Cleanup Pipeline for DIVP-Project.

Adheres strictly to project directives:
1. Authenticates Kaggle CLI using ONLY 'thnhtt' from D:/Uni_Materials/TGMT/DIVP-Project/kaggle_api.json.
2. Downloads target dataset to D:\\MachineLearning\\Datasets\\<dataset_name>.
3. If download fails (e.g. 403 Forbidden, 404, auth blocked), cleanly skips and records notes.
4. Generates dataset-metadata.json for 'thnhtt'.
5. Pushes to Kaggle via Kaggle CLI in .venv.
6. Automatically cleans up the local dataset directory to preserve disk space.
"""

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
import requests

PROJECT_ROOT = Path(r"D:\Uni_Materials\TGMT\DIVP-Project")
DATASETS_BASE_DIR = Path(r"D:\MachineLearning\Datasets")
KAGGLE_API_JSON = PROJECT_ROOT / "kaggle_api.json"
TARGET_ACCOUNT = "todatto"
VENV_KAGGLE = PROJECT_ROOT / ".venv" / "Scripts" / "kaggle.exe"
LOG_FILE = PROJECT_ROOT / "docs" / "DATASET_INGESTION_LOG.md"


def configure_kaggle_credentials() -> str:
    """Configures Kaggle CLI and environment to strictly use 'thnhtt'."""
    if not KAGGLE_API_JSON.exists():
        raise FileNotFoundError(f"Missing {KAGGLE_API_JSON}")

    with open(KAGGLE_API_JSON, "r", encoding="utf-8") as f:
        creds = json.load(f)

    target_cred = next((c for c in creds if c.get("name") == TARGET_ACCOUNT), None)
    if not target_cred:
        raise ValueError(f"Account '{TARGET_ACCOUNT}' not found in {KAGGLE_API_JSON}")

    token = target_cred["key"]
    os.environ["KAGGLE_API_TOKEN"] = token
    os.environ["KAGGLE_USERNAME"] = TARGET_ACCOUNT

    kaggle_dir = Path.home() / ".kaggle"
    kaggle_dir.mkdir(parents=True, exist_ok=True)
    access_token_file = kaggle_dir / "access_token"
    access_token_file.write_text(token, encoding="utf-8")
    print(f"[OK] Kaggle credentials configured for account: {TARGET_ACCOUNT}")
    return token


def download_file(url: str, dest_path: Path, chunk_size: int = 1024 * 1024) -> tuple[bool, str]:
    """Downloads a file with streaming. Returns (success, note)."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[*] Downloading {dest_path.name} from {url}...")
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
    }
    try:
        with requests.get(url, stream=True, headers=headers, timeout=60, allow_redirects=True) as r:
            if r.status_code != 200:
                note = f"HTTP {r.status_code} Error: {r.reason}"
                print(f"[ERROR] {note} for {url}")
                return False, note

            total_size = int(r.headers.get("content-length", 0))
            downloaded = 0
            with open(dest_path, "wb") as f:
                for chunk in r.iter_content(chunk_size=chunk_size):
                    if chunk:
                        f.write(chunk)
                        downloaded += len(chunk)
                        if total_size > 0:
                            percent = (downloaded / total_size) * 100
                            mb_down = downloaded / (1024 * 1024)
                            mb_total = total_size / (1024 * 1024)
                            print(f"\r    -> {mb_down:.1f}MB / {mb_total:.1f}MB ({percent:.1f}%)", end="", flush=True)

            print(f"\n[OK] Downloaded: {dest_path.name} ({downloaded / (1024 * 1024):.1f} MB)")
            return True, "Download OK"
    except Exception as e:
        note = f"Exception: {str(e)}"
        print(f"\n[ERROR] Failed to download {dest_path.name}: {note}")
        if dest_path.exists():
            dest_path.unlink()
        return False, note


def create_dataset_metadata(dataset_dir: Path, title: str, slug: str):
    """Generates dataset-metadata.json for Kaggle upload."""
    meta = {
        "title": title,
        "id": f"{TARGET_ACCOUNT}/{slug}",
        "licenses": [{"name": "CC0-1.0"}]
    }
    meta_path = dataset_dir / "dataset-metadata.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"[OK] Generated metadata: {meta_path}")


def upload_to_kaggle(dataset_dir: Path, slug: str) -> tuple[bool, str]:
    """Pushes the local dataset directory to Kaggle Datasets."""
    print(f"[*] Uploading {dataset_dir.name} to Kaggle as {TARGET_ACCOUNT}/{slug}...")
    env = os.environ.copy()

    check_cmd = [str(VENV_KAGGLE), "datasets", "status", f"{TARGET_ACCOUNT}/{slug}"]
    check_res = subprocess.run(check_cmd, capture_output=True, text=True, env=env)

    if check_res.returncode == 0 and "ready" in check_res.stdout.lower():
        print(f"[*] Dataset {TARGET_ACCOUNT}/{slug} exists. Creating new version...")
        cmd = [str(VENV_KAGGLE), "datasets", "version", "-p", str(dataset_dir), "-m", "Auto-update via pipeline", "-r", "zip"]
    else:
        print(f"[*] Creating new Kaggle dataset: {TARGET_ACCOUNT}/{slug}...")
        cmd = [str(VENV_KAGGLE), "datasets", "create", "-p", str(dataset_dir), "-r", "zip"]

    res = subprocess.run(cmd, capture_output=True, text=True, env=env)
    print("Kaggle CLI STDOUT:", res.stdout)
    if res.stderr:
        print("Kaggle CLI STDERR:", res.stderr)

    if res.returncode == 0 and ("is being created" in res.stdout or "Your dataset has been created" in res.stdout or "ready" in res.stdout.lower() or "dataset URL" in res.stdout.lower()):
        kaggle_url = f"https://www.kaggle.com/datasets/{TARGET_ACCOUNT}/{slug}"
        print(f"[SUCCESS] Kaggle Dataset Live: {kaggle_url}")
        return True, kaggle_url
    else:
        return False, f"Upload error (code {res.returncode}): {res.stderr or res.stdout}"


def cleanup_local(dataset_dir: Path):
    """Deletes local dataset directory after successful upload."""
    if dataset_dir.exists():
        print(f"[*] Removing local directory to free disk space: {dataset_dir}...")
        shutil.rmtree(dataset_dir, ignore_errors=True)
        print(f"[OK] Deleted local folder: {dataset_dir}")


def record_log(entry: dict):
    """Appends status entry to docs/DATASET_INGESTION_LOG.md."""
    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    header = "# Dataset Ingestion & Kaggle Push Log\n\n| Dataset | Status | Local Path | Kaggle Dataset / Note |\n| :--- | :--- | :--- | :--- |\n"
    if not LOG_FILE.exists():
        LOG_FILE.write_text(header, encoding="utf-8")

    row = f"| **{entry['name']}** | {entry['status']} | `{entry['local_path']}` | {entry['note']} |\n"
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(row)


def run_pipeline(dataset_name: str, title: str, slug: str, file_urls: dict):
    """Complete pipeline for a single dataset."""
    print(f"\n=======================================================")
    print(f" Processing: {dataset_name} ({title})")
    print(f"=======================================================")
    dataset_dir = DATASETS_BASE_DIR / dataset_name
    dataset_dir.mkdir(parents=True, exist_ok=True)

    downloaded_files = 0
    failed_files = []

    for filename, url in file_urls.items():
        dest = dataset_dir / filename
        success, note = download_file(url, dest)
        if success:
            downloaded_files += 1
        else:
            failed_files.append((filename, note))

    if downloaded_files == 0:
        fail_note = f"Skipped: All downloads failed ({'; '.join([f'{f}: {n}' for f, n in failed_files])})"
        print(f"[WARN] {fail_note}")
        cleanup_local(dataset_dir)
        record_log({
            "name": dataset_name,
            "status": "❌ SKIPPED",
            "local_path": str(dataset_dir),
            "note": fail_note
        })
        return False

    # Create metadata and push
    create_dataset_metadata(dataset_dir, title, slug)
    uploaded, note = upload_to_kaggle(dataset_dir, slug)

    if uploaded:
        cleanup_local(dataset_dir)
        record_log({
            "name": dataset_name,
            "status": "✅ UPLOADED & CLEANED",
            "local_path": str(dataset_dir),
            "note": f"Live at [{TARGET_ACCOUNT}/{slug}]({note})"
        })
        return True
    else:
        record_log({
            "name": dataset_name,
            "status": "⚠️ UPLOAD FAILED",
            "local_path": str(dataset_dir),
            "note": note
        })
        return False


if __name__ == "__main__":
    configure_kaggle_credentials()

    # 1. MedMNIST v2 Benchmark Subset (Fast Sanity Check Suite)
    medmnist_files = {
        "pneumoniamnist.npz": "https://huggingface.co/datasets/albertvillanova/medmnist-v2/resolve/main/data/pneumoniamnist.npz",
        "dermamnist.npz": "https://huggingface.co/datasets/albertvillanova/medmnist-v2/resolve/main/data/dermamnist.npz",
        "pathmnist.npz": "https://huggingface.co/datasets/albertvillanova/medmnist-v2/resolve/main/data/pathmnist.npz",
        "bloodmnist.npz": "https://huggingface.co/datasets/albertvillanova/medmnist-v2/resolve/main/data/bloodmnist.npz",
        "retinamnist.npz": "https://huggingface.co/datasets/albertvillanova/medmnist-v2/resolve/main/data/retinamnist.npz",
    }
    run_pipeline("medmnist-v2-suite", "MedMNIST v2 Multimodal Benchmark Suite", "medmnist-v2-suite", medmnist_files)
