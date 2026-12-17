"""
Downloads and extracts the Kaggle Credit Card Fraud Detection dataset (creditcard.csv)
and ensures the standard CSV header is present.
Total: 284,807 transactions, 492 fraud cases (~0.173% fraud rate).
"""

import os
import time
import urllib.request
import zipfile

HEADER = (
    "Time,V1,V2,V3,V4,V5,V6,V7,V8,V9,V10,V11,V12,V13,V14,V15,V16,V17,V18,"
    "V19,V20,V21,V22,V23,V24,V25,V26,V27,V28,Amount,Class\n"
)


def ensure_header(csv_path):
    """Prepends the standard Kaggle header if the downloaded mirror omitted it."""
    with open(csv_path, "r", encoding="utf-8") as f:
        first_line = f.readline()
    if not first_line.startswith("Time,"):
        print("[Dataset] Prepending standard Kaggle header to creditcard.csv...")
        with open(csv_path, "r", encoding="utf-8") as f:
            content = f.read()
        with open(csv_path, "w", encoding="utf-8") as f:
            f.write(HEADER + content)


def download_and_extract_kaggle_dataset():
    data_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
    os.makedirs(data_dir, exist_ok=True)

    csv_target = os.path.join(data_dir, "creditcard.csv")
    zip_target = os.path.join(data_dir, "creditcard.csv.zip")

    if os.path.exists(csv_target):
        ensure_header(csv_target)
        size_mb = os.path.getsize(csv_target) / (1024 * 1024)
        print(f"[Dataset] Found existing creditcard.csv ({size_mb:.2f} MB).")
        return csv_target

    url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/creditcard.csv.zip"
    print(f"[Dataset] Downloading creditcard.csv.zip from {url}...")
    start_time = time.time()

    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=120) as resp, open(zip_target, "wb") as out_file:
        while True:
            chunk = resp.read(65536)
            if not chunk:
                break
            out_file.write(chunk)

    print(f"[Dataset] Download complete in {time.time() - start_time:.1f}s. Extracting...")
    with zipfile.ZipFile(zip_target, "r") as zf:
        zf.extractall(data_dir)

    if os.path.exists(zip_target):
        os.remove(zip_target)

    ensure_header(csv_target)
    size_mb = os.path.getsize(csv_target) / (1024 * 1024)
    print(f"[Dataset] Ready: {csv_target} ({size_mb:.2f} MB)")
    return csv_target


if __name__ == "__main__":
    download_and_extract_kaggle_dataset()
