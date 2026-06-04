"""
Batch download LoRA checkpoints for a list of model IDs from S3.
Based on download_lora.py — same credential logic, no interactive prompt.
"""
import boto3
import os
import sys
import configparser

DEST_DIR = "./lora_checkpoints"
CANDIDATES = [
    "pixai-market",
    "pixai-training-outputs",
    "pixai-training-inputs",
]

MODEL_IDS = [
    "1991224148554349023",
    "1989342886163655470",
    "1997164849039242276",
    "2002866821610516295",
    "2004312376128170832",
    "1991427002287173061",
]


def make_client():
    creds_path = os.path.join(os.path.dirname(__file__), ".aws-key")
    if os.path.exists(creds_path):
        cfg = configparser.ConfigParser()
        cfg.read(creds_path)
        section = "default"
        return boto3.client(
            "s3",
            aws_access_key_id=cfg[section]["aws_access_key_id"].strip(),
            aws_secret_access_key=cfg[section]["aws_secret_access_key"].strip(),
            region_name=cfg[section].get("region", "ap-northeast-1").strip(),
        )
    return boto3.client("s3")


def find_bucket_and_keys(s3, model_id):
    prefix = f"pixai-trained-lora/{model_id}"
    for bucket in CANDIDATES:
        try:
            resp = s3.list_objects_v2(Bucket=bucket, Prefix=prefix, MaxKeys=5)
            contents = resp.get("Contents", [])
            if contents:
                # List all keys under prefix
                keys = []
                paginator = s3.get_paginator("list_objects_v2")
                for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
                    for obj in page.get("Contents", []):
                        keys.append((obj["Key"], obj["Size"]))
                return bucket, prefix, keys
        except Exception as e:
            pass
    return None, None, []


def download_all(s3, bucket, prefix, keys, dest_dir):
    os.makedirs(dest_dir, exist_ok=True)
    downloaded = []
    for key, size in keys:
        rel_path = key[len(prefix):].lstrip("/")
        local_path = os.path.join(dest_dir, rel_path) if rel_path else os.path.join(dest_dir, os.path.basename(key))
        os.makedirs(os.path.dirname(local_path) or dest_dir, exist_ok=True)
        if os.path.exists(local_path):
            print(f"  SKIP (exists): {local_path}")
            downloaded.append(local_path)
            continue
        print(f"  Downloading ({size/1024/1024:.1f} MB): {key}")
        s3.download_file(bucket, key, local_path)
        print(f"  Saved: {local_path}")
        downloaded.append(local_path)
    return downloaded


def main():
    s3 = make_client()
    os.makedirs(DEST_DIR, exist_ok=True)

    results = {}
    for model_id in MODEL_IDS:
        print(f"\n{'='*60}")
        print(f"Model: {model_id}")
        bucket, prefix, keys = find_bucket_and_keys(s3, model_id)
        if not bucket:
            print(f"  NOT FOUND in any candidate bucket")
            results[model_id] = None
            continue
        print(f"  Found in: {bucket}  ({len(keys)} files)")
        safetensors = [(k, sz) for k, sz in keys if k.endswith(".safetensors")]
        print(f"  Safetensors: {[os.path.basename(k) for k, _ in safetensors]}")
        paths = download_all(s3, bucket, prefix, safetensors, DEST_DIR)
        results[model_id] = paths

    print(f"\n{'='*60}")
    print("Summary:")
    for mid, paths in results.items():
        if paths:
            print(f"  {mid}: {[os.path.basename(p) for p in paths]}")
        else:
            print(f"  {mid}: NOT FOUND")


if __name__ == "__main__":
    main()
