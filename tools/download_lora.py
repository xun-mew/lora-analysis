import boto3
import os
import sys

# ── Config ──────────────────────────────────────────────────────────────────
TARGET_PREFIX = "pixai-trained-lora/1651349741113991957"
DEST_DIR      = "./lora_checkpoints"
CANDIDATES    = [
    "pixai-market",
    "pixai-training-outputs",
    "pixai-training-inputs",
]
# ────────────────────────────────────────────────────────────────────────────

def make_client():
    creds_path = os.path.join(os.path.dirname(__file__), ".aws-key")
    if os.path.exists(creds_path):
        import configparser
        cfg = configparser.ConfigParser()
        cfg.read(creds_path)
        section = "default"
        return boto3.client(
            "s3",
            aws_access_key_id     = cfg[section]["aws_access_key_id"].strip(),
            aws_secret_access_key = cfg[section]["aws_secret_access_key"].strip(),
            region_name           = cfg[section].get("region", "ap-northeast-1").strip(),
        )
    # Fall back to env vars / ~/.aws/credentials
    return boto3.client("s3")


def find_bucket(s3, prefix):
    print(f"Searching for prefix: {prefix!r}\n")
    for bucket in CANDIDATES:
        try:
            resp = s3.list_objects_v2(Bucket=bucket, Prefix=prefix, MaxKeys=5)
            contents = resp.get("Contents", [])
            if contents:
                print(f"✅  Found in bucket: {bucket}")
                for obj in contents:
                    print(f"    {obj['Key']}  ({obj['Size']/1024/1024:.1f} MB)")
                return bucket
            else:
                print(f"⚠️   {bucket}: nothing at that prefix")
        except Exception as e:
            print(f"❌  {bucket}: {str(e)[:120]}")
    return None


def list_all(s3, bucket, prefix):
    keys = []
    paginator = s3.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
        for obj in page.get("Contents", []):
            keys.append((obj["Key"], obj["Size"]))
    return keys


def download_all(s3, bucket, keys, dest_dir):
    os.makedirs(dest_dir, exist_ok=True)
    total = len(keys)
    for i, (key, size) in enumerate(keys, 1):
        rel_path = key[len(TARGET_PREFIX):].lstrip("/")
        local_path = os.path.join(dest_dir, rel_path) if rel_path else os.path.join(dest_dir, os.path.basename(key))
        os.makedirs(os.path.dirname(local_path) or dest_dir, exist_ok=True)
        print(f"[{i}/{total}] {key}  ({size/1024/1024:.1f} MB) → {local_path}")
        s3.download_file(bucket, key, local_path)
    print(f"\nDone — {total} file(s) saved to {dest_dir}/")


def main():
    prefix = sys.argv[1] if len(sys.argv) > 1 else TARGET_PREFIX
    s3     = make_client()

    bucket = find_bucket(s3, prefix)
    if not bucket:
        print("\nNot found in any candidate bucket. Exiting.")
        sys.exit(1)

    print(f"\nListing all objects under s3://{bucket}/{prefix} …")
    keys = list_all(s3, bucket, prefix)
    print(f"Total: {len(keys)} file(s),  {sum(s for _,s in keys)/1024/1024:.1f} MB\n")

    answer = input("Download? [y/N] ").strip().lower()
    if answer == "y":
        download_all(s3, bucket, keys, DEST_DIR)
    else:
        print("Aborted.")


if __name__ == "__main__":
    main()
