"""
Parse lora_list CSV and batch-download all safetensors from S3.
CSV format: modelid, s3_key, s3_bucket, filename
"""
import csv
import os
import concurrent.futures
from pathlib import Path
from tqdm import tqdm

LORA_LIST_CSV = '/data/xun/lora_checkpoints/lora_list/sqllab_untitled_query_1_20260513T092006.csv'
OUT_DIR = Path('/data/xun/lora_checkpoints/new')
AWS_KEY_FILE = '/data/xun/.aws-key'

creds = {}
with open(AWS_KEY_FILE) as f:
    for line in f:
        if '=' in line:
            k, v = line.strip().split('=', 1)
            creds[k.strip()] = v.strip()

import boto3
s3 = boto3.client(
    's3',
    aws_access_key_id=creds.get('aws_access_key_id') or creds.get('AWS_ACCESS_KEY_ID'),
    aws_secret_access_key=creds.get('aws_secret_access_key') or creds.get('AWS_SECRET_ACCESS_KEY'),
    region_name=creds.get('region', 'us-east-1'),
    endpoint_url=creds.get('endpoint_url') or None,
)

entries = []
seen = set()
with open(LORA_LIST_CSV) as f:
    reader = csv.DictReader(f)
    for row in reader:
        key    = row['s3_key']
        bucket = row['s3_bucket']
        # 用 s3_key 的文件名部分（唯一ID）作为本地文件名
        local_name = os.path.basename(key)
        if key in seen:
            continue
        seen.add(key)
        entries.append((bucket, key, local_name))

print(f'共 {len(entries)} 个文件待下载')
OUT_DIR.mkdir(parents=True, exist_ok=True)

def download_one(args):
    bucket, key, filename = args
    dst = OUT_DIR / filename
    if dst.exists():
        size = dst.stat().st_size
        if size > 100_000_000:   # >100MB 认为完整
            return f'SKIP {filename}'
    tmp = dst.with_suffix('.tmp')
    try:
        s3.download_file(bucket, key, str(tmp))
        tmp.rename(dst)
        mb = dst.stat().st_size / 1024 / 1024
        return f'OK   {filename}  ({mb:.0f} MB)'
    except Exception as e:
        if tmp.exists(): tmp.unlink()
        return f'ERR  {filename}: {e}'

with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
    for result in tqdm(pool.map(download_one, entries), total=len(entries), unit='file'):
        if not result.startswith('SKIP'):
            tqdm.write(f'  {result}')

print('\n下载完成')
