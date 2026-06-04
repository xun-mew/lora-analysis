import json
import os
import time
import urllib.request
import urllib.error
import urllib.parse
import http.client

GRAPHQL_URL = "https://api.pixai.art/graphql"
IMAGE_DIR = "./lora_checkpoints/images"


def query_media_url(media_id: str) -> str | None:
    query = json.dumps({
        "query": f'{{ media(id: "{media_id}") {{ id urls {{ variant url }} }} }}'
    }).encode()
    req = urllib.request.Request(
        GRAPHQL_URL,
        data=query,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            data = json.loads(resp.read())
        for item in data.get("data", {}).get("media", {}).get("urls", []):
            if item["variant"] == "PUBLIC":
                return item["url"]
    except Exception as e:
        print(f"  GraphQL error for {media_id}: {e}")
    return None


def download_image(url: str, dest: str) -> bool:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            with open(dest, "wb") as f:
                f.write(resp.read())
        return True
    except Exception as e:
        print(f"  Download error: {e}")
        return False


def main():
    with open("./lora_checkpoints/image.json") as f:
        media_ids = json.load(f)

    os.makedirs(IMAGE_DIR, exist_ok=True)

    total = len(media_ids)
    ok = 0
    skip = 0
    fail = 0

    for i, mid in enumerate(media_ids, 1):
        # Detect extension from existing files (will be overwritten by actual content-type)
        dest_base = os.path.join(IMAGE_DIR, mid)
        # Check if any variant already exists
        existing = [p for p in [dest_base + ".png", dest_base + ".jpg", dest_base + ".webp", dest_base] if os.path.exists(p)]
        if existing:
            print(f"[{i}/{total}] {mid} — skip (exists)")
            skip += 1
            continue

        print(f"[{i}/{total}] {mid}", end=" ", flush=True)

        url = query_media_url(mid)
        if not url:
            print("— no URL")
            fail += 1
            continue

        # Guess extension from URL path
        path = urllib.parse.urlparse(url).path
        # URLs like /images/orig/{uuid} — no extension in path, try downloading and detecting
        dest = dest_base  # save without extension first, rename after

        success = download_image(url, dest)
        if success:
            size = os.path.getsize(dest)
            # Detect file type from magic bytes
            with open(dest, "rb") as f:
                magic = f.read(12)
            if magic[:4] == b'\x89PNG':
                ext = ".png"
            elif magic[:3] == b'\xff\xd8\xff':
                ext = ".jpg"
            elif magic[:4] == b'RIFF' and magic[8:12] == b'WEBP':
                ext = ".webp"
            else:
                ext = ".bin"
            os.rename(dest, dest_base + ext)
            print(f"— {size//1024}KB → {mid+ext}")
            ok += 1
        else:
            fail += 1

        time.sleep(0.1)  # gentle rate limiting

    print(f"\nDone: {ok} downloaded, {skip} skipped, {fail} failed")


if __name__ == "__main__":
    main()
