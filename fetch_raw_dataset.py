"""Module for fetching bird sound recordings from Xeno-Canto
"""
import os
import time
import requests

API_KEY = os.environ.get("XC_API_KEY", "").strip()
BASE_URL = "https://xeno-canto.org/api/3/recordings"
OUT_ROOT = "raw_audio"
MAX_FILES_PER_CLASS = 30  # Keep initial download quick; increase once tested

QUERIES = {
    "blackbird": 'sp:"Turdus merula" cnt:France q:A',
    "blue_tit": 'sp:"Cyanistes caeruleus" cnt:France q:A',
    "robin": 'sp:"Erithacus rubecula" cnt:France q:A',
    # Ambient/background recordings (rain, wind, environment) for your noise class
    "noise": 'cnt:France type:environment q:A',
}


def fetch_recordings(query: str, key: str):
    """Fetch recording metadata pages from Xeno-Canto API v3."""
    recordings = []
    page = 1
    while True:
        params = {"query": query, "key": key, "page": page}
        resp = requests.get(BASE_URL, params=params, timeout=30)
        resp.raise_for_status()
        data = resp.json()

        batch = data.get("recordings", [])
        if not batch:
            break
        recordings.extend(batch)

        num_pages = int(data.get("numPages", 1))
        if page >= num_pages:
            break
        page += 1
        time.sleep(0.2)  # Polite pause between API requests

    return recordings


def download_file(url: str, dest_path: str):
    """Download an audio file from Xeno-Canto."""
    if url.startswith("//"):
        url = "https:" + url
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        with open(dest_path, "wb") as f:
            for chunk in r.iter_content(chunk_size=8192):
                if chunk:
                    f.write(chunk)


def main():
    if not API_KEY:
        raise RuntimeError("Set XC_API_KEY environment variable first (from xeno-canto.org/account).")

    os.makedirs(OUT_ROOT, exist_ok=True)

    for folder, query in QUERIES.items():
        out_dir = os.path.join(OUT_ROOT, folder)
        os.makedirs(out_dir, exist_ok=True)

        print(f"Searching Xeno-Canto for [{folder}]: {query}")
        recs = fetch_recordings(query, API_KEY)
        print(f"Found {len(recs)} matching recordings; downloading up to {MAX_FILES_PER_CLASS}...")

        saved = 0
        for rec in recs:
            if saved >= MAX_FILES_PER_CLASS:
                break

            dl_url = rec.get("file") or rec.get("file-name")
            if not dl_url:
                continue

            # Build a clean filename using the Xeno-Canto ID
            xc_id = rec.get("id", f"idx{saved}")
            orig_name = rec.get("file-name") or f"xc{xc_id}.mp3"
            ext = os.path.splitext(orig_name)[1] or ".mp3"
            filename = f"xc{xc_id}{ext}"
            dest_path = os.path.join(out_dir, filename)

            if os.path.exists(dest_path):
                saved += 1
                continue

            try:
                download_file(dl_url, dest_path)
                saved += 1
                time.sleep(0.3)
            except Exception as exc:
                print(f"  Skipped xc{xc_id}: {exc}")

        print(f"Completed [{folder}]: {saved} files ready in {out_dir}/\n")


if __name__ == "__main__":
    main()