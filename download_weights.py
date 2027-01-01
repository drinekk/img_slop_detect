from __future__ import annotations

import os
import sys
import urllib.request
from pathlib import Path

CHUNK_SIZE = 1024 * 1024  # 1 MB


def get_default_checkpoint_path() -> Path:
    base_dir = Path(__file__).resolve().parent
    env_path = os.getenv("MODEL_CHECKPOINT_PATH")
    return Path(env_path) if env_path else base_dir / "weights" / "best_model.pt"


def download_if_needed(target_path: Path | None = None, url: str | None = None) -> bool:
    """Download model weights from MODEL_URL if target_path does not exist yet."""
    dest = Path(target_path) if target_path is not None else get_default_checkpoint_path()
    model_url = (url if url is not None else os.getenv("MODEL_URL", "")).strip()

    if dest.exists() and dest.stat().st_size > 0:
        size_mb = dest.stat().st_size / (1024 * 1024)
        print(f"[weights] Found existing file: {dest} ({size_mb:.1f} MB)")
        return True

    if not model_url:
        print(f"[weights] MODEL_URL is not set and {dest} is missing. Skipping download.")
        return False

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_suffix(dest.suffix + ".tmp")
    print(f"[weights] Downloading from {model_url} -> {dest}")

    req = urllib.request.Request(
        model_url,
        headers={"User-Agent": "img-slop-detect/1.0"},
    )
    downloaded = 0
    try:
        with urllib.request.urlopen(req, timeout=300) as resp, open(tmp_path, "wb") as out:
            total = resp.headers.get("Content-Length")
            total_int = int(total) if total and total.isdigit() else 0
            while True:
                chunk = resp.read(CHUNK_SIZE)
                if not chunk:
                    break
                out.write(chunk)
                downloaded += len(chunk)
                if total_int and downloaded % (50 * CHUNK_SIZE) == 0:
                    print(f"[weights] {downloaded / (1024 * 1024):.0f}/{total_int / (1024 * 1024):.0f} MB")
        tmp_path.replace(dest)
        print(f"[weights] Downloaded successfully ({downloaded / (1024 * 1024):.1f} MB)")
        return True
    except Exception as exc:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        print(f"[weights] ERROR downloading weights: {exc}", file=sys.stderr)
        return False


if __name__ == "__main__":
    ok = download_if_needed()
    if not ok and os.getenv("MODEL_URL"):
        sys.exit(1)
