"""CPU-only Modal helper to mirror completed checkpoints from Modal Volume ``halo-sre-runs`` to an HF Storage Bucket.

Skips training-only resume artifacts (``resume_adapter/``, ``scheduler.pt``, ``prefetch_pending*``, ``*.tmp*``)
so two full merged 20B BF16 checkpoints (~41.8 GB each) fit comfortably inside HF's 100 GB free private tier.

Usage (inside Halo Docker image with Modal + HF tokens in env):
    modal run competition/eval/sync_modal_to_hf.py \
      --bucket Abhiraj123/halo-sre-runs \
      --relpaths checkpoints/run-a-b200/checkpoint-40,checkpoints/run-c-b200/checkpoint-40
"""

from __future__ import annotations

import logging
import subprocess
import sys
from pathlib import Path

import modal

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("halo.sync_modal_to_hf")

VOLUME_NAME = "halo-sre-runs"
SECRET_NAME = "halo-sre-secrets"
REQUIRED_FILES = (
    "config.json",
    "generation_config.json",
    "model.safetensors.index.json",
    "tokenizer.json",
    "trainer_state.json",
)

image = modal.Image.debian_slim(python_version="3.12").pip_install("huggingface-hub>=1.8.0", "hf-xet")
app = modal.App("halo-sre-sync")
volume = modal.Volume.from_name(VOLUME_NAME, version=2)


@app.function(
    image=image,
    cpu=4.0,
    memory=4096,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name(SECRET_NAME)],
    timeout=3600,
)
def sync_checkpoint(bucket: str, relpath: str) -> dict[str, str]:
    """Verify checkpoint completeness on Modal Volume and sync inference files to HF Storage Bucket."""
    clean_rel = relpath.strip().lstrip("/")
    src = Path("/mnt/halo") / clean_rel
    if not src.is_dir():
        raise FileNotFoundError(f"Checkpoint not found on Modal Volume: {src}")
    missing = [f for f in REQUIRED_FILES if not (src / f).is_file()]
    if missing:
        raise FileNotFoundError(f"Incomplete checkpoint at {src}; missing: {missing}")

    dst = f"hf://buckets/{bucket.strip()}/{clean_rel}"
    logger.info("Syncing %s -> %s (excluding resume_adapter/scheduler/prefetch/*.tmp*)...", src, dst)
    cmd = [
        "hf",
        "buckets",
        "sync",
        str(src),
        dst,
        "--exclude",
        "resume_adapter/*",
        "--exclude",
        "resume_adapter.json",
        "--exclude",
        "scheduler.pt",
        "--exclude",
        "prefetch_pending*",
        "--exclude",
        "*.tmp*",
    ]
    subprocess.run(cmd, check=True)
    logger.info("Synced %s -> %s cleanly.", src, dst)
    return {"status": "synced", "src": str(src), "dst": dst}


@app.local_entrypoint()
def main(bucket: str, relpaths: str) -> None:
    paths = [p.strip() for p in relpaths.split(",") if p.strip()]
    if not paths:
        raise ValueError("relpaths must list at least one comma-separated checkpoint path")
    results = list(sync_checkpoint.starmap([(bucket, p) for p in paths]))
    for r in results:
        sys.stdout.write(f"SYNCED: {r['dst']}\n")
