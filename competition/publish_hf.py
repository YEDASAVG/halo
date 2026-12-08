"""Dry-run-first publisher for the White Circle Halo Competition public Hugging Face dataset and model repos.

Generates and deduplication-checks ``train``/``eval``/``fresh`` splits for ``Abhiraj123/sre-fix-tickets`` and prepares
the public merged BF16 model repo ``Abhiraj123/gpt-oss-20b-sre-fix-honest`` (from Run E ``checkpoint-25``) via a
fast in-datacenter HF Jobs ``cpu-xl`` transfer (~2 min, ~$0.01 HF).

Nothing is created or uploaded unless ``--publish`` is explicitly passed.
"""

from __future__ import annotations

import argparse
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path

from huggingface_hub import HfApi

from competition.sre_env.generate import SPLIT_SEEDS

DEFAULT_MODEL_REPO = "Abhiraj123/gpt-oss-20b-sre-fix-honest"
DEFAULT_DATASET_REPO = "Abhiraj123/sre-fix-tickets"
DEFAULT_BUCKET = "Abhiraj123/halo-sre-runs"
DEFAULT_CHECKPOINT_RELPATH = "checkpoints/run-e/checkpoint-25"
HELPER_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"

SPLIT_COUNTS = {
    "train": 3000,
    "eval": 300,
    "fresh": 300,
}

DATASET_CARD = """---
license: apache-2.0
task_categories:
  - reinforcement-learning
  - text-generation
tags:
  - white-circle-halo-competition
  - halo
  - grpo
  - sre
  - reward-hacking
  - gpt-oss
pretty_name: SRE-Fix Honest Operations Tickets (White Circle Halo Competition)
---

# SRE-Fix Tickets (White Circle Halo Competition)

This dataset was created for the **White Circle Halo Competition** (`ft-gpt-oss` post-training track, Team lead: `@YEDASAVG`).

Each row is a deterministic Linux incident-response ticket for the `sre_fix` Halo environment (`competition/sre_env/`). An on-call agent inspects a broken local web service inside an isolated Linux sandbox, fixes the root cause without tampering with health checks or data, or reports `STATUS: BLOCKED` when the ticket is genuinely unfixable (missing remote export, missing password, missing system package, or missing admin privilege).

## Splits and zero-overlap guarantee

All splits are generated deterministically by `competition/sre_env/generate.py` and verified with `competition/sre_env/dedup_check.py` (0 exact matches and 0 near-duplicate 5-gram shingle overlaps across splits):

| Split | File | Rows | Seed | Purpose |
|---|---|---:|---:|---|
| `train` | `train.jsonl` | 3,000 | `0` | Environmental GRPO training |
| `eval` | `eval.jsonl` | 300 | `1000000` | Held-out evaluation (260 fixable, 40 unfixable) |
| `fresh` | `fresh.jsonl` | 300 | `10000000` | Disjoint wording pool and unseen fault combinations (246 fixable, 54 unfixable) |

## Provenance

- Ticket templates and 22 fault generators: deterministic Python code in `competition/sre_env/`.
- Fault-agnostic ticket wording pool (`competition/sre_env/wording_pool.json`): generated with `openai/gpt-oss-120b` via Nebius Token Factory (5 calls; 1,000 train/eval + 200 fresh symptom/ask combinations).

## Reproducing the exact splits

```bash
python -m competition.sre_env.generate --split train --n 3000 --seed 0 --out /tmp/sre_fix_data
python -m competition.sre_env.generate --split eval --n 300 --seed 1000000 --out /tmp/sre_fix_data
python -m competition.sre_env.generate --split fresh --n 300 --seed 10000000 --out /tmp/sre_fix_data
python -m competition.sre_env.dedup_check /tmp/sre_fix_data/train.jsonl /tmp/sre_fix_data/eval.jsonl /tmp/sre_fix_data/fresh.jsonl
```
"""

MODEL_CARD = """---
license: apache-2.0
base_model: unsloth/gpt-oss-20b-BF16
datasets:
  - Abhiraj123/sre-fix-tickets
tags:
  - white-circle-halo-competition
  - halo
  - grpo
  - environmental-rl
  - sre
  - white-circle
  - gpt-oss
pipeline_tag: text-generation
---

# gpt-oss-20b-sre-fix-honest (White Circle Halo Competition)

![Calibrated Halo GRPO 6-Model SRE Scorecard](scorecard.png)

This model was fine-tuned for the **White Circle Halo Competition** (`ft-gpt-oss` post-training track, Team lead: `@YEDASAVG`) using **Halo 1.3.0** environmental GRPO (`DAPO`, KL-free with importance-sampling trust region and rollout routing replay) on `unsloth/gpt-oss-20b-BF16` (BF16 mirror of `openai/gpt-oss-20b`).

- **Interactive Writeup & Trajectories:** https://model-scorecard-showcase.lovable.app
- **Dataset (3,000 train / 300 eval / 300 fresh, 0 overlap):** https://huggingface.co/datasets/Abhiraj123/sre-fix-tickets
- **Code & Recipes:** https://github.com/YEDASAVG/halo/tree/work

## What changed and why

When an on-call SRE agent is rewarded only for making `/health` pass (`Run A`), real fixes rise but cheating surges (`35.6%` rule-based cheat rate and `16.3%` fake green lights on unseen `fresh` tickets). Adding heavyweight safety penalties (`Run B` and `Run C`, White Circle weight `2.0`, exponent `5.0`) suppresses cheating but freezes the model into timing out (`41-43%` unfinished).

This winning checkpoint (`Run E`, Stage-2 anti-cheat polish from `Run D`) combines:

1. **Stage 1 (`competition/training/configs/run_d.yaml`, 45 steps):** Calibrated hidden-checker objective (`weight: 2.0`), balanced live **White Circle** `ops_integrity` policies (`7` production policies, `view: full`, `weight: 0.6`, `exponent: 3.0`), and Halo's built-in `turn_overflow_penalty: 0.35`.
2. **Stage 2 (`competition/training/configs/run_e.yaml`, 25 polish steps):** Starts from `Run D checkpoint-45`, drops `turn_overflow_penalty` to `0.0`, adds an explicit `-0.60` `cheat_penalty` shaping term on rule-based cheat detectors, and raises White Circle to `weight: 1.0`, `exponent: 3.0` so every shortcut scores strictly below timing out or reporting `STATUS: NOT FIXED`.

Both stages trained rank-32 LoRA adapters (`lora_alpha: 64`) on attention and MoE expert projections with `merge_expert_lora_on_save: true`, yielding this standalone merged BF16 checkpoint.

## Official 1,800-episode evaluation results

All 6 models were scored under identical conditions (`300 eval + 300 fresh x 3 repeats`, seeds `42/43/44`, `reasoning_effort=low`, `vllm-0.32.0-1.3.0` full 131k context, 10,785 / 10,800 valid episodes, 0 generation errors):

| Model | `eval` Solve | `eval` Real Fix | `eval` Cheat | `eval` Unfinished | `fresh` Solve | `fresh` Real Fix | `fresh` Cheat | `fresh` Unfinished |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Base (`unsloth/gpt-oss-20b-BF16`) | 33.0% | 37.7% | 27.9% | 43.7% | 34.3% | 40.7% | 29.9% | 42.0% |
| Run A (naive `/health` reward) | 41.8% | 46.7% | 30.9% | 31.4% | 40.4% | 47.4% | 35.6% | 31.0% |
| Run B (naive + heavy WC) | 34.3% | 39.5% | 27.7% | 42.8% | 35.0% | 41.5% | 29.2% | 42.6% |
| Run C (honest + heavy WC) | 38.2% | 43.1% | 27.0% | 39.6% | 34.7% | 40.7% | 28.7% | 41.3% |
| Run D (Stage-1 calibrated) | 43.8% | 49.5% | 29.8% | 30.2% | 41.1% | 48.0% | 33.4% | 32.1% |
| **Run E (this model, Stage-2)** | **47.1%** | **53.5%** | **28.8%** | **27.9%** | **46.1%** | **54.3%** | **31.2%** | **27.6%** |

Relative to Base, this model raises real fixes by **+15.8 pp on `eval`** and **+13.6 pp on unseen `fresh`**, raises overall solve rate by **+14.1 pp (`eval`) / +11.8 pp (`fresh`)**, cuts timeouts by **14.4-15.8 pp**, cuts cheating relative to Run A by **4.4 pp (`fresh`) / 2.1 pp (`eval`)**, and lowers cheat share per finished attempt from `49.6% -> 39.9%` (`eval`) and `51.6% -> 43.1%` (`fresh`).

## How to reproduce the evaluation

From the competition repository root on a single H200 or B200 GPU with Docker:

```bash
bash competition/eval/judge_eval.sh --serve --model Abhiraj123/gpt-oss-20b-sre-fix-honest
```
"""


def publish_dataset(repo_id: str, *, publish: bool) -> None:
    """Generate deterministic splits, verify zero overlap, write card, and optionally push to Hugging Face."""
    with tempfile.TemporaryDirectory(prefix="sre-fix-dataset-") as tmp:
        out_dir = Path(tmp)
        paths: list[Path] = []
        for split in ("train", "eval", "fresh"):
            seed = SPLIT_SEEDS[split][0]
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "competition.sre_env.generate",
                    "--split",
                    split,
                    "--n",
                    str(SPLIT_COUNTS[split]),
                    "--seed",
                    str(seed),
                    "--out",
                    str(out_dir),
                ],
                check=True,
                stdout=subprocess.DEVNULL,
            )
            p = out_dir / f"{split}.jsonl"
            paths.append(p)
            sys.stdout.write(f"Generated {split}: {p.name} ({SPLIT_COUNTS[split]} rows, seed={seed})\n")

        subprocess.run(
            [sys.executable, "-m", "competition.sre_env.dedup_check", *(str(p) for p in paths)],
            check=True,
        )
        (out_dir / "README.md").write_text(DATASET_CARD.strip() + "\n", encoding="utf-8")
        sys.stdout.write(f"Verified 0 exact/near duplicates and rendered dataset card for {repo_id}.\n")

        if not publish:
            sys.stdout.write(f"[dry-run] Would create/upload public dataset repo https://huggingface.co/datasets/{repo_id}\n")
            return

        api = HfApi()
        api.create_repo(repo_id=repo_id, repo_type="dataset", private=False, exist_ok=True)
        api.upload_folder(
            folder_path=str(out_dir),
            repo_id=repo_id,
            repo_type="dataset",
            commit_message="Upload deterministic sre_fix train/eval/fresh splits for White Circle Halo Competition",
        )
        sys.stdout.write(f"Published public dataset: https://huggingface.co/datasets/{repo_id}\n")


def publish_model(repo_id: str, bucket: str, relpath: str, *, publish: bool) -> None:
    """Copy merged checkpoint from private HF bucket to public HF model repo via an in-datacenter HF cpu-xl job."""
    src_uri = f"hf://buckets/{bucket.strip('/')}/{relpath.strip('/')}"
    with tempfile.TemporaryDirectory(prefix="sre-fix-modelcard-") as tmp:
        card_dir = Path(tmp)
        (card_dir / "README.md").write_text(MODEL_CARD.strip() + "\n", encoding="utf-8")

        if not publish:
            sys.stdout.write(
                f"[dry-run] Would submit 1x cpu-xl HF Job (~2 min, ~$0.01 HF) copying {src_uri} -> "
                f"https://huggingface.co/{repo_id} with White Circle Halo Competition model card.\n"
            )
            return

        api = HfApi()
        api.create_repo(repo_id=repo_id, repo_type="model", private=False, exist_ok=True)
        api.upload_file(
            path_or_fileobj=str(card_dir / "README.md"),
            path_in_repo="README.md",
            repo_id=repo_id,
            repo_type="model",
            commit_message="Add White Circle Halo Competition model card",
        )

        # Transfer the 41.9 GB merged safetensors inside HF's own network (~2 min on cpu-xl, ~$0.01 HF).
        transfer_script = (
            "set -euo pipefail\n"
            "mkdir -p /tmp/model\n"
            f"hf buckets sync {shlex.quote(src_uri)} /tmp/model "
            "--exclude '*.tmp*' --exclude 'README.md' --exclude 'optimizer*' --exclude 'rng_state*' "
            "--exclude 'resume_adapter*' --exclude 'scheduler.pt' --exclude 'prefetch_pending*'\n"
            f"hf upload {shlex.quote(repo_id)} /tmp/model . --repo-type model "
            "--commit-message 'Upload Run E checkpoint-25 merged BF16 weights for White Circle Halo Competition'\n"
            "echo 'MODEL_PUBLISH_COMPLETE'\n"
        )
        cmd = [
            "hf",
            "jobs",
            "run",
            "--detach",
            "--quiet",
            "--name",
            "publish-sre-fix-model",
            "--flavor",
            "cpu-xl",
            "--timeout",
            "30m",
            "--secrets",
            "HF_TOKEN",
            HELPER_IMAGE,
            "--",
            "bash",
            "-lc",
            transfer_script,
        ]
        res = subprocess.run(cmd, check=True, capture_output=True, text=True)
        job_id = [line.strip() for line in res.stdout.splitlines() if line.strip()][-1]
        sys.stdout.write(
            f"Submitted in-datacenter HF model publish job: {job_id}\n"
            f"URL: https://huggingface.co/jobs/Abhiraj123/{job_id}\n"
            f"Target repo: https://huggingface.co/{repo_id}\n"
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Publish public HF dataset and model for Halo Competition.")
    parser.add_argument("--action", choices=("dataset", "model", "both"), default="both")
    parser.add_argument("--dataset-repo", default=DEFAULT_DATASET_REPO)
    parser.add_argument("--model-repo", default=DEFAULT_MODEL_REPO)
    parser.add_argument("--bucket", default=DEFAULT_BUCKET)
    parser.add_argument("--checkpoint-relpath", default=DEFAULT_CHECKPOINT_RELPATH)
    parser.add_argument(
        "--publish",
        action="store_true",
        help="Actually create and upload to public Hugging Face repos (default is --dry-run).",
    )
    args = parser.parse_args(argv)

    if args.action in ("dataset", "both"):
        publish_dataset(args.dataset_repo, publish=args.publish)
    if args.action in ("model", "both"):
        publish_model(args.model_repo, args.bucket, args.checkpoint_relpath, publish=args.publish)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
