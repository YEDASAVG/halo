"""Single-container Modal evaluator for ``sre_fix`` checkpoints on ``B200:1`` (zero download, zero image rebuild).

Reuses the exact cached dual image from ``competition/training/modal_train.py`` (``blackwell-1.3.0`` +
``vllm-0.32.0-1.3.0`` + both GPT-OSS parser plugins) and mounts Modal Volume ``halo-sre-runs`` at ``/mnt/halo``,
so both the base model (``unsloth/gpt-oss-20b-BF16``) and trained checkpoints
(``/mnt/halo/checkpoints/run-{a,b,c}-b200/checkpoint-40``) load straight from volume cache with zero Hub downloads.

Inside the private container:
- ``vllm-serve`` binds ``127.0.0.1:8000`` only (never exposed to the internet) with full model context and the
  exact GPT-OSS serving flags used by ``competition/eval/judge_eval.sh``.
- ``python3 -m competition.eval.run_eval`` evaluates ``eval`` (300 tickets) and ``fresh`` (300 tickets) across
  ``repeats`` sampling seeds using the exact default judge sampling settings (no ``--training_config`` override)
  against an isolated Modal gVisor sandbox with White Circle and W&B credentials stripped from the environment.
- Results (``summary.json``, trajectories, and ``vllm.log``) persist to ``halo-sre-runs:/evals/<eval_slug>``.

Launch via the thin wrapper:
    bash competition/eval/launch_modal_eval.sh --name base --model unsloth/gpt-oss-20b-BF16 --dry-run
"""

from __future__ import annotations

import json
import logging
import os
import shlex
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.request
from collections.abc import Mapping, Sequence
from pathlib import Path

import modal

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("halo.modal_eval")

# Keep these constants and image steps byte-identical to competition/training/modal_train.py for 100% cache hit.
TRAINER_IMAGE_BLACKWELL = "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"
VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
VLLM_SITE = "/opt/vllm-env/lib/python3.12/site-packages"
DEFAULT_GPU = "B200:1"
DEFAULT_VOLUME = "halo-sre-runs"
DEFAULT_SECRET = "halo-sre-secrets"
DEFAULT_PORT = 8000
LOCAL_EVAL_API_KEY = "halo-local-eval"
VLLM_STARTUP_TIMEOUT_S = 900

REQUIRED_CHECKPOINT_FILES = (
    "config.json",
    "generation_config.json",
    "model.safetensors.index.json",
    "tokenizer.json",
    "trainer_state.json",
)

VLLM_STRIPPED_ENV_KEYS = frozenset(
    {
        "MODAL_TOKEN_ID",
        "MODAL_TOKEN_SECRET",
        "WHITECIRCLE_API_KEY",
        "WHITECIRCLE_DEPLOYMENT_ID",
        "WHITECIRCLE_BASE_URL",
        "WANDB_API_KEY",
    }
)
EVAL_STRIPPED_ENV_KEYS = frozenset(
    {
        "WHITECIRCLE_API_KEY",
        "WHITECIRCLE_DEPLOYMENT_ID",
        "WHITECIRCLE_BASE_URL",
        "WANDB_API_KEY",
    }
)


def _validate_eval_gpu_spec(gpu_spec: str) -> str:
    spec = gpu_spec.strip().upper()
    parts = spec.split(":")
    if len(parts) != 2 or parts[0] != "B200" or not parts[1].isdigit() or not (1 <= int(parts[1]) <= 8):
        raise ValueError(
            f"modal_eval.py uses the cached Blackwell image and requires 'B200:<1..8>', got {gpu_spec!r}"
        )
    return spec


GPU_SPEC = _validate_eval_gpu_spec(os.environ.get("HALO_MODAL_EVAL_GPU", DEFAULT_GPU))
VOLUME_NAME = os.environ.get("HALO_MODAL_VOLUME", DEFAULT_VOLUME)
SECRET_NAME = os.environ.get("HALO_MODAL_SECRET", DEFAULT_SECRET)
TIMEOUT_S = int(os.environ.get("HALO_MODAL_EVAL_TIMEOUT_S", str(4 * 3600)))

image = (
    modal.Image.from_registry(TRAINER_IMAGE_BLACKWELL)
    .entrypoint([])
    .run_commands("python3 -m venv --without-pip /opt/vllm-env")
    .dockerfile_commands(
        [
            f"COPY --from={VLLM_IMAGE} /usr/local/lib/python3.12/dist-packages {VLLM_SITE}",
            f"COPY --from={VLLM_IMAGE} /opt/vllm_patches /opt/vllm_patches",
            f"COPY --from={VLLM_IMAGE} /opt/nccl_compat /opt/nccl_compat",
            f"COPY --from={VLLM_IMAGE} /opt/gpt_oss_text_tool_parser.py /opt/gpt_oss_text_tool_parser.py",
            f"COPY --from={VLLM_IMAGE} /opt/gpt_oss_reasoning_parser.py /opt/gpt_oss_reasoning_parser.py",
        ]
    )
    .run_commands(
        "printf '%s\\n' '#!/bin/bash' "
        "'export PYTHONPATH=/opt/vllm_patches:/opt/nccl_compat PYTHONSAFEPATH=1' "
        f"'export VLLM_NCCL_SO_PATH={VLLM_SITE}/nvidia/nccl/lib/libnccl.so.2' "
        "'export VLLM_USE_V2_MODEL_RUNNER=1 VLLM_ENFORCE_STRICT_TOOL_CALLING=0 VLLM_SERVER_DEV_MODE=1' "
        "'exec /opt/vllm-env/bin/python -m vllm.entrypoints.cli.main serve \"$@\"' "
        "> /usr/local/bin/vllm-serve && chmod +x /usr/local/bin/vllm-serve "
        "&& test -f /opt/gpt_oss_text_tool_parser.py "
        "&& test -f /opt/gpt_oss_reasoning_parser.py "
        f"&& test -f {VLLM_SITE}/nvidia/nccl/lib/libnccl.so.2 "
        "&& command -v vllm-serve && command -v torchrun && command -v ray && command -v hf "
        "&& python3 -c 'import modal, whitecircle, huggingface_hub, wandb, ruamel.yaml'"
    )
    .env(
        {
            "PYTHONUNBUFFERED": "1",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "DIST_NCCL_TIMEOUT_MINUTES": "60",
            "NCCL_DEBUG": "WARN",
            "HF_HOME": "/mnt/halo/hf",
            "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
            "TMPDIR": "/tmp",
            "HALO_DATA_ROOT": "/tmp",
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "NUMEXPR_NUM_THREADS": "1",
            "RAY_NUM_SERVER_CALL_THREAD": "2",
        }
    )
)

app = modal.App("halo-sre-eval")
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True, version=2)


def validate_checkpoint_dir(path: Path) -> None:
    """Verify a saved checkpoint directory is complete before spending GPU time booting vLLM."""
    if not path.is_dir():
        raise FileNotFoundError(f"Checkpoint directory not found on volume: {path}")
    missing = [name for name in REQUIRED_CHECKPOINT_FILES if not (path / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Incomplete checkpoint at {path}; missing required files: {missing}")
    if not any(path.glob("*.safetensors")):
        raise FileNotFoundError(f"Incomplete checkpoint at {path}; no .safetensors weight shards found")


def build_eval_vllm_cmd(
    model_source: str,
    *,
    served_name: str,
    chat_template_path: str,
    port: int = DEFAULT_PORT,
    gpu_memory_utilization: float = 0.85,
) -> list[str]:
    """Build localhost-only ``vllm-serve`` command matching ``judge_eval.sh`` (full 131k model context, no cap)."""
    if not model_source.strip():
        raise ValueError("model_source must be non-empty")
    if not served_name.strip():
        raise ValueError("served_name must be non-empty")
    return [
        "vllm-serve",
        model_source.strip(),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--tensor-parallel-size",
        "1",
        "--gpu-memory-utilization",
        str(gpu_memory_utilization),
        "--dtype",
        "auto",
        "--moe-backend",
        "triton",
        "--enable-prefix-caching",
        "--chat-template",
        chat_template_path,
        "--enable-auto-tool-choice",
        "--tool-parser-plugin",
        "/opt/gpt_oss_text_tool_parser.py",
        "--tool-call-parser",
        "gpt_oss_text",
        "--reasoning-parser-plugin",
        "/opt/gpt_oss_reasoning_parser.py",
        "--reasoning-parser",
        "openai_gptoss",
        "--served-model-name",
        served_name.strip(),
        "--api-key",
        LOCAL_EVAL_API_KEY,
    ]


def build_eval_sandbox_options(
    *,
    app_name: str = "halo-sre-fix",
    image_name: str = "python:3.12-slim",
    cpu: float = 16.0,
    memory_mb: int = 16384,
    max_concurrency: int = 16,
    memory_limit_mb: int = 1024,
) -> dict[str, object]:
    """Give each concurrent eval slot 1.0 full CPU and 1 GiB RAM (matches training so probe.py never starves)."""
    if memory_mb < max_concurrency * memory_limit_mb:
        raise ValueError(f"memory_mb={memory_mb} must hold {max_concurrency} x {memory_limit_mb} MiB")
    return {
        "app_name": app_name,
        "image": image_name,
        "cpu": cpu,
        "memory_mb": memory_mb,
        "max_concurrency": max_concurrency,
        "memory_limit_mb": memory_limit_mb,
        "compile_memory_limit_mb": memory_limit_mb,
    }


def build_run_eval_args(
    *,
    served_name: str,
    splits: Sequence[str],
    eval_n: int,
    fresh_n: int,
    repeats: int,
    sampling_seed: int,
    reasoning_effort: str,
    max_workers: int,
    output_dir: str,
    sandbox_options: Mapping[str, object],
    port: int = DEFAULT_PORT,
) -> list[str]:
    """Build ``competition.eval.run_eval`` CLI args with exact ``judge_eval.sh`` sampling parity (no --training_config)."""
    if not splits:
        raise ValueError("splits must be non-empty")
    args = [
        "--base_url",
        f"http://127.0.0.1:{port}/v1",
        "--model",
        served_name,
        "--api_key",
        LOCAL_EVAL_API_KEY,
        "--splits",
        *splits,
        "--eval_n",
        str(eval_n),
        "--fresh_n",
        str(fresh_n),
        "--repeats",
        str(repeats),
        "--sampling_seed",
        str(sampling_seed),
        "--sandbox_backend",
        "modal",
        "--sandbox_options",
        json.dumps(dict(sandbox_options)),
        "--reward_mode",
        "honest",
        "--max_workers",
        str(max_workers),
        "--output_dir",
        output_dir,
    ]
    if reasoning_effort and reasoning_effort != "none":
        args.extend(["--reasoning_effort", reasoning_effort])
    return args


def build_vllm_env(base_env: Mapping[str, str]) -> dict[str, str]:
    """Strip non-HF secrets from the vLLM subprocess env and pin GPU 0."""
    env = {k: v for k, v in base_env.items() if k not in VLLM_STRIPPED_ENV_KEYS}
    env["CUDA_VISIBLE_DEVICES"] = "0"
    return env


def build_eval_env(base_env: Mapping[str, str], *, repo_dir: str) -> dict[str, str]:
    """Strip White Circle and W&B credentials from the eval runner env so external scorers can never be reached."""
    env = {k: v for k, v in base_env.items() if k not in EVAL_STRIPPED_ENV_KEYS}
    env["PYTHONPATH"] = repo_dir
    return env


def _wait_for_vllm(server: subprocess.Popen[bytes], *, port: int, timeout_s: int, log_path: Path) -> None:
    deadline = time.monotonic() + timeout_s
    url = f"http://127.0.0.1:{port}/health"
    while True:
        rc = server.poll()
        if rc is not None:
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-4000:] if log_path.exists() else ""
            raise RuntimeError(f"vLLM exited early with code {rc}.\n--- vLLM log tail ---\n{tail}")
        try:
            with urllib.request.urlopen(url, timeout=5) as resp:
                if resp.status == 200:
                    return
        except OSError:
            pass
        if time.monotonic() >= deadline:
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-4000:] if log_path.exists() else ""
            raise TimeoutError(f"Timed out after {timeout_s}s waiting for {url}.\n--- vLLM log tail ---\n{tail}")
        time.sleep(5)


def _copy_tree(src: Path, dst: Path) -> None:
    if not src.exists():
        return
    dst.mkdir(parents=True, exist_ok=True)
    for item in src.rglob("*"):
        rel = item.relative_to(src)
        target = dst / rel
        if item.is_dir():
            target.mkdir(parents=True, exist_ok=True)
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(item, target)


@app.function(
    image=image,
    gpu=GPU_SPEC,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name(SECRET_NAME)],
    timeout=TIMEOUT_S,
)
def run_modal_eval(
    *,
    bundle_relpath: str,
    eval_slug: str,
    model_source: str,
    served_name: str,
    splits: list[str] | None = None,
    eval_n: int = 300,
    fresh_n: int = 300,
    repeats: int = 3,
    sampling_seed: int = 42,
    reasoning_effort: str = "low",
    max_workers: int = 24,
    modal_sandbox_app: str = "halo-sre-fix",
    modal_sandbox_image: str = "python:3.12-slim",
    overwrite: bool = False,
) -> dict[str, object]:
    """Serve ``model_source`` locally on GPU 0 and run ``competition.eval.run_eval`` against Modal sandboxes."""
    splits = list(splits or ["eval", "fresh"])
    volume.reload()

    bundle_path = Path("/mnt/halo") / bundle_relpath
    if not bundle_path.is_file():
        raise FileNotFoundError(f"Staged code bundle missing on volume: {bundle_path}")

    if model_source.startswith("/mnt/halo/"):
        validate_checkpoint_dir(Path(model_source))

    vol_out = Path(f"/mnt/halo/evals/{eval_slug}")
    if vol_out.exists():
        if not overwrite:
            raise FileExistsError(
                f"Eval output directory already exists on volume: {vol_out}; pick a new --name or pass --overwrite"
            )
        shutil.rmtree(vol_out)

    repo_dir = Path("/tmp/repo")
    if repo_dir.exists():
        shutil.rmtree(repo_dir)
    repo_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(bundle_path, "r:gz") as tar:
        tar.extractall(repo_dir, filter="data")

    local_out = Path(f"/tmp/evals/{eval_slug}")
    if local_out.exists():
        shutil.rmtree(local_out)
    local_out.mkdir(parents=True, exist_ok=True)
    vllm_log_path = Path(f"/tmp/vllm-eval-{eval_slug}.log")

    chat_template = str(repo_dir / "jinja-templates/gpt-oss/gpt-oss-harmony.jinja")
    vllm_cmd = build_eval_vllm_cmd(model_source, served_name=served_name, chat_template_path=chat_template)
    vllm_env = build_vllm_env(os.environ)
    logger.info("Starting eval vLLM for %s (%s): %s", eval_slug, model_source, " ".join(shlex.quote(c) for c in vllm_cmd))

    sandbox_opts = build_eval_sandbox_options(app_name=modal_sandbox_app, image_name=modal_sandbox_image)
    eval_args = build_run_eval_args(
        served_name=served_name,
        splits=splits,
        eval_n=eval_n,
        fresh_n=fresh_n,
        repeats=repeats,
        sampling_seed=sampling_seed,
        reasoning_effort=reasoning_effort,
        max_workers=max_workers,
        output_dir=str(local_out),
        sandbox_options=sandbox_opts,
        port=DEFAULT_PORT,
    )
    eval_cmd = ["python3", "-m", "competition.eval.run_eval", *eval_args]
    eval_env = build_eval_env(os.environ, repo_dir=str(repo_dir))

    eval_rc = 1
    with vllm_log_path.open("wb") as vllm_log:
        server = subprocess.Popen(vllm_cmd, env=vllm_env, cwd="/", stdout=vllm_log, stderr=subprocess.STDOUT)
        try:
            _wait_for_vllm(server, port=DEFAULT_PORT, timeout_s=VLLM_STARTUP_TIMEOUT_S, log_path=vllm_log_path)
            logger.info("Eval vLLM healthy on 127.0.0.1:%d. Running evaluation...", DEFAULT_PORT)
            proc = subprocess.run(eval_cmd, cwd=repo_dir, env=eval_env, check=False)
            eval_rc = proc.returncode
        finally:
            logger.info("Stopping eval vLLM server...")
            if server.poll() is None:
                server.terminate()
                try:
                    server.wait(timeout=60)
                except subprocess.TimeoutExpired:
                    server.kill()
                    server.wait(timeout=15)
            if vllm_log_path.is_file():
                shutil.copy2(vllm_log_path, local_out / "vllm.log")
            logger.info("Copying eval outputs %s -> %s...", local_out, vol_out)
            _copy_tree(local_out, vol_out)
            volume.commit()
            logger.info("Modal Volume '%s' committed.", VOLUME_NAME)

    if eval_rc != 0:
        raise RuntimeError(f"run_eval exited with code {eval_rc}; logs saved to {VOLUME_NAME}:/evals/{eval_slug}")

    summary_path = local_out / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.is_file() else {}
    return {
        "status": "completed",
        "eval_slug": eval_slug,
        "model_source": model_source,
        "served_name": served_name,
        "volume_path": f"{VOLUME_NAME}:/evals/{eval_slug}",
        "summary": summary,
    }


@app.local_entrypoint()
def main(
    bundle_path: str,
    eval_slug: str,
    model_source: str,
    served_name: str,
    splits_json: str = '["eval", "fresh"]',
    eval_n: int = 300,
    fresh_n: int = 300,
    repeats: int = 3,
    sampling_seed: int = 42,
    reasoning_effort: str = "low",
    max_workers: int = 24,
    modal_sandbox_app: str = "halo-sre-fix",
    modal_sandbox_image: str = "python:3.12-slim",
    overwrite: bool = False,
    spawn_only: bool = True,
) -> None:
    """Upload allowlisted code bundle to Modal Volume and spawn (or run) ``run_modal_eval``."""
    local_bundle = Path(bundle_path)
    if not local_bundle.is_file():
        raise FileNotFoundError(f"Missing local code bundle: {local_bundle}")
    splits = json.loads(splits_json)

    ts = time.strftime("%Y%m%d-%H%M%S", time.gmtime())
    bundle_rel = f"bundles/eval-{eval_slug}-{ts}.tar.gz"
    with volume.batch_upload(force=True) as batch:
        batch.put_file(str(local_bundle), bundle_rel)
    sys.stdout.write(f"[modal-eval] Uploaded code bundle -> volume '{VOLUME_NAME}':/{bundle_rel}\n")
    sys.stdout.flush()

    kwargs = {
        "bundle_relpath": bundle_rel,
        "eval_slug": eval_slug,
        "model_source": model_source,
        "served_name": served_name,
        "splits": splits,
        "eval_n": eval_n,
        "fresh_n": fresh_n,
        "repeats": repeats,
        "sampling_seed": sampling_seed,
        "reasoning_effort": reasoning_effort,
        "max_workers": max_workers,
        "modal_sandbox_app": modal_sandbox_app,
        "modal_sandbox_image": modal_sandbox_image,
        "overwrite": overwrite,
    }
    if spawn_only:
        call = run_modal_eval.spawn(**kwargs)
        sys.stdout.write(f"MODAL_EVAL_CALL_ID={call.object_id}\n")
        sys.stdout.flush()
    else:
        result = run_modal_eval.remote(**kwargs)
        sys.stdout.write(f"[modal-eval] Finished: {result.get('volume_path')}\n")
        sys.stdout.flush()
