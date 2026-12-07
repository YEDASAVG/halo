"""Single-container Modal runner for ``sre_fix`` environmental GRPO on Blackwell B200.

Adapts White Circle's dual-image Modal recipe (``whitecircle/halo#447``):
- Base image: ``public.ecr.aws/whitecircle/halo:blackwell-1.3.0`` (FlashAttention 4 with live GPT-OSS sinks).
- vLLM runtime copied into ``/opt/vllm-env`` from ``public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`` together
  with ``/opt/vllm_patches``, ``/opt/nccl_compat``, and both GPT-OSS parser plugins.
- GPU 0 runs ``vllm-serve`` on ``127.0.0.1:8000``; GPUs ``1..N-1`` run ``torchrun`` with one shared capped Ray head.
- Checkpoints write to fast local NVMe (``/tmp/checkpoints/<run>``) during training; a background watcher
  copies and commits each completed ``checkpoint-N`` to Modal Volume ``halo-sre-runs`` as soon as it finishes
  saving, and ``finally:`` persists remaining logs/checkpoints (and optionally syncs to an HF Bucket).

Kept 100% self-contained at module import time (no top-level ``competition.*`` imports) so the remote Modal
container boots cleanly before extracting the staged allowlisted repo bundle onto ``/tmp/repo``.

Launch via the thin wrapper (handles Docker context, secret creation, staging and ``--dry-run``):
    bash competition/training/launch_modal.sh competition/training/configs/run_a.yaml --dry-run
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
import threading
import time
import urllib.request
from collections.abc import Callable
from pathlib import Path

import modal

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("halo.modal_train")

TRAINER_IMAGE_BLACKWELL = "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"
TRAINER_IMAGE_HOPPER = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
VLLM_SITE = "/opt/vllm-env/lib/python3.12/site-packages"
DEFAULT_GPU = "B200:3"
DEFAULT_VOLUME = "halo-sre-runs"
DEFAULT_SECRET = "halo-sre-secrets"
DEFAULT_PORT = 8000


def _parse_gpu_spec(gpu_spec: str) -> tuple[str, int]:
    parts = gpu_spec.strip().split(":")
    if len(parts) != 2 or not parts[0] or not parts[1].isdigit():
        raise ValueError(f"gpu_spec must look like 'B200:3' or 'H200:4', got {gpu_spec!r}")
    gpu_type = parts[0].upper()
    count = int(parts[1])
    if gpu_type not in {"B200", "H200", "H100"}:
        raise ValueError(f"unsupported Modal GPU type {gpu_type!r}")
    if count < 2 or count > 8:
        raise ValueError(f"Modal single-container GRPO needs 2..8 GPUs, got {count}")
    return gpu_type, count


GPU_SPEC = os.environ.get("HALO_MODAL_GPU", DEFAULT_GPU)
GPU_TYPE, GPU_COUNT = _parse_gpu_spec(GPU_SPEC)
TRAINER_IMAGE = TRAINER_IMAGE_BLACKWELL if GPU_TYPE == "B200" else TRAINER_IMAGE_HOPPER
VOLUME_NAME = os.environ.get("HALO_MODAL_VOLUME", DEFAULT_VOLUME)
SECRET_NAME = os.environ.get("HALO_MODAL_SECRET", DEFAULT_SECRET)
TIMEOUT_S = int(os.environ.get("HALO_MODAL_TIMEOUT_S", str(4 * 3600)))

image = (
    modal.Image.from_registry(TRAINER_IMAGE)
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

app = modal.App("halo-sre-train")
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True, version=2)


def _copy_tree_excluding_tmp(src: Path, dst: Path, *, skip_top_dirs: set[str] | None = None) -> None:
    """Copy local NVMe checkpoints onto the Modal Volume while skipping partial ``*.tmp*`` files."""
    if not src.exists():
        return
    skip_top = skip_top_dirs or set()
    dst.mkdir(parents=True, exist_ok=True)
    for item in sorted(src.rglob("*")):
        if ".tmp" in item.name:
            continue
        rel = item.relative_to(src)
        if rel.parts and rel.parts[0] in skip_top:
            continue
        target = dst / rel
        try:
            if item.is_dir():
                target.mkdir(parents=True, exist_ok=True)
            elif item.is_file():
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(item, target)
        except FileNotFoundError:
            continue


def _checkpoint_sort_key(ckpt_dir: Path) -> tuple[int, str]:
    suffix = ckpt_dir.name.removeprefix("checkpoint-")
    return (int(suffix), ckpt_dir.name) if suffix.isdigit() else (sys.maxsize, ckpt_dir.name)


def _is_complete_checkpoint(ckpt_dir: Path) -> bool:
    """Return True only when a Hugging Face checkpoint folder has all weights and ``trainer_state.json``."""
    try:
        if not ckpt_dir.is_dir():
            return False
        if not (ckpt_dir / "trainer_state.json").is_file() or not (ckpt_dir / "config.json").is_file():
            return False
        for item in ckpt_dir.rglob("*"):
            if ".tmp" in item.name:
                return False
        index_path = ckpt_dir / "model.safetensors.index.json"
        if index_path.is_file():
            weight_map = json.loads(index_path.read_text(encoding="utf-8")).get("weight_map")
            if not isinstance(weight_map, dict) or not weight_map:
                return False
            shards = set(weight_map.values())
            return all((ckpt_dir / shard).is_file() for shard in shards)
        return (ckpt_dir / "model.safetensors").is_file()
    except (OSError, json.JSONDecodeError, ValueError):
        return False


def _sync_completed_checkpoints(
    local_out: Path,
    vol_out: Path,
    synced: set[str],
    commit_fn: Callable[[], None],
) -> list[str]:
    """Copy and commit any newly finished ``checkpoint-*`` folders to the Modal Volume."""
    if not local_out.exists():
        return []
    newly_synced: list[str] = []
    for ckpt_dir in sorted(local_out.glob("checkpoint-*"), key=_checkpoint_sort_key):
        if ckpt_dir.name in synced or not _is_complete_checkpoint(ckpt_dir):
            continue
        dst_dir = vol_out / ckpt_dir.name
        try:
            logger.info("Mid-run sync: copying completed %s -> %s...", ckpt_dir.name, dst_dir)
            _copy_tree_excluding_tmp(ckpt_dir, dst_dir)
            if not _is_complete_checkpoint(dst_dir):
                logger.warning("Mid-run sync: %s incomplete after copy; will retry.", ckpt_dir.name)
                continue
            commit_fn()
            synced.add(ckpt_dir.name)
            newly_synced.append(ckpt_dir.name)
            logger.info("Mid-run sync: committed %s to Modal Volume '%s'.", ckpt_dir.name, VOLUME_NAME)
        except Exception as exc:
            logger.warning("Mid-run sync failed for %s (%s); will retry.", ckpt_dir.name, exc)
    return newly_synced


def _wait_for_vllm(server: subprocess.Popen[bytes], *, port: int, timeout_s: int, log_path: Path) -> None:
    """Poll localhost vLLM ``/health`` until HTTP 200 or fail loud with the server log tail."""
    deadline = time.monotonic() + timeout_s
    url = f"http://127.0.0.1:{port}/health"
    while True:
        rc = server.poll()
        if rc is not None:
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-4000:] if log_path.exists() else ""
            raise RuntimeError(
                f"vLLM exited early with code {rc} before becoming healthy.\n--- vLLM log tail ---\n{tail}"
            )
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


@app.function(
    image=image,
    gpu=GPU_SPEC,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name(SECRET_NAME)],
    timeout=TIMEOUT_S,
)
def train_sre(
    *,
    bundle_relpath: str,
    config_relpath: str,
    run_slug: str,
    model_id: str,
    vllm_tp: int = 1,
    train_n: int = 3000,
    modal_sandbox_app: str = "halo-sre-fix",
    modal_sandbox_image: str = "python:3.12-slim",
    hf_bucket: str = "",
    extra_args: list[str] | None = None,
) -> dict[str, object]:
    """Run vLLM + Halo environmental GRPO in one Modal container and persist checkpoints safely."""
    extra_args = list(extra_args or [])
    if vllm_tp < 1 or vllm_tp >= GPU_COUNT:
        raise ValueError(f"vllm_tp={vllm_tp} must leave at least 1 trainer GPU out of {GPU_COUNT}")
    trainer_gpus = GPU_COUNT - vllm_tp
    vllm_gpu_ids = ",".join(str(i) for i in range(vllm_tp))
    trainer_gpu_ids = ",".join(str(i) for i in range(vllm_tp, GPU_COUNT))

    for subdir in ("hf", "hf/datasets", "checkpoints", "bundles"):
        (Path("/mnt/halo") / subdir).mkdir(parents=True, exist_ok=True)
    volume.reload()

    bundle_path = Path("/mnt/halo") / bundle_relpath
    if not bundle_path.is_file():
        raise FileNotFoundError(f"Staged code bundle not found on volume: {bundle_path}")

    repo_dir = Path("/tmp/repo")
    if repo_dir.exists():
        shutil.rmtree(repo_dir)
    repo_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(bundle_path, "r:gz") as tar:
        tar.extractall(repo_dir, filter="data")

    if str(repo_dir) not in sys.path:
        sys.path.insert(0, str(repo_dir))
    from competition.training.modal_config import (  # noqa: PLC0415
        build_vllm_env,
        build_vllm_serve_cmd,
        default_attn_for_gpu,
    )

    attn_impl = default_attn_for_gpu(GPU_TYPE)
    local_out = Path(f"/tmp/checkpoints/{run_slug}")
    if local_out.exists():
        shutil.rmtree(local_out)
    local_out.mkdir(parents=True, exist_ok=True)
    vol_out = Path(f"/mnt/halo/checkpoints/{run_slug}")
    # Keep vLLM log outside local_out so Halo's fresh output_dir emptiness guard passes on startup.
    vllm_log_path = Path(f"/tmp/vllm-{run_slug}.log")

    trainer_env = {**os.environ, "PYTHONPATH": str(repo_dir)}

    # 1. Generate deterministic training tickets on fast local NVMe.
    subprocess.run(
        [
            "python3",
            "-m",
            "competition.sre_env.generate",
            "--split",
            "train",
            "--n",
            str(train_n),
            "--seed",
            "0",
            "--out",
            "/tmp/sre_fix_data",
        ],
        cwd=repo_dir,
        env=trainer_env,
        check=True,
    )

    # 2. Render validated single-container Modal YAML config.
    rendered_cfg = Path("/tmp/modal_run.yaml")
    subprocess.run(
        [
            "python3",
            "-m",
            "competition.training.modal_config",
            "render",
            "--base",
            config_relpath,
            "--out",
            str(rendered_cfg),
            "--run-name",
            run_slug,
            "--trainer-gpus",
            str(trainer_gpus),
            "--attn-implementation",
            attn_impl,
            "--dataset",
            "/tmp/sre_fix_data/train.jsonl",
            "--output-dir",
            str(local_out),
            "--modal-app",
            modal_sandbox_app,
            "--modal-image",
            modal_sandbox_image,
            "--disable-wandb-if-unset",
        ],
        cwd=repo_dir,
        env=trainer_env,
        check=True,
    )

    # 3. Start one shared capped Ray head so ranks do not spawn duplicate clusters.
    ray_cpus = trainer_gpus * 4 + 4
    subprocess.run(
        [
            "ray",
            "start",
            "--head",
            "--node-ip-address=127.0.0.1",
            "--port=6379",
            f"--num-cpus={ray_cpus}",
            "--num-gpus=0",
            "--include-dashboard=false",
            "--disable-usage-stats",
        ],
        cwd=repo_dir,
        env=trainer_env,
        check=True,
    )

    # 4. Launch vLLM on GPU 0 (stripped env: HF_TOKEN only, no Modal/WC/W&B keys).
    chat_template = str(repo_dir / "jinja-templates/gpt-oss/gpt-oss-harmony.jinja")
    vllm_cmd = build_vllm_serve_cmd(
        model_id,
        chat_template_path=chat_template,
        vllm_tp=vllm_tp,
        port=DEFAULT_PORT,
    )
    vllm_env = build_vllm_env(os.environ, vllm_gpu_ids=vllm_gpu_ids)
    logger.info("Starting vLLM on GPU(s) %s: %s", vllm_gpu_ids, " ".join(shlex.quote(c) for c in vllm_cmd))

    train_rc = 1
    synced_checkpoints: set[str] = set()
    stop_sync = threading.Event()
    sync_watcher: threading.Thread | None = None

    def _watch_checkpoints() -> None:
        while not stop_sync.wait(15.0):
            _sync_completed_checkpoints(local_out, vol_out, synced_checkpoints, volume.commit)

    with vllm_log_path.open("wb") as vllm_log:
        server = subprocess.Popen(vllm_cmd, env=vllm_env, cwd="/", stdout=vllm_log, stderr=subprocess.STDOUT)
        try:
            _wait_for_vllm(server, port=DEFAULT_PORT, timeout_s=900, log_path=vllm_log_path)
            logger.info("vLLM healthy on 127.0.0.1:8000. Persisting HF model cache to volume...")
            try:
                volume.commit()
            except Exception as exc:
                logger.warning("Mid-run HF cache commit skipped (%s); will commit on exit", exc)

            sync_watcher = threading.Thread(target=_watch_checkpoints, name="ckpt-vol-sync", daemon=True)
            sync_watcher.start()

            torchrun_cmd = [
                "torchrun",
                f"--nproc_per_node={trainer_gpus}",
                "competition/sre_env/train.py",
                str(rendered_cfg),
                "--ray_address=127.0.0.1:6379",
                *extra_args,
            ]
            run_env = {**trainer_env, "CUDA_VISIBLE_DEVICES": trainer_gpu_ids}
            logger.info(
                "Starting trainer on GPU(s) %s (%s, %s): %s",
                trainer_gpu_ids,
                GPU_TYPE,
                attn_impl,
                " ".join(shlex.quote(c) for c in torchrun_cmd),
            )
            proc = subprocess.run(torchrun_cmd, cwd=repo_dir, env=run_env, check=False)
            train_rc = proc.returncode
        finally:
            stop_sync.set()
            if sync_watcher is not None:
                sync_watcher.join(timeout=60)

            logger.info("Stopping Ray head and vLLM server...")
            subprocess.run(["ray", "stop", "--force"], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            if server.poll() is None:
                server.terminate()
                try:
                    server.wait(timeout=60)
                except subprocess.TimeoutExpired:
                    server.kill()
                    server.wait(timeout=15)

            if vllm_log_path.is_file():
                shutil.copy2(vllm_log_path, local_out / "vllm.log")

            logger.info(
                "Copying remaining checkpoints/logs %s -> %s (already committed: %s)...",
                local_out,
                vol_out,
                sorted(synced_checkpoints),
            )
            _copy_tree_excluding_tmp(local_out, vol_out, skip_top_dirs=synced_checkpoints)
            volume.commit()
            logger.info("Modal Volume '%s' committed.", VOLUME_NAME)

            if hf_bucket.strip() and any(local_out.iterdir()):
                remote_out = f"hf://buckets/{hf_bucket.strip()}/checkpoints/{run_slug}"
                logger.info("Syncing %s -> %s...", local_out, remote_out)
                sync_proc = subprocess.run(
                    ["hf", "buckets", "sync", str(local_out), remote_out, "--exclude", "*.tmp*"],
                    check=False,
                )
                logger.info("HF bucket sync exited with code %s.", sync_proc.returncode)

    if train_rc != 0:
        raise RuntimeError(f"Trainer exited with code {train_rc}; checkpoints up to last save were synced.")
    return {
        "status": "completed",
        "run_slug": run_slug,
        "gpu": GPU_SPEC,
        "attn_implementation": attn_impl,
        "volume_path": f"{VOLUME_NAME}:/checkpoints/{run_slug}",
        "hf_bucket": f"hf://buckets/{hf_bucket}/checkpoints/{run_slug}" if hf_bucket.strip() else "",
    }


@app.local_entrypoint()
def main(
    bundle_path: str,
    config_relpath: str,
    run_slug: str,
    model_id: str,
    vllm_tp: int = 1,
    train_n: int = 3000,
    modal_sandbox_app: str = "halo-sre-fix",
    modal_sandbox_image: str = "python:3.12-slim",
    hf_bucket: str = "",
    extra_args_json: str = "[]",
    spawn_only: bool = True,
) -> None:
    """Upload staged allowlisted code bundle to Modal Volume and spawn (or run) ``train_sre``."""
    local_bundle = Path(bundle_path)
    if not local_bundle.is_file():
        raise FileNotFoundError(f"Missing local code bundle: {local_bundle}")
    extra_args = json.loads(extra_args_json)
    if not isinstance(extra_args, list) or not all(isinstance(x, str) for x in extra_args):
        raise ValueError("extra_args_json must decode to a list of strings")

    ts = time.strftime("%Y%m%d-%H%M%S", time.gmtime())
    bundle_rel = f"bundles/{run_slug}-{ts}.tar.gz"
    with volume.batch_upload(force=True) as batch:
        batch.put_file(str(local_bundle), bundle_rel)
    sys.stdout.write(f"[modal] Uploaded code bundle -> volume '{VOLUME_NAME}':/{bundle_rel}\n")
    sys.stdout.flush()

    kwargs = {
        "bundle_relpath": bundle_rel,
        "config_relpath": config_relpath,
        "run_slug": run_slug,
        "model_id": model_id,
        "vllm_tp": vllm_tp,
        "train_n": train_n,
        "modal_sandbox_app": modal_sandbox_app,
        "modal_sandbox_image": modal_sandbox_image,
        "hf_bucket": hf_bucket,
        "extra_args": extra_args,
    }
    if spawn_only:
        call = train_sre.spawn(**kwargs)
        sys.stdout.write(f"MODAL_CALL_ID={call.object_id}\n")
        sys.stdout.flush()
    else:
        result = train_sre.remote(**kwargs)
        sys.stdout.write(f"[modal] Run finished: {result}\n")
        sys.stdout.flush()
