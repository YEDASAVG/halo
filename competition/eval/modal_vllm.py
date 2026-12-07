"""Serve ``gpt-oss-20b`` (base or trained merged checkpoint) on Modal with Halo's patched vLLM image for evaluation.

Follows ``human-docs/modal.md`` ("Serving with vLLM"): installs the matching ``modal`` client into Halo's pinned vLLM
image so ``sitecustomize`` keeps Halo's vLLM patches active, disables dev routes (``VLLM_SERVER_DEV_MODE=0``), serves
with the five load-bearing gpt-oss flags, protects the endpoint with ``EVAL_API_KEY``, and scales to zero after 5 min.

Prerequisites (run once before serving):
    modal secret create sre-eval-secret HF_TOKEN=<hf_token> EVAL_API_KEY=<random_secret>

Serve ephemerally while running evals (stops automatically on Ctrl-C or idle):
    MODAL_IMAGE_BUILDER_VERSION=2025.06 MODAL_EVAL_MODEL=unsloth/gpt-oss-20b-BF16 \\
        modal serve competition/eval/modal_vllm.py
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import modal

REPO_ROOT = Path(__file__).resolve().parent.parent.parent

VLLM_IMAGE_TAG = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
DEFAULT_MODEL = "unsloth/gpt-oss-20b-BF16"
DEFAULT_GPU = "H100"
DEFAULT_PORT = 8000
DEFAULT_GPU_MEMORY_UTILIZATION = 0.90
DEFAULT_MAX_MODEL_LEN = 16384
DEFAULT_SCALEDOWN_WINDOW_S = 300
DEFAULT_STARTUP_TIMEOUT_S = 600.0
DEFAULT_TIMEOUT_S = 1800
DEFAULT_MAX_CONCURRENT_INPUTS = 64

CHAT_TEMPLATE_LOCAL_PATH = REPO_ROOT / "jinja-templates" / "gpt-oss" / "gpt-oss-harmony.jinja"
CHAT_TEMPLATE_REMOTE_PATH = "/jinja-templates/gpt-oss/gpt-oss-harmony.jinja"
CACHE_VOLUME_NAME = "halo-eval-cache"
SECRET_NAME = "sre-eval-secret"
APP_NAME = "halo-sre-eval-vllm"


def build_vllm_serve_command(
    model: str,
    *,
    port: int = DEFAULT_PORT,
    gpu_memory_utilization: float = DEFAULT_GPU_MEMORY_UTILIZATION,
    max_model_len: int = DEFAULT_MAX_MODEL_LEN,
    api_key: str | None = None,
    served_model_name: str | None = None,
    chat_template: str = CHAT_TEMPLATE_REMOTE_PATH,
) -> list[str]:
    """Build the ``vllm serve`` command with Halo's five load-bearing gpt-oss serving flags."""
    if not model or not model.strip():
        raise ValueError("model must be a non-empty Hugging Face model ID or checkpoint path")
    if not (1 <= port <= 65535):
        raise ValueError(f"port must be in 1..65535, got {port}")
    if not (0.1 <= gpu_memory_utilization <= 0.98):
        raise ValueError(f"gpu_memory_utilization must be in [0.1, 0.98], got {gpu_memory_utilization}")
    if max_model_len < 4096:
        raise ValueError(f"max_model_len must be >= 4096 for sre_fix episodes, got {max_model_len}")

    cmd = [
        "vllm",
        "serve",
        model.strip(),
        "--host",
        "0.0.0.0",
        "--port",
        str(port),
        "--tensor-parallel-size",
        "1",
        "--gpu-memory-utilization",
        str(gpu_memory_utilization),
        "--max-model-len",
        str(max_model_len),
        "--dtype",
        "auto",
        "--moe-backend",
        "triton",
        "--enable-prefix-caching",
        "--chat-template",
        chat_template,
        "--enable-auto-tool-choice",
        "--tool-parser-plugin",
        "/opt/gpt_oss_text_tool_parser.py",
        "--tool-call-parser",
        "gpt_oss_text",
        "--reasoning-parser-plugin",
        "/opt/gpt_oss_reasoning_parser.py",
        "--reasoning-parser",
        "openai_gptoss",
    ]
    if served_model_name and served_model_name.strip():
        cmd.extend(["--served-model-name", served_model_name.strip()])
    if api_key and api_key.strip():
        cmd.extend(["--api-key", api_key.strip()])
    return cmd


def _resolve_gpu() -> str:
    return os.environ.get("MODAL_EVAL_GPU", DEFAULT_GPU).strip() or DEFAULT_GPU


def _resolve_model() -> str:
    return os.environ.get("MODAL_EVAL_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL


def _resolve_max_model_len() -> int:
    raw = os.environ.get("MODAL_EVAL_MAX_MODEL_LEN", "").strip()
    return int(raw) if raw else DEFAULT_MAX_MODEL_LEN


def _resolve_gpu_memory_utilization() -> float:
    raw = os.environ.get("MODAL_EVAL_GPU_MEM", "").strip()
    return float(raw) if raw else DEFAULT_GPU_MEMORY_UTILIZATION


app = modal.App(APP_NAME)
cache_volume = modal.Volume.from_name(CACHE_VOLUME_NAME, create_if_missing=True, version=2)

# Keep Halo's PYTHONPATH ahead of Modal's so Halo's vLLM patches stay loaded (human-docs/modal.md#serving-with-vllm).
# Keep image env model-agnostic so switching between base and trained checkpoints reuses the cached Modal image.
_base_image = (
    modal.Image.from_registry(VLLM_IMAGE_TAG)
    .entrypoint([])
    .run_commands(f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}'")
    .env({"VLLM_SERVER_DEV_MODE": "0", "VLLM_ENFORCE_STRICT_TOOL_CALLING": "0", "HF_HOME": "/mnt/halo/hf"})
)
vllm_image = (
    _base_image.add_local_file(CHAT_TEMPLATE_LOCAL_PATH, CHAT_TEMPLATE_REMOTE_PATH, copy=True)
    if CHAT_TEMPLATE_LOCAL_PATH.is_file()
    else _base_image
)


def start_vllm_server(*, cache_dir: Path = Path("/mnt/halo/hf")) -> subprocess.Popen[bytes]:
    """Start Halo's patched vLLM server for ``MODAL_EVAL_MODEL`` with bearer-token auth."""
    api_key = os.environ.get("EVAL_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            f"EVAL_API_KEY is required inside Modal secret {SECRET_NAME!r} so the public eval endpoint is protected"
        )
    cache_dir.mkdir(parents=True, exist_ok=True)
    cmd = build_vllm_serve_command(
        _resolve_model(),
        port=DEFAULT_PORT,
        gpu_memory_utilization=_resolve_gpu_memory_utilization(),
        max_model_len=_resolve_max_model_len(),
        api_key=api_key,
        served_model_name=os.environ.get("MODAL_EVAL_SERVED_NAME", "").strip() or None,
    )
    return subprocess.Popen(cmd)  # noqa: S603 - fixed vllm serve argv validated by build_vllm_serve_command


@app.function(
    image=vllm_image,
    gpu=_resolve_gpu(),
    env={
        "MODAL_EVAL_MODEL": _resolve_model(),
        "MODAL_EVAL_SERVED_NAME": os.environ.get("MODAL_EVAL_SERVED_NAME", "").strip(),
        "MODAL_EVAL_MAX_MODEL_LEN": str(_resolve_max_model_len()),
        "MODAL_EVAL_GPU_MEM": str(_resolve_gpu_memory_utilization()),
    },
    volumes={"/mnt/halo": cache_volume},
    secrets=[modal.Secret.from_name(SECRET_NAME)],
    max_containers=1,
    scaledown_window=DEFAULT_SCALEDOWN_WINDOW_S,
    timeout=DEFAULT_TIMEOUT_S,
)
@modal.concurrent(max_inputs=DEFAULT_MAX_CONCURRENT_INPUTS)
@modal.web_server(port=DEFAULT_PORT, startup_timeout=DEFAULT_STARTUP_TIMEOUT_S)
def serve() -> None:
    """Modal web-server entrypoint."""
    start_vllm_server()
