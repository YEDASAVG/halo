"""Adapt ``sre_fix`` training configs and commands for single-container Modal Blackwell (B200) runs.

Follows White Circle's dual-image Modal recipe (``whitecircle/halo#447``): one Modal container built from
``public.ecr.aws/whitecircle/halo:blackwell-1.3.0`` plus the vLLM 0.32.0 runtime, weight-sync patches and GPT-OSS
parser plugins from ``public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0``. GPU 0 serves vLLM on localhost while
the remaining GPUs run ``torchrun`` with FlashAttention 4 (``flash_attention_4``) and push weights over localhost NVLink.
"""

from __future__ import annotations

import argparse
import copy
import os
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from ruamel.yaml import YAML

from competition.training.hf_config import (
    HF_ACTORS_PER_RANK,
    HF_DEFAULT_CONNECTION_TIMEOUT_S,
    HF_DEFAULT_DATASET_PATH,
    HF_DEFAULT_MODAL_APP,
    HF_DEFAULT_MODAL_IMAGE,
    HF_DEFAULT_OUTPUT_ROOT,
    build_modal_sandbox_options,
    reject_placeholder_values,
)

MODAL_TRAINER_IMAGE_BLACKWELL = "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"
MODAL_TRAINER_IMAGE_HOPPER = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
MODAL_VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
MODAL_VLLM_SITE = "/opt/vllm-env/lib/python3.12/site-packages"
MODAL_DEFAULT_VOLUME = "halo-sre-runs"
MODAL_DEFAULT_SECRET = "halo-sre-secrets"
MODAL_DEFAULT_GPU = "B200:3"
MODAL_DEFAULT_PORT = 8000
MODAL_DEFAULT_GROUP_PORT = 51216

# Only HF_TOKEN + standard runtime env vars are exposed to the vLLM subprocess (never Modal/WC/W&B credentials).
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

_YAML = YAML(typ="safe")
_YAML_OUT = YAML()
_YAML_OUT.default_flow_style = False


def parse_gpu_spec(gpu_spec: str) -> tuple[str, int]:
    """Parse a Modal GPU spec like ``B200:3`` or ``H200:4`` into ``(gpu_type, count)``."""
    parts = gpu_spec.strip().split(":")
    if len(parts) != 2 or not parts[0] or not parts[1].isdigit():
        raise ValueError(f"gpu_spec must look like 'B200:3' or 'H200:4', got {gpu_spec!r}")
    gpu_type = parts[0].upper()
    count = int(parts[1])
    if gpu_type not in {"B200", "H200", "H100"}:
        raise ValueError(f"unsupported Modal GPU type {gpu_type!r}; expected B200, H200 or H100")
    if count < 2 or count > 8:
        raise ValueError(f"Modal single-container GRPO needs 2..8 GPUs (vLLM + trainer), got {count}")
    return gpu_type, count


def default_attn_for_gpu(gpu_type: str) -> str:
    """Return the validated live-sink attention implementation for a Modal GPU architecture."""
    kind = gpu_type.upper()
    if kind == "B200":
        return "flash_attention_4"
    if kind in {"H200", "H100"}:
        return "eager"
    raise ValueError(f"unsupported GPU architecture {gpu_type!r}")


def build_vllm_serve_cmd(
    model: str,
    *,
    chat_template_path: str,
    vllm_tp: int = 1,
    port: int = MODAL_DEFAULT_PORT,
    gpu_memory_utilization: float = 0.85,
) -> list[str]:
    """Build the ``vllm-serve`` command with every load-bearing GPT-OSS RL flag."""
    if not model.strip():
        raise ValueError("model must be non-empty")
    if vllm_tp < 1:
        raise ValueError(f"vllm_tp must be >= 1, got {vllm_tp}")
    return [
        "vllm-serve",
        model,
        "--port",
        str(port),
        "--tensor-parallel-size",
        str(vllm_tp),
        "--gpu-memory-utilization",
        str(gpu_memory_utilization),
        "--dtype",
        "auto",
        "--weight-transfer-config",
        '{"backend":"nccl"}',
        "--moe-backend",
        "triton",
        "--enable-return-routed-experts",
        "--return-tokens-as-token-ids",
        "--logprobs-mode",
        "processed_logprobs",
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
    ]


def build_vllm_env(base_env: Mapping[str, str], *, vllm_gpu_ids: str) -> dict[str, str]:
    """Strip non-HF credentials from the vLLM subprocess env and pin its visible GPU(s)."""
    env = {k: v for k, v in base_env.items() if k not in VLLM_STRIPPED_ENV_KEYS}
    env["CUDA_VISIBLE_DEVICES"] = vllm_gpu_ids
    return env


def build_modal_config(
    base_config: Mapping[str, Any],
    *,
    run_name: str,
    trainer_gpus: int = 2,
    attn_implementation: str = "flash_attention_4",
    dataset_path: str = HF_DEFAULT_DATASET_PATH,
    output_dir: str | None = None,
    modal_app_name: str = HF_DEFAULT_MODAL_APP,
    modal_image: str = HF_DEFAULT_MODAL_IMAGE,
    vllm_port: int = MODAL_DEFAULT_PORT,
    group_port: int = MODAL_DEFAULT_GROUP_PORT,
    disable_wandb: bool = False,
    allow_placeholders: bool = False,
) -> dict[str, Any]:
    """Render a validated single-container Modal training config from a base ``competition/training/configs`` YAML."""
    if not run_name.strip():
        raise ValueError("run_name must be non-empty")
    if trainer_gpus < 1:
        raise ValueError(f"trainer_gpus must be >= 1, got {trainer_gpus}")
    if attn_implementation not in {"flash_attention_4", "eager"}:
        raise ValueError(f"unsupported attn_implementation {attn_implementation!r} for live-sink GPT-OSS RL")
    if not allow_placeholders:
        reject_placeholder_values(base_config)

    cfg = copy.deepcopy(dict(base_config))
    cfg["attn_implementation"] = attn_implementation

    env_kwargs = dict(cfg.get("environment_kwargs") or {})
    env_kwargs["sandbox_backend"] = "modal"
    env_kwargs["sandbox_options"] = build_modal_sandbox_options(app_name=modal_app_name, image=modal_image)
    cfg["environment_kwargs"] = env_kwargs

    cfg["rollout_actor_budget"] = trainer_gpus * HF_ACTORS_PER_RANK
    cfg["rollout_server_configs"] = [{"url": f"http://127.0.0.1:{vllm_port}", "group_port": group_port}]
    cfg["rollout_connection_timeout"] = max(
        float(cfg.get("rollout_connection_timeout") or 0.0),
        HF_DEFAULT_CONNECTION_TIMEOUT_S,
    )
    cfg["dataset"] = [dataset_path]
    cfg["output_dir"] = output_dir or f"{HF_DEFAULT_OUTPUT_ROOT}/{run_name}"
    if disable_wandb:
        cfg["report_to"] = ["none"]
    return cfg


def write_modal_config(base_path: Path, out_path: Path, **kwargs: Any) -> dict[str, Any]:
    """Read ``base_path``, apply :func:`build_modal_config` and write YAML to ``out_path``."""
    raw = _YAML.load(base_path.read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping):
        raise ValueError(f"{base_path} did not parse to a YAML mapping")
    run_name = kwargs.pop("run_name", None) or base_path.stem
    adapted = build_modal_config(raw, run_name=run_name, **kwargs)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as handle:
        _YAML_OUT.dump(adapted, handle)
    return adapted


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Render single-container Modal Blackwell/Hopper configs for sre_fix.")
    subparsers = parser.add_subparsers(dest="command", required=True)
    render = subparsers.add_parser("render", help="Render a Modal training YAML config from a base config.")
    render.add_argument("--base", type=Path, required=True)
    render.add_argument("--out", type=Path, required=True)
    render.add_argument("--run-name", default=None)
    render.add_argument("--trainer-gpus", type=int, default=2)
    render.add_argument("--attn-implementation", default="flash_attention_4")
    render.add_argument("--dataset", default=HF_DEFAULT_DATASET_PATH)
    render.add_argument("--output-dir", default=None)
    render.add_argument("--modal-app", default=HF_DEFAULT_MODAL_APP)
    render.add_argument("--modal-image", default=HF_DEFAULT_MODAL_IMAGE)
    render.add_argument("--vllm-port", type=int, default=MODAL_DEFAULT_PORT)
    render.add_argument("--group-port", type=int, default=MODAL_DEFAULT_GROUP_PORT)
    render.add_argument("--disable-wandb-if-unset", action="store_true")
    render.add_argument("--allow-placeholders", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.command == "render":
        disable_wandb = bool(args.disable_wandb_if_unset and not os.environ.get("WANDB_API_KEY", "").strip())
        write_modal_config(
            args.base,
            args.out,
            run_name=args.run_name,
            trainer_gpus=args.trainer_gpus,
            attn_implementation=args.attn_implementation,
            dataset_path=args.dataset,
            output_dir=args.output_dir,
            modal_app_name=args.modal_app,
            modal_image=args.modal_image,
            vllm_port=args.vllm_port,
            group_port=args.group_port,
            disable_wandb=disable_wandb,
            allow_placeholders=args.allow_placeholders,
        )
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
