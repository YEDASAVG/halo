"""Adapt ``sre_fix`` training configs and stage clean repo code for Hugging Face Jobs + Modal sandboxes.

Keeps ``competition/training/configs/*.yaml`` as the single source of truth for model, LoRA, GRPO and reward parity
while applying the Hopper (H200), Modal sandbox, network-group rollout URL, dataset and bucket output settings needed
inside an HF Jobs trainer container.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import shutil
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from ruamel.yaml import YAML

REPO_ROOT = Path(__file__).resolve().parents[2]

HF_DEFAULT_MODAL_APP = "halo-sre-fix"
HF_DEFAULT_MODAL_IMAGE = "python:3.12-slim"
HF_DEFAULT_MODAL_CPU = 2.0
HF_DEFAULT_MODAL_MEMORY_MB = 2048
HF_DEFAULT_MODAL_MAX_CONCURRENCY = 2
HF_DEFAULT_MODAL_MEMORY_LIMIT_MB = 1024
HF_DEFAULT_CONNECTION_TIMEOUT_S = 600.0
HF_DEFAULT_DATASET_PATH = "/tmp/sre_fix_data/train.jsonl"
HF_DEFAULT_OUTPUT_ROOT = "/tmp/checkpoints"
HF_ACTORS_PER_RANK = 4

# Strict allowlist of repo subtrees copied into an HF Jobs read-only code mount (no .env, .git, data or personal notes).
STAGE_INCLUDE_DIRS = (
    "halo",
    "scripts",
    "jinja-templates",
    "competition/sre_env",
    "competition/training",
    "competition/eval",
)
_STAGE_IGNORE_NAMES = frozenset({"__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache", ".git", ".DS_Store"})
_STAGE_IGNORE_SUFFIXES = (".pyc", ".pyo", ".log")

_YAML = YAML(typ="safe")
_YAML_OUT = YAML()
_YAML_OUT.default_flow_style = False


def build_modal_sandbox_options(
    *,
    app_name: str = HF_DEFAULT_MODAL_APP,
    image: str = HF_DEFAULT_MODAL_IMAGE,
    cpu: float = HF_DEFAULT_MODAL_CPU,
    memory_mb: int = HF_DEFAULT_MODAL_MEMORY_MB,
    max_concurrency: int = HF_DEFAULT_MODAL_MAX_CONCURRENCY,
    memory_limit_mb: int = HF_DEFAULT_MODAL_MEMORY_LIMIT_MB,
) -> dict[str, Any]:
    """Compact Modal sandbox sizing for lightweight Python/bash SRE services."""
    if not app_name.strip():
        raise ValueError("modal app_name must be non-empty")
    if not image.strip():
        raise ValueError("modal image must be non-empty")
    if memory_mb < max_concurrency * memory_limit_mb:
        raise ValueError(
            f"memory_mb={memory_mb} must hold max_concurrency={max_concurrency} runs at "
            f"memory_limit_mb={memory_limit_mb} MiB each"
        )
    return {
        "app_name": app_name,
        "image": image,
        "cpu": cpu,
        "memory_mb": memory_mb,
        "max_concurrency": max_concurrency,
        "memory_limit_mb": memory_limit_mb,
        "compile_memory_limit_mb": memory_limit_mb,
    }


def resolve_hf_server_configs(
    base_servers: Sequence[Mapping[str, Any]],
    *,
    network_group_prefix: str,
    server_alias_prefix: str = "vllm",
    port: int = 8000,
) -> list[dict[str, Any]]:
    """Rewrite localhost rollout URLs to HF Jobs network-group aliases while preserving per-server group ports."""
    if not base_servers:
        raise ValueError("base config must declare at least one rollout_server_configs entry")
    resolved: list[dict[str, Any]] = []
    for index, entry in enumerate(base_servers):
        if not isinstance(entry, Mapping) or not entry.get("url"):
            raise ValueError(f"rollout_server_configs[{index}] must be a mapping with 'url'")
        updated = dict(entry)
        updated["url"] = f"http://{network_group_prefix}{server_alias_prefix}-{index}:{port}"
        resolved.append(updated)
    return resolved


def reject_placeholder_values(config: Mapping[str, Any]) -> None:
    """Fail loud if White Circle policy or environment placeholders were not replaced yet."""
    serialized = json.dumps(config, default=str)
    if "REPLACE_" in serialized:
        raise ValueError("config still contains REPLACE_ placeholders; create and fill White Circle policy IDs first")


def build_hf_config(
    base_config: Mapping[str, Any],
    *,
    run_name: str,
    network_group_prefix: str,
    dataset_path: str = HF_DEFAULT_DATASET_PATH,
    output_dir: str | None = None,
    modal_app_name: str = HF_DEFAULT_MODAL_APP,
    modal_image: str = HF_DEFAULT_MODAL_IMAGE,
    server_alias_prefix: str = "vllm",
    num_servers: int | None = None,
    model_path: str | None = None,
    disable_wandb: bool = False,
    allow_placeholders: bool = False,
) -> dict[str, Any]:
    """Produce a validated HF Jobs + Modal training config derived from a base ``competition/training/configs`` YAML."""
    if not run_name.strip():
        raise ValueError("run_name must be non-empty")
    if not allow_placeholders:
        reject_placeholder_values(base_config)

    cfg = copy.deepcopy(dict(base_config))
    base_servers = cfg.get("rollout_server_configs")
    if not isinstance(base_servers, list) or not base_servers:
        raise ValueError("base config must define a non-empty rollout_server_configs list")

    if num_servers is not None:
        if num_servers < 1 or num_servers > len(base_servers):
            raise ValueError(f"num_servers={num_servers} must be between 1 and {len(base_servers)}")
        selected_servers = base_servers[:num_servers]
    else:
        selected_servers = base_servers

    trainer_gpus = len(selected_servers) * 2
    cfg["attn_implementation"] = "eager"

    env_kwargs = dict(cfg.get("environment_kwargs") or {})
    env_kwargs["sandbox_backend"] = "modal"
    env_kwargs["sandbox_options"] = build_modal_sandbox_options(app_name=modal_app_name, image=modal_image)
    cfg["environment_kwargs"] = env_kwargs

    cfg["rollout_actor_budget"] = trainer_gpus * HF_ACTORS_PER_RANK
    cfg["rollout_server_configs"] = resolve_hf_server_configs(
        selected_servers,
        network_group_prefix=network_group_prefix,
        server_alias_prefix=server_alias_prefix,
    )
    cfg["rollout_connection_timeout"] = max(
        float(cfg.get("rollout_connection_timeout") or 0.0),
        HF_DEFAULT_CONNECTION_TIMEOUT_S,
    )
    cfg["dataset"] = [dataset_path]
    cfg["output_dir"] = output_dir or f"{HF_DEFAULT_OUTPUT_ROOT}/{run_name}"
    if model_path:
        cfg["model_name_or_path"] = model_path
    if disable_wandb:
        cfg["report_to"] = ["none"]
    return cfg


def write_hf_config(base_path: Path, out_path: Path, **kwargs: Any) -> dict[str, Any]:
    """Read ``base_path``, apply :func:`build_hf_config` and write YAML to ``out_path``."""
    raw = _YAML.load(base_path.read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping):
        raise ValueError(f"{base_path} did not parse to a YAML mapping")
    run_name = kwargs.pop("run_name", None) or base_path.stem
    adapted = build_hf_config(raw, run_name=run_name, **kwargs)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as handle:
        _YAML_OUT.dump(adapted, handle)
    return adapted


def _stage_ignore(_directory: str, names: list[str]) -> set[str]:
    ignored: set[str] = set()
    for name in names:
        if (
            name in _STAGE_IGNORE_NAMES
            or name.startswith(".env")
            or any(name.endswith(suffix) for suffix in _STAGE_IGNORE_SUFFIXES)
        ):
            ignored.add(name)
    return ignored


def stage_code_dir(repo_root: Path, dest_dir: Path) -> Path:
    """Copy only the allowlisted runtime code subtrees into ``dest_dir`` and verify no secret files leaked."""
    repo_root = repo_root.resolve()
    dest_dir = dest_dir.resolve()
    dest_dir.mkdir(parents=True, exist_ok=True)

    for rel in STAGE_INCLUDE_DIRS:
        src = repo_root / rel
        if not src.is_dir():
            raise FileNotFoundError(f"required runtime directory missing: {src}")
        dst = dest_dir / rel
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(src, dst, ignore=_stage_ignore, symlinks=False)

    # Guardrail: fail loud if any .env or private walkthrough file ever appeared in the staged upload tree.
    for path in dest_dir.rglob("*"):
        if path.name.startswith(".env") or path.name == "WALKTHROUGH.md":
            raise RuntimeError(f"refusing staged upload containing restricted file: {path}")
    return dest_dir


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Prepare HF Jobs + Modal training configs and staged code mounts.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    render = subparsers.add_parser("render", help="Render an HF Jobs + Modal YAML config from a base config.")
    render.add_argument("--base", type=Path, required=True, help="Base YAML under competition/training/configs/.")
    render.add_argument("--out", type=Path, required=True, help="Destination YAML path.")
    render.add_argument("--run-name", default=None, help="Run name used under --output-dir when unset.")
    render.add_argument(
        "--network-group-prefix",
        default=None,
        help="HF_NETWORK_GROUP_PREFIX value (defaults to the environment variable).",
    )
    render.add_argument("--dataset", default=HF_DEFAULT_DATASET_PATH, help="Training JSONL path inside the container.")
    render.add_argument("--output-dir", default=None, help="Checkpoint output dir inside the container.")
    render.add_argument("--modal-app", default=HF_DEFAULT_MODAL_APP, help="Modal app name for sandboxes.")
    render.add_argument("--modal-image", default=HF_DEFAULT_MODAL_IMAGE, help="Container image for Modal sandboxes.")
    render.add_argument("--num-servers", type=int, default=None, help="Override rollout server count (1 or 2).")
    render.add_argument(
        "--model-path",
        default=None,
        help="Override model_name_or_path (e.g. /tmp/base_model synced from a private HF bucket).",
    )
    render.add_argument(
        "--disable-wandb-if-unset",
        action="store_true",
        help="Switch report_to to ['none'] when WANDB_API_KEY is unset or empty.",
    )
    render.add_argument(
        "--allow-placeholders",
        action="store_true",
        help="Permit REPLACE_ placeholders (dry-run preview only).",
    )

    stage = subparsers.add_parser("stage", help="Stage clean allowlisted code subtrees for an HF Jobs volume mount.")
    stage.add_argument("--repo-root", type=Path, default=REPO_ROOT, help="Repository root.")
    stage.add_argument("--out", type=Path, required=True, help="Destination directory outside the repo.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.command == "render":
        prefix = (
            args.network_group_prefix
            if args.network_group_prefix is not None
            else os.environ.get("HF_NETWORK_GROUP_PREFIX", "")
        )
        disable_wandb = bool(args.disable_wandb_if_unset and not os.environ.get("WANDB_API_KEY", "").strip())
        write_hf_config(
            args.base,
            args.out,
            run_name=args.run_name,
            network_group_prefix=prefix,
            dataset_path=args.dataset,
            output_dir=args.output_dir,
            modal_app_name=args.modal_app,
            modal_image=args.modal_image,
            num_servers=args.num_servers,
            model_path=args.model_path,
            disable_wandb=disable_wandb,
            allow_placeholders=args.allow_placeholders,
        )
        return 0
    if args.command == "stage":
        stage_code_dir(args.repo_root, args.out)
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
