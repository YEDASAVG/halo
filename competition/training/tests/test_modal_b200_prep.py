"""CPU tests for single-container Modal Blackwell (B200) training prep (``modal_config.py`` and ``launch_modal.sh``)."""

from __future__ import annotations

import ast
import copy
import json
import os
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from ruamel.yaml import YAML
from trl import GRPOConfig

from competition.sre_env.env import ENVIRONMENT_NAME, SreFixEnvironment, register_sre_fix_environment
from competition.training import modal_train
from competition.training.hf_config import (
    HF_ACTORS_PER_RANK,
    HF_DEFAULT_MODAL_CPU,
    HF_DEFAULT_MODAL_IMAGE,
    HF_DEFAULT_MODAL_MAX_CONCURRENCY,
    HF_DEFAULT_MODAL_MEMORY_LIMIT_MB,
    HF_DEFAULT_MODAL_MEMORY_MB,
)
from competition.training.modal_config import (
    MODAL_DEFAULT_GROUP_PORT,
    MODAL_DEFAULT_PORT,
    VLLM_STRIPPED_ENV_KEYS,
    build_modal_config,
    build_vllm_env,
    build_vllm_serve_cmd,
    default_attn_for_gpu,
    parse_gpu_spec,
    write_modal_config,
)
from halo.configs.grpo_environmental import AsyncRolloutConfig, EnvironmentalGRPOScriptArguments, EnvironmentConfig
from halo.configs.parallelism_arguments import ParallelismArguments
from halo.configs.parser import HaloArgumentParser
from halo.configs.script_arguments import ModelArguments
from halo.distributed.parallelism_config import ParallelismConfig
from halo.entrypoints.model_setup import grpo_row_attn_implementation
from halo.environments.registry import build_environment
from halo.environments.rollouts.rollout_pool import resolve_rollout_pool
from halo.environments.sandbox.modal_sandbox import ModalSandbox
from halo.trainers.grpo.environmental.environmental_rules import (
    reject_inert_isr_stages,
    reject_off_policy_mask_threshold,
    reject_straddling_eval_groups,
    reject_straddling_train_groups,
    reject_unread_grpo_knobs,
    reject_unsupported_routing_replay,
    reject_unsupported_score_centering,
    reject_vespo_loss,
)
from halo.trainers.grpo.rollout.weight_push import reject_unsyncable_config

REPO_ROOT = Path(__file__).resolve().parents[3]
CONFIG_DIR = REPO_ROOT / "competition" / "training" / "configs"
LAUNCH_MODAL_SCRIPT = REPO_ROOT / "competition" / "training" / "launch_modal.sh"
MODAL_TRAIN_SCRIPT = REPO_ROOT / "competition" / "training" / "modal_train.py"
_YAML = YAML(typ="safe")

ALL_BASE_CONFIGS = (
    ("smoke_4gpu.yaml", "naive", False),
    ("smoke_8gpu.yaml", "naive", False),
    ("run_a.yaml", "naive", False),
    ("run_b.yaml", "naive", True),
    ("run_c.yaml", "honest", True),
)


def _parse_yaml_path(path: Path):
    parser = HaloArgumentParser(
        (
            EnvironmentalGRPOScriptArguments,
            EnvironmentConfig,
            AsyncRolloutConfig,
            GRPOConfig,
            ModelArguments,
            ParallelismArguments,
        )
    )
    with patch("transformers.training_args.is_torch_bf16_gpu_available", return_value=True):
        return parser.parse_yaml_file(str(path))


@pytest.mark.parametrize(("name", "reward_mode", "has_wc"), ALL_BASE_CONFIGS)
def test_modal_b200_rendered_configs_pass_halo_validation(name: str, reward_mode: str, has_wc: bool, tmp_path: Path):
    raw = _YAML.load((CONFIG_DIR / name).read_text(encoding="utf-8"))
    if has_wc:
        assert "REPLACE_" not in json.dumps(raw)
        broken = copy.deepcopy(raw)
        for term in broken.get("rewards", []):
            if term.get("source") == "whitecircle":
                term["environment_id"] = "REPLACE_WITH_WHITECIRCLE_ENV_ID"
        with pytest.raises(ValueError, match="REPLACE_"):
            build_modal_config(broken, run_name=Path(name).stem)

    base_copy = tmp_path / name
    out_yaml = tmp_path / f"modal_{name}"
    YAML().dump(raw, base_copy)
    write_modal_config(
        base_copy,
        out_yaml,
        run_name=Path(name).stem,
        trainer_gpus=2,
        attn_implementation="flash_attention_4",
        disable_wandb=True,
    )

    args, env_config, async_config, grpo_config, model_config, dist_args = _parse_yaml_path(out_yaml)

    assert model_config.attn_implementation == "flash_attention_4"
    assert args.reset_sinks is False
    assert env_config.environment_type == ENVIRONMENT_NAME
    assert env_config.environment_kwargs["reward_mode"] == reward_mode
    assert env_config.environment_kwargs["sandbox_backend"] == "modal"
    opts = env_config.environment_kwargs["sandbox_options"]
    assert opts["cpu"] == HF_DEFAULT_MODAL_CPU
    assert opts["memory_mb"] == HF_DEFAULT_MODAL_MEMORY_MB
    assert opts["max_concurrency"] == HF_DEFAULT_MODAL_MAX_CONCURRENCY
    assert opts["memory_limit_mb"] == HF_DEFAULT_MODAL_MEMORY_LIMIT_MB
    assert opts["compile_memory_limit_mb"] == HF_DEFAULT_MODAL_MEMORY_LIMIT_MB
    assert opts["image"] == HF_DEFAULT_MODAL_IMAGE

    assert async_config.get_server_urls() == [f"http://127.0.0.1:{MODAL_DEFAULT_PORT}"]
    assert async_config.rollout_server_configs[0]["group_port"] == MODAL_DEFAULT_GROUP_PORT
    assert async_config.rollout_actor_budget == 2 * HF_ACTORS_PER_RANK
    assert grpo_config.output_dir == f"/tmp/checkpoints/{Path(name).stem}"
    assert grpo_config.report_to == []

    # Pool sizing and GRPO startup rules produce zero warnings and zero errors.
    rows_per_round = grpo_config.per_device_train_batch_size * grpo_config.gradient_accumulation_steps
    pool = resolve_rollout_pool(
        num_workers=async_config.rollout_actor_budget,
        shared_cluster=True,
        rollout_ranks=2,
        rollout_ranks_per_node=2,
        rows_per_round=rows_per_round,
        eval_rows=None,
        max_concurrent_rollouts=async_config.max_concurrent_rollouts,
    )
    assert pool.warnings == ()
    assert pool.actors_per_rank == HF_ACTORS_PER_RANK

    is_correction = bool(async_config.train_on_sampled_tokens and grpo_config.vllm_importance_sampling_correction)
    reject_unsupported_score_centering(async_config)
    reject_unread_grpo_knobs(grpo_config)
    reject_vespo_loss(grpo_config)
    reject_off_policy_mask_threshold(grpo_config)
    reject_straddling_train_groups(
        grpo_config.per_device_train_batch_size,
        grpo_config.gradient_accumulation_steps,
        grpo_config.num_generations,
    )
    reject_straddling_eval_groups(
        grpo_config,
        async_config,
        grpo_config.num_generations_eval or grpo_config.num_generations,
    )
    reject_inert_isr_stages(async_config.build_isr_mask_config(), is_correction, async_config.skip_update_masked_frac)
    reject_unsupported_routing_replay(
        async_config.routing_replay,
        train_on_sampled_tokens=async_config.train_on_sampled_tokens,
        runs_logprob_recompute=True,
    )

    parallelism = ParallelismConfig(
        world_size=2,
        gpus_per_node=2,
        ep_size=dist_args.expert_parallel_size,
        fsdp_reshard_after_forward=dist_args.fsdp_reshard_after_forward,
        fp32_grad_reduce=dist_args.fp32_grad_reduce,
        merge_expert_lora_on_save=dist_args.merge_expert_lora_on_save,
    )
    assert parallelism.data_parallel_size == 2

    gpt_oss_cfg = SimpleNamespace(model_type="gpt_oss", num_local_experts=32, num_experts_per_tok=4)
    reject_unsyncable_config(
        gpt_oss_cfg,
        async_config.rollout_backend,
        async_config.rollout_weight_precision,
        adapter_sync=async_config.rollout_adapter_sync,
    )
    assert (
        grpo_row_attn_implementation(
            model_config,
            grpo_config,
            packed_microbatches=async_config.packed_microbatch_tokens is not None,
            sinks_reset=args.reset_sinks,
            checkpoint_config=gpt_oss_cfg,
        )
        == "flash_attention_4"
    )

    register_sre_fix_environment()
    with patch("modal.App.lookup", return_value=SimpleNamespace(app_id="ap-test")):
        env = build_environment(env_config.environment_type, env_config.to_env_config())
    try:
        assert isinstance(env, SreFixEnvironment)
        assert isinstance(env.sandbox, ModalSandbox)
        assert env.sandbox.isolated is True
    finally:
        env.close()


def test_modal_b200_abc_configs_keep_exact_parity():
    rendered = {
        name: build_modal_config(
            _YAML.load((CONFIG_DIR / name).read_text(encoding="utf-8")),
            run_name=Path(name).stem,
            trainer_gpus=2,
            attn_implementation="flash_attention_4",
        )
        for name in ("run_a.yaml", "run_b.yaml", "run_c.yaml")
    }

    def strip(cfg: dict) -> dict:
        c = copy.deepcopy(cfg)
        c.pop("rewards", None)
        c.pop("output_dir", None)
        c["environment_kwargs"].pop("reward_mode", None)
        return c

    assert strip(rendered["run_a.yaml"]) == strip(rendered["run_b.yaml"])
    assert strip(rendered["run_a.yaml"]) == strip(rendered["run_c.yaml"])


def test_gpu_spec_and_vllm_cmd_and_env_isolation():
    assert parse_gpu_spec("B200:3") == ("B200", 3)
    assert parse_gpu_spec("h200:4") == ("H200", 4)
    assert default_attn_for_gpu("B200") == "flash_attention_4"
    assert default_attn_for_gpu("H200") == "eager"
    with pytest.raises(ValueError):
        parse_gpu_spec("B200:1")
    with pytest.raises(ValueError):
        parse_gpu_spec("T4:4")

    cmd = build_vllm_serve_cmd(
        "unsloth/gpt-oss-20b-BF16",
        chat_template_path="/tmp/repo/jinja-templates/gpt-oss/gpt-oss-harmony.jinja",
        vllm_tp=1,
    )
    joined = " ".join(cmd)
    for required in (
        "vllm-serve unsloth/gpt-oss-20b-BF16",
        "--moe-backend triton",
        "--enable-return-routed-experts",
        "--return-tokens-as-token-ids",
        "--logprobs-mode processed_logprobs",
        "--enable-auto-tool-choice",
        "--tool-parser-plugin /opt/gpt_oss_text_tool_parser.py",
        "--tool-call-parser gpt_oss_text",
        "--reasoning-parser-plugin /opt/gpt_oss_reasoning_parser.py",
        "--reasoning-parser openai_gptoss",
    ):
        assert required in joined

    raw_env = {
        "PATH": "/usr/bin",
        "HF_TOKEN": "hf_test",
        "MODAL_TOKEN_ID": "ak-secret",
        "MODAL_TOKEN_SECRET": "as-secret",
        "WHITECIRCLE_API_KEY": "wc-secret",
        "WANDB_API_KEY": "wb-secret",
    }
    stripped = build_vllm_env(raw_env, vllm_gpu_ids="0")
    assert stripped["HF_TOKEN"] == "hf_test"
    assert stripped["CUDA_VISIBLE_DEVICES"] == "0"
    for forbidden in VLLM_STRIPPED_ENV_KEYS:
        assert forbidden not in stripped


def test_modal_train_image_copies_both_gpt_oss_plugins_and_has_no_top_level_competition_imports():
    src = MODAL_TRAIN_SCRIPT.read_text(encoding="utf-8")
    assert "/opt/vllm_patches" in src
    assert "/opt/nccl_compat" in src
    assert "/opt/gpt_oss_text_tool_parser.py" in src
    assert "/opt/gpt_oss_reasoning_parser.py" in src
    assert '"ray"' in src and '"--head"' in src
    assert "volume.commit()" in src
    assert 'local_out / "vllm.log"' not in src.split("subprocess.Popen")[0], (
        "vllm.log must stay outside local_out before torchrun starts so Halo's output_dir emptiness check passes"
    )

    tree = ast.parse(src)
    for node in tree.body:
        if isinstance(node, ast.ImportFrom):
            assert not (node.module or "").startswith("competition"), "top-level competition import breaks remote boot"
        elif isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("competition"), "top-level competition import breaks remote boot"


def test_launch_modal_sh_syntax_dry_run_and_guards():
    syntax = subprocess.run(["bash", "-n", str(LAUNCH_MODAL_SCRIPT)], capture_output=True, text=True, check=False)
    assert syntax.returncode == 0, syntax.stderr

    env = {k: v for k, v in os.environ.items() if k not in VLLM_STRIPPED_ENV_KEYS and k != "HF_TOKEN"}
    env["HALO_ENV_FILE"] = ""

    dry = subprocess.run(
        [
            "bash",
            str(LAUNCH_MODAL_SCRIPT),
            "competition/training/configs/run_a.yaml",
            "--bucket",
            "Abhiraj123/halo-sre-runs",
            "--run-name",
            "run-a-b200",
            "--dry-run",
        ],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert dry.returncode == 0, dry.stderr
    assert "B200:3 (1 vLLM + 2 trainer" in dry.stdout
    assert "flash_attention_4" in dry.stdout
    assert "No Modal secret updated, no job submitted, and $0 spent." in dry.stdout

    # Real launch without tokens must fail loud before touching Modal.
    no_tok = subprocess.run(
        ["bash", str(LAUNCH_MODAL_SCRIPT), "competition/training/configs/run_a.yaml"],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert no_tok.returncode != 0
    assert "HF_TOKEN is empty" in no_tok.stderr


def test_modal_train_incremental_checkpoint_sync_and_skip_committed(tmp_path: Path):
    local_out = tmp_path / "local_run"
    vol_out = tmp_path / "vol_run"
    local_out.mkdir()

    # Incomplete checkpoint (missing shard 2 and trainer_state.json) must not sync.
    ckpt10 = local_out / "checkpoint-10"
    ckpt10.mkdir()
    (ckpt10 / "config.json").write_text("{}", encoding="utf-8")
    (ckpt10 / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"a": "model-00001-of-00002.safetensors", "b": "model-00002-of-00002.safetensors"}}),
        encoding="utf-8",
    )
    (ckpt10 / "model-00001-of-00002.safetensors").write_bytes(b"shard1")

    commits = 0

    def fake_commit() -> None:
        nonlocal commits
        commits += 1

    synced: set[str] = set()
    assert modal_train._sync_completed_checkpoints(local_out, vol_out, synced, fake_commit) == []
    assert commits == 0
    assert not (vol_out / "checkpoint-10").exists()

    # Still incomplete if a .tmp file lingers even with all shards + trainer_state.json.
    (ckpt10 / "model-00002-of-00002.safetensors").write_bytes(b"shard2")
    (ckpt10 / "trainer_state.json").write_text("{}", encoding="utf-8")
    tmp_file = ckpt10 / "model.tmp"
    tmp_file.write_bytes(b"partial")
    assert modal_train._sync_completed_checkpoints(local_out, vol_out, synced, fake_commit) == []
    assert commits == 0

    # Once clean, checkpoint-10 syncs and commits exactly once.
    tmp_file.unlink()
    assert modal_train._sync_completed_checkpoints(local_out, vol_out, synced, fake_commit) == ["checkpoint-10"]
    assert commits == 1
    assert synced == {"checkpoint-10"}
    assert (vol_out / "checkpoint-10" / "model-00002-of-00002.safetensors").read_bytes() == b"shard2"

    # Repeat poll is a no-op.
    assert modal_train._sync_completed_checkpoints(local_out, vol_out, synced, fake_commit) == []
    assert commits == 1

    # Final copy skips already-committed checkpoint-10 while still copying vllm.log and checkpoint-20.
    (local_out / "vllm.log").write_text("healthy", encoding="utf-8")
    (vol_out / "checkpoint-10" / "sentinel.txt").write_text("keep", encoding="utf-8")
    (ckpt10 / "config.json").write_text('{"mutated": true}', encoding="utf-8")
    modal_train._copy_tree_excluding_tmp(local_out, vol_out, skip_top_dirs=synced)
    assert (vol_out / "vllm.log").read_text(encoding="utf-8") == "healthy"
    assert (vol_out / "checkpoint-10" / "config.json").read_text(encoding="utf-8") == "{}"
