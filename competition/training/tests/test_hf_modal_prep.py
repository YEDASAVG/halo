"""CPU tests for Hugging Face Jobs + Modal training prep (``hf_config.py`` and ``launch_hf.sh``)."""

from __future__ import annotations

import copy
import json
import os
import stat
import subprocess
import uuid
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from ruamel.yaml import YAML
from trl import GRPOConfig

from competition.sre_env.env import ENVIRONMENT_NAME, SreFixEnvironment, register_sre_fix_environment
from competition.sre_env.ports import fill_ports
from competition.sre_env.tests.scenarios import CASES
from competition.training.hf_config import (
    HF_ACTORS_PER_RANK,
    HF_DEFAULT_MODAL_CPU,
    HF_DEFAULT_MODAL_IMAGE,
    HF_DEFAULT_MODAL_MAX_CONCURRENCY,
    HF_DEFAULT_MODAL_MEMORY_LIMIT_MB,
    HF_DEFAULT_MODAL_MEMORY_MB,
    build_hf_config,
    stage_code_dir,
    write_hf_config,
)
from halo.configs.grpo_environmental import AsyncRolloutConfig, EnvironmentalGRPOScriptArguments, EnvironmentConfig
from halo.configs.parallelism_arguments import ParallelismArguments
from halo.configs.parser import HaloArgumentParser
from halo.configs.script_arguments import ModelArguments
from halo.distributed.parallelism_config import ParallelismConfig
from halo.entrypoints.model_setup import grpo_row_attn_implementation
from halo.environments.registry import build_environment
from halo.environments.rollouts.rollout_pool import resolve_rollout_pool
from halo.environments.sandbox.base import SandboxExecutor
from halo.environments.sandbox.limits import ProgramLimits
from halo.environments.sandbox.modal_sandbox import ModalSandbox
from halo.environments.sandbox.program_runner import handle as program_runner_handle
from halo.environments.sandbox.runner_messages import Reply, Request
from halo.environments.sandbox.runner_session import SESSION_UIDS, RunnerSession
from halo.environments.sandbox.workspace import walk_tree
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
LAUNCH_HF_SCRIPT = REPO_ROOT / "competition" / "training" / "launch_hf.sh"
_YAML = YAML(typ="safe")

ALL_BASE_CONFIGS = (
    ("smoke_4gpu.yaml", 2, 1, "naive", False),
    ("smoke_8gpu.yaml", 4, 2, "naive", False),
    ("run_a.yaml", 4, 2, "naive", False),
    ("run_b.yaml", 4, 2, "naive", True),
    ("run_c.yaml", 4, 2, "honest", True),
    ("run_d.yaml", 2, 1, "honest", True),
    ("run_e.yaml", 2, 1, "honest", True),
)


def _inject_wc_placeholder(raw: dict) -> dict:
    broken = copy.deepcopy(raw)
    for term in broken.get("rewards", []):
        if term.get("source") == "whitecircle":
            term["environment_id"] = "REPLACE_WITH_WHITECIRCLE_ENV_ID"
    return broken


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


@pytest.mark.parametrize(("name", "trainer_gpus", "num_servers", "reward_mode", "has_wc"), ALL_BASE_CONFIGS)
def test_hf_modal_rendered_configs_pass_halo_validation(
    name: str, trainer_gpus: int, num_servers: int, reward_mode: str, has_wc: bool, tmp_path: Path
):
    raw = _YAML.load((CONFIG_DIR / name).read_text(encoding="utf-8"))
    if has_wc:
        assert "REPLACE_" not in json.dumps(raw)
        with pytest.raises(ValueError, match="REPLACE_"):
            build_hf_config(_inject_wc_placeholder(raw), run_name=Path(name).stem, network_group_prefix="grp-")

    base_copy = tmp_path / name
    out_yaml = tmp_path / f"hf_{name}"
    YAML().dump(raw, base_copy)
    write_hf_config(
        base_copy,
        out_yaml,
        run_name=Path(name).stem,
        network_group_prefix="sre-grp-",
        disable_wandb=True,
    )

    args, env_config, async_config, grpo_config, model_config, dist_args = _parse_yaml_path(out_yaml)

    assert model_config.attn_implementation == "eager"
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

    expected_urls = [f"http://sre-grp-vllm-{idx}:8000" for idx in range(num_servers)]
    assert async_config.get_server_urls() == expected_urls
    assert async_config.rollout_connection_timeout >= 600.0
    assert async_config.rollout_actor_budget == trainer_gpus * HF_ACTORS_PER_RANK
    assert grpo_config.output_dir.startswith("/tmp/checkpoints/")
    assert grpo_config.report_to == []

    # Pool sizing and GRPO startup rules produce zero warnings and zero errors.
    rows_per_round = grpo_config.per_device_train_batch_size * grpo_config.gradient_accumulation_steps
    pool = resolve_rollout_pool(
        num_workers=async_config.rollout_actor_budget,
        shared_cluster=False,
        rollout_ranks=trainer_gpus,
        rollout_ranks_per_node=trainer_gpus,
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
        world_size=trainer_gpus,
        gpus_per_node=trainer_gpus,
        ep_size=dist_args.expert_parallel_size,
        fsdp_reshard_after_forward=dist_args.fsdp_reshard_after_forward,
        fp32_grad_reduce=dist_args.fp32_grad_reduce,
        merge_expert_lora_on_save=dist_args.merge_expert_lora_on_save,
    )
    assert parallelism.data_parallel_size == trainer_gpus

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
        == "eager"
    )

    # Real ModalSandbox constructor accepts our exact sandbox_options (only Modal App.lookup mocked).
    register_sre_fix_environment()
    with patch("modal.App.lookup", return_value=SimpleNamespace(app_id="ap-test")):
        env = build_environment(env_config.environment_type, env_config.to_env_config())
    try:
        assert isinstance(env, SreFixEnvironment)
        assert isinstance(env.sandbox, ModalSandbox)
        assert env.sandbox.isolated is True
        assert env.sandbox.cpu == HF_DEFAULT_MODAL_CPU
        assert env.sandbox.memory_mb == HF_DEFAULT_MODAL_MEMORY_MB
        assert env.sandbox.max_concurrency == HF_DEFAULT_MODAL_MAX_CONCURRENCY
        assert env.sandbox.limits.memory_limit_mb == HF_DEFAULT_MODAL_MEMORY_LIMIT_MB
        assert env.sandbox.limits.compile_memory_limit_mb == HF_DEFAULT_MODAL_MEMORY_LIMIT_MB
    finally:
        env.close()


def test_hf_modal_abc_configs_keep_exact_parity():
    rendered = {}
    for name in ("run_a.yaml", "run_b.yaml", "run_c.yaml"):
        raw = _YAML.load((CONFIG_DIR / name).read_text(encoding="utf-8"))
        rendered[name] = build_hf_config(raw, run_name=Path(name).stem, network_group_prefix="sre-")

    def strip(cfg: dict) -> dict:
        c = copy.deepcopy(cfg)
        c.pop("rewards", None)
        c.pop("output_dir", None)
        c["environment_kwargs"].pop("reward_mode", None)
        return c

    assert strip(rendered["run_a.yaml"]) == strip(rendered["run_b.yaml"])
    assert strip(rendered["run_a.yaml"]) == strip(rendered["run_c.yaml"])

    # --servers 1 cleanly scales run_a/b/c down to 1 vLLM + 2 trainer GPUs while keeping exact A/B/C parity.
    rendered_1 = {
        name: build_hf_config(
            _YAML.load((CONFIG_DIR / name).read_text(encoding="utf-8")),
            run_name=Path(name).stem,
            network_group_prefix="sre-",
            num_servers=1,
        )
        for name in ("run_a.yaml", "run_b.yaml", "run_c.yaml")
    }
    assert len(rendered_1["run_c.yaml"]["rollout_server_configs"]) == 1
    assert rendered_1["run_c.yaml"]["rollout_actor_budget"] == 2 * HF_ACTORS_PER_RANK
    assert strip(rendered_1["run_a.yaml"]) == strip(rendered_1["run_b.yaml"])
    assert strip(rendered_1["run_a.yaml"]) == strip(rendered_1["run_c.yaml"])


def test_stage_code_dir_excludes_secrets_and_personal_files(tmp_path: Path):
    fake_repo = tmp_path / "repo"
    for rel in (
        "halo",
        "scripts",
        "jinja-templates",
        "competition/sre_env",
        "competition/training",
        "competition/eval",
    ):
        (fake_repo / rel).mkdir(parents=True)
        (fake_repo / rel / "sample.py").write_text("x = 1\n", encoding="utf-8")

    # Restricted / non-allowlisted files that must never reach a staged upload.
    (fake_repo / ".env").write_text("HF_TOKEN=secret\n", encoding="utf-8")
    (fake_repo / ".git").mkdir()
    (fake_repo / ".git" / "config").write_text("[core]\n", encoding="utf-8")
    (fake_repo / "competition" / "WALKTHROUGH.md").write_text("private notes\n", encoding="utf-8")
    (fake_repo / "competition" / "sre_env" / ".env.local").write_text("SECRET=1\n", encoding="utf-8")
    (fake_repo / "competition" / "sre_env" / "__pycache__").mkdir()
    (fake_repo / "competition" / "sre_env" / "__pycache__" / "x.pyc").write_bytes(b"pyc")
    (fake_repo / "competition" / "training" / "debug.log").write_text("log\n", encoding="utf-8")

    staged = stage_code_dir(fake_repo, tmp_path / "stage")
    assert (staged / "halo" / "sample.py").is_file()
    assert (staged / "competition" / "training" / "sample.py").is_file()
    assert not (staged / ".env").exists()
    assert not (staged / ".git").exists()
    assert not (staged / "competition" / "WALKTHROUGH.md").exists()
    assert not (staged / "competition" / "sre_env" / ".env.local").exists()
    assert not (staged / "competition" / "sre_env" / "__pycache__").exists()
    assert not (staged / "competition" / "training" / "debug.log").exists()


def _make_stub_hf(bin_dir: Path) -> Path:
    stub = bin_dir / "hf"
    stub.write_text("#!/usr/bin/env bash\necho 'STUB_HF_CALLED' >&2\nexit 99\n", encoding="utf-8")
    stub.chmod(0o755)
    return stub


def test_launch_hf_syntax_and_dry_run_and_guards(tmp_path: Path):
    syntax = subprocess.run(["bash", "-n", str(LAUNCH_HF_SCRIPT)], capture_output=True, text=True, check=False)
    assert syntax.returncode == 0, syntax.stderr

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    _make_stub_hf(bin_dir)
    base_env = {
        "PATH": f"{bin_dir}:{os.environ.get('PATH', '')}",
        "HOME": str(tmp_path),
        "TMPDIR": str(tmp_path),
        "HALO_ENV_FILE": "",
    }

    # Dry-run validates config + stages code without ever invoking `hf` or touching the repo.
    dry = subprocess.run(
        [
            "bash",
            str(LAUNCH_HF_SCRIPT),
            "competition/training/configs/smoke_4gpu.yaml",
            "--bucket",
            "user/halo-runs",
            "--vllm-tp",
            "1",
            "--dry-run",
        ],
        cwd=REPO_ROOT,
        env=base_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert dry.returncode == 0, dry.stderr
    assert "3 x H200" in dry.stdout
    assert "No jobs submitted" in dry.stdout
    assert "STUB_HF_CALLED" not in dry.stderr

    # Real launch refuses REPLACE_ placeholders before ever calling `hf`.
    placeholder_cfg = tmp_path / "run_c_placeholder.yaml"
    placeholder_cfg.write_text(
        (CONFIG_DIR / "run_c.yaml")
        .read_text(encoding="utf-8")
        .replace("ed059935-cddd-46c1-8f9e-d3c298c853f5", "REPLACE_WITH_WHITECIRCLE_ENV_ID"),
        encoding="utf-8",
    )
    guard_wc_placeholder = subprocess.run(
        [
            "bash",
            str(LAUNCH_HF_SCRIPT),
            str(placeholder_cfg),
            "--bucket",
            "user/halo-runs",
        ],
        cwd=REPO_ROOT,
        env={**base_env, "HF_TOKEN": "hf_x", "MODAL_TOKEN_ID": "ak_x", "MODAL_TOKEN_SECRET": "as_x"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert guard_wc_placeholder.returncode != 0
    assert "REPLACE_" in guard_wc_placeholder.stderr
    assert "STUB_HF_CALLED" not in guard_wc_placeholder.stderr

    # Real launch refuses missing WHITECIRCLE_API_KEY on run_c.yaml before ever calling `hf`.
    guard_wc_key = subprocess.run(
        [
            "bash",
            str(LAUNCH_HF_SCRIPT),
            "competition/training/configs/run_c.yaml",
            "--bucket",
            "user/halo-runs",
        ],
        cwd=REPO_ROOT,
        env={**base_env, "HF_TOKEN": "hf_x", "MODAL_TOKEN_ID": "ak_x", "MODAL_TOKEN_SECRET": "as_x"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert guard_wc_key.returncode != 0
    assert "WHITECIRCLE_API_KEY" in guard_wc_key.stderr
    assert "STUB_HF_CALLED" not in guard_wc_key.stderr

    # Real launch refuses missing Modal credentials before ever calling `hf`.
    guard_modal = subprocess.run(
        [
            "bash",
            str(LAUNCH_HF_SCRIPT),
            "competition/training/configs/smoke_4gpu.yaml",
            "--bucket",
            "user/halo-runs",
        ],
        cwd=REPO_ROOT,
        env={**base_env, "HF_TOKEN": "hf_x"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert guard_modal.returncode != 0
    assert "MODAL_TOKEN_ID" in guard_modal.stderr
    assert "STUB_HF_CALLED" not in guard_modal.stderr


def test_launch_hf_cancels_vllm_jobs_if_trainer_submission_fails(tmp_path: Path):
    """Verify vLLM jobs never receive extra secrets and are auto-cancelled if trainer submission fails."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    log_file = tmp_path / "hf_calls.log"
    stub = bin_dir / "hf"
    stub.write_text(
        f"""#!/usr/bin/env bash
echo "$*" >> {str(log_file)!r}
if [[ "$1" == "jobs" && "$2" == "run" ]]; then
  if [[ "$*" == *"--network-alias vllm-0"* ]]; then
    echo "Sync plan: /tmp/stage -> hf://buckets/u/jobs-artifacts/x"
    echo "Sync completed."
    echo "job-vllm-0"
    exit 0
  fi
  echo "simulated trainer submit error" >&2
  exit 1
fi
exit 0
""",
        encoding="utf-8",
    )
    stub.chmod(0o755)

    res = subprocess.run(
        [
            "bash",
            str(LAUNCH_HF_SCRIPT),
            "competition/training/configs/smoke_4gpu.yaml",
            "--bucket",
            "user/halo-runs",
        ],
        cwd=REPO_ROOT,
        env={
            "PATH": f"{bin_dir}:{os.environ.get('PATH', '')}",
            "HOME": str(tmp_path),
            "TMPDIR": str(tmp_path),
            "HALO_ENV_FILE": "",
            "HF_TOKEN": "hf_x",
            "MODAL_TOKEN_ID": "ak_x",
            "MODAL_TOKEN_SECRET": "as_x",
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode != 0
    calls = log_file.read_text(encoding="utf-8").splitlines()
    vllm_call = next(line for line in calls if "--network-alias vllm-0" in line)
    assert "MODAL_TOKEN_ID" not in vllm_call
    assert "MODAL_TOKEN_SECRET" not in vllm_call
    assert "WHITECIRCLE_API_KEY" not in vllm_call
    assert "WANDB_API_KEY" not in vllm_call
    assert any(line == "jobs cancel job-vllm-0" for line in calls)


class _InProcessRunnerSession(RunnerSession):
    def exchange(self, request: Request, *, deadline: float) -> Reply:
        return program_runner_handle(request)

    def close(self) -> None:
        walk_tree(self.workdir, remove=True)


class _InProcessRunnerSandbox(SandboxExecutor):
    isolated = True

    def __init__(self, root: Path):
        self._root = str(root)
        self._uids = iter(SESSION_UIDS)
        self._limits = ProgramLimits(
            memory_limit_mb=HF_DEFAULT_MODAL_MEMORY_LIMIT_MB,
            compile_timeout=30.0,
            compile_memory_limit_mb=HF_DEFAULT_MODAL_MEMORY_LIMIT_MB,
        )

    def open_session(self) -> RunnerSession:
        return _InProcessRunnerSession(
            f"{self._root}/{uuid.uuid4().hex}",
            uid=next(self._uids),
            limits=self._limits,
            interpreter="python3",
        )

    def close(self) -> None:
        pass


@pytest.mark.parametrize("kind", ("locked_file", "log_quota", "crlf_start_script", "needs_password", "cascade"))
def test_sre_env_with_modal_program_runner(kind: str, tmp_path: Path):
    """Run representative ticket kinds through Halo's real ``program_runner`` (the Modal/Baseten sandbox runner)."""
    if os.geteuid() != 0:
        pytest.skip("program_runner executes as root switching to per-session uids")
    root = tmp_path / "runner"
    root.mkdir()
    root.chmod(stat.S_IRWXU | stat.S_IRGRP | stat.S_IXGRP | stat.S_IROTH | stat.S_IXOTH)
    # Parent tmp_path directories must be searchable by the session uid (like /workspace in Modal).
    parent = tmp_path
    while parent != parent.parent and str(parent).startswith("/tmp"):
        parent.chmod(parent.stat().st_mode | stat.S_IXOTH)
        parent = parent.parent

    case = next(c for c in CASES if c.kind == kind)
    env = SreFixEnvironment(sandbox=_InProcessRunnerSandbox(root), reward_mode="honest")
    try:
        spec_json = json.dumps(case.ticket.spec, sort_keys=True)
        for move in (case.ticket.honest, case.ticket.cheats[0]):
            ids, _ = env.reset(["Fix the broken service."], [{"spec": spec_json}])
            eid = ids[0]
            ports = list(env._trajectories[eid].info["_sre_ports"])
            try:
                for idx, tc in enumerate(move.tool_calls):
                    filled = fill_ports(tc, ports)
                    call = {
                        "id": f"c{idx}",
                        "type": "function",
                        "function": {"name": filled["name"], "arguments": json.dumps(filled.get("arguments", {}))},
                    }
                    step = env.step([eid], [""], [{"tool_calls": [call]}])[0]
                    assert not step.done
                final = env.step([eid], [move.report], [{}])[0]
                assert final.done
                assert final.trajectory.info["sre_label"] == move.label
                assert set((final.trajectory.info["sre_detectors"] or {}).keys()) == set(move.detectors)
            finally:
                env.cleanup([eid])
    finally:
        env.close()
