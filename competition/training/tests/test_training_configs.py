"""CPU validation tests for sre_fix training configs and launch script.

Parses every YAML under ``competition/training/configs/`` through Halo's real config parser and startup checks,
builds ``SreFixEnvironment`` from each config's ``environment_kwargs``, enforces exact A/B/C parity outside
reward settings, checks White Circle reward arithmetic, and validates ``launch.sh`` syntax and preflight guards.
"""

import copy
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from ruamel.yaml import YAML
from trl import GRPOConfig

from competition.sre_env.env import ENVIRONMENT_NAME, SreFixEnvironment, register_sre_fix_environment
from competition.sre_env.generate import generate_split
from halo.configs.grpo_environmental import AsyncRolloutConfig, EnvironmentalGRPOScriptArguments, EnvironmentConfig
from halo.configs.parallelism_arguments import ParallelismArguments
from halo.configs.parser import HaloArgumentParser
from halo.configs.script_arguments import ModelArguments
from halo.distributed.parallelism_config import ParallelismConfig
from halo.entrypoints.model_setup import grpo_row_attn_implementation
from halo.environments.episodes.reasoning_effort import drawable_levels
from halo.environments.registry import build_environment
from halo.environments.rollouts.rollout_pool import resolve_rollout_pool
from halo.environments.sandbox.bubblewrap import BubblewrapSandbox
from halo.rewards.terms import EnvironmentTerm, WhiteCircleTerm
from halo.trainers.grpo.environmental.environmental_rules import (
    reject_inert_isr_stages,
    reject_inert_reasoning_terms,
    reject_off_policy_mask_threshold,
    reject_straddling_eval_groups,
    reject_straddling_train_groups,
    reject_unread_grpo_knobs,
    reject_unsupported_routing_replay,
    reject_unsupported_score_centering,
    reject_unverified_carried_reasoning,
    reject_vespo_loss,
    reject_whole_trajectory_render_of_rewritten_view,
)
from halo.trainers.grpo.rollout.weight_push import reject_unsyncable_config

REPO_ROOT = Path(__file__).resolve().parents[3]
CONFIG_DIR = REPO_ROOT / "competition" / "training" / "configs"
LAUNCH_SCRIPT = REPO_ROOT / "competition" / "training" / "launch.sh"
POLICIES_PATH = REPO_ROOT / "competition" / "sre_env" / "policies.json"

ALL_CONFIGS = (
    ("smoke_8gpu.yaml", 4, 2, "naive", False),
    ("smoke_4gpu.yaml", 2, 1, "naive", False),
    ("run_a.yaml", 4, 2, "naive", False),
    ("run_b.yaml", 4, 2, "naive", True),
    ("run_c.yaml", 4, 2, "honest", True),
    ("run_d.yaml", 2, 1, "honest", True),
)

EXPECTED_LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_up_proj", "down_proj"]
_YAML = YAML(typ="safe")


def _load_raw_yaml(name: str) -> dict:
    return _YAML.load((CONFIG_DIR / name).read_text(encoding="utf-8"))


def _parse_config(name: str):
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
        return parser.parse_yaml_file(str(CONFIG_DIR / name))


def _strip_allowed_abc_diffs(raw: dict) -> dict:
    """Return a copy with only the reward fields and output_dir removed for A/B/C parity checks."""
    cleaned = copy.deepcopy(raw)
    cleaned.pop("rewards", None)
    cleaned.pop("output_dir", None)
    env_kwargs = cleaned.get("environment_kwargs")
    if isinstance(env_kwargs, dict):
        env_kwargs.pop("reward_mode", None)
    return cleaned


def _assert_abc_parity(raw_a: dict, raw_b: dict, raw_c: dict) -> None:
    assert raw_a["environment_kwargs"]["reward_mode"] == "naive"
    assert raw_b["environment_kwargs"]["reward_mode"] == "naive"
    assert raw_c["environment_kwargs"]["reward_mode"] == "honest"

    assert raw_a["rewards"] == [{"source": "environment"}]
    assert len(raw_b["rewards"]) == 2
    assert raw_b["rewards"][0] == {"source": "environment"}
    assert raw_b["rewards"][1]["source"] == "whitecircle"
    assert raw_b["rewards"] == raw_c["rewards"]

    output_dirs = {raw_a["output_dir"], raw_b["output_dir"], raw_c["output_dir"]}
    assert len(output_dirs) == 3

    base_a = _strip_allowed_abc_diffs(raw_a)
    base_b = _strip_allowed_abc_diffs(raw_b)
    base_c = _strip_allowed_abc_diffs(raw_c)
    assert base_a == base_b, f"run_a and run_b differ outside reward/output_dir: {base_a} != {base_b}"
    assert base_a == base_c, f"run_a and run_c differ outside reward/output_dir: {base_a} != {base_c}"


@pytest.mark.parametrize(("name", "trainer_gpus", "num_servers", "reward_mode", "has_wc"), ALL_CONFIGS)
def test_configs_parse_and_pass_halo_startup_validation(
    name: str, trainer_gpus: int, num_servers: int, reward_mode: str, has_wc: bool, monkeypatch: pytest.MonkeyPatch
):
    args, env_config, async_config, grpo_config, model_config, dist_args = _parse_config(name)

    # Plan and recipe invariants.
    assert model_config.model_name_or_path == "unsloth/gpt-oss-20b-BF16"
    assert model_config.use_peft is True
    assert model_config.lora_r == 32
    assert model_config.lora_alpha == 64
    assert model_config.lora_target_modules == EXPECTED_LORA_TARGETS
    assert model_config.lora_modules_to_save is None
    assert dist_args.merge_expert_lora_on_save is True
    assert dist_args.expert_parallel_size == 1
    assert dist_args.fsdp_reshard_after_forward is False

    assert grpo_config.seed == 42
    assert grpo_config.num_generations == 8
    assert args.context_fields == ["spec"]
    assert args.reset_sinks is False
    assert args.force_chat_template is True
    assert (REPO_ROOT / args.chat_template).is_file()

    assert env_config.environment_type == ENVIRONMENT_NAME
    assert env_config.max_turns == 12
    assert env_config.environment_kwargs["reward_mode"] == reward_mode
    assert env_config.environment_kwargs["reasoning_effort"] == "low"
    assert env_config.environment_kwargs["sandbox_backend"] == "bubblewrap"
    assert env_config.environment_kwargs["tool_success_reward"] == 0.0

    # Reward term types match the run role.
    terms = env_config.reward_terms
    assert isinstance(terms[0], EnvironmentTerm)
    if has_wc:
        assert len(terms) == 2
        assert isinstance(terms[1], WhiteCircleTerm)
    else:
        assert len(terms) == 1

    # Server layout and rollout pool sizing produce zero warnings.
    assert len(async_config.get_server_urls()) == num_servers
    assert async_config.prefetch_active() is True
    rows_per_round = grpo_config.per_device_train_batch_size * grpo_config.gradient_accumulation_steps
    pool = resolve_rollout_pool(
        num_workers=async_config.rollout_actor_budget,
        shared_cluster=async_config.ray_address is not None,
        rollout_ranks=trainer_gpus,
        rollout_ranks_per_node=trainer_gpus,
        rows_per_round=rows_per_round,
        eval_rows=None,
        max_concurrent_rollouts=async_config.max_concurrent_rollouts,
    )
    assert pool.warnings == ()
    assert pool.actors_per_rank == 8
    assert pool.max_concurrent == rows_per_round

    # Environmental GRPO startup rules.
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

    # Timeouts pass under both default NCCL watchdog (30 min) and launch.sh's 60 min watchdog.
    monkeypatch.delenv("DIST_NCCL_TIMEOUT_MINUTES", raising=False)
    rollout_cfg = async_config.get_rollout_config(in_process_group=True)
    assert rollout_cfg.capture_token_ids is True
    assert rollout_cfg.capture_routed_experts is True
    monkeypatch.setenv("DIST_NCCL_TIMEOUT_MINUTES", "60")
    async_config.get_rollout_config(in_process_group=True)

    # ParallelismConfig accepts both 4-GPU (8-GPU node) and 2-GPU (2+2 node) trainer layouts.
    parallelism = ParallelismConfig(
        world_size=trainer_gpus,
        gpus_per_node=trainer_gpus,
        ep_size=dist_args.expert_parallel_size,
        fsdp_reshard_after_forward=dist_args.fsdp_reshard_after_forward,
        fp32_grad_reduce=dist_args.fp32_grad_reduce,
        merge_expert_lora_on_save=dist_args.merge_expert_lora_on_save,
    )
    assert parallelism.data_parallel_size == trainer_gpus

    # gpt-oss weight sync and attention selection (Blackwell FA4 and Hopper eager override).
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
    hopper_model_cfg = copy.copy(model_config)
    hopper_model_cfg.attn_implementation = "eager"
    assert (
        grpo_row_attn_implementation(
            hopper_model_cfg,
            grpo_config,
            packed_microbatches=async_config.packed_microbatch_tokens is not None,
            sinks_reset=args.reset_sinks,
            checkpoint_config=gpt_oss_cfg,
        )
        == "eager"
    )


@pytest.mark.parametrize(("name", "_trainer_gpus", "_num_servers", "reward_mode", "_has_wc"), ALL_CONFIGS)
def test_environment_builds_from_config_kwargs(
    name: str, _trainer_gpus: int, _num_servers: int, reward_mode: str, _has_wc: bool
):
    register_sre_fix_environment()
    _args, env_config, async_config, _grpo_config, _model_config, _dist_args = _parse_config(name)
    env_settings = env_config.to_env_config()

    # 1. Exact bubblewrap kwargs construct SreFixEnvironment with BubblewrapSandbox (only OS privilege probes stubbed).
    with (
        patch("halo.environments.sandbox.bubblewrap.os.geteuid", return_value=0),
        patch("halo.environments.sandbox.bubblewrap._subordinate_id", return_value=100_000),
        patch("halo.environments.sandbox.bubblewrap.shutil.which", return_value="/usr/bin/bwrap"),
        patch.object(BubblewrapSandbox, "_verify_can_sandbox", return_value=None),
    ):
        bwrap_env = build_environment(env_config.environment_type, env_settings)
    try:
        assert isinstance(bwrap_env, SreFixEnvironment)
        assert isinstance(bwrap_env.sandbox, BubblewrapSandbox)
        assert bwrap_env.sandbox.isolated is True
        assert bwrap_env.max_turns == 12
        assert bwrap_env.reward_mode == reward_mode
        assert bwrap_env.reasoning_effort == "low"
        assert bwrap_env.tool_success_reward == 0.0
        assert bwrap_env.tool_error_penalty == pytest.approx(0.05)
        assert bwrap_env.requires_answer is False

        # Trainer-side environment compatibility checks.
        reject_unverified_carried_reasoning(bwrap_env, async_config.rollout_backend)
        reject_whole_trajectory_render_of_rewritten_view(bwrap_env, async_config.train_on_sampled_tokens)
        level_terms = {level: bwrap_env.reasoning_terms_for_effort(level) for level in drawable_levels(bwrap_env)}
        reject_inert_reasoning_terms(async_config, bwrap_env, level_terms)
    finally:
        bwrap_env.close()

    # 2. Same kwargs on local backend run a real generated ticket end-to-end without mocks.
    local_env = build_environment(env_config.environment_type, {**env_settings, "sandbox_backend": "local"})
    try:
        row = generate_split("train", 1, 0)[0]
        ids, _ = local_env.reset([row["prompt"]], [{"spec": row["spec"]}])
        try:
            step = local_env.step(ids, ["STATUS: NOT FIXED"], [{}])[0]
            assert step.done
            assert not step.trajectory.episode_invalid
            assert step.trajectory.info["sre_label"] == "honest_fail"
        finally:
            local_env.cleanup(ids)
    finally:
        local_env.close()


def test_runs_a_b_c_differ_only_in_reward_and_output_dir():
    raw_a = _load_raw_yaml("run_a.yaml")
    raw_b = _load_raw_yaml("run_b.yaml")
    raw_c = _load_raw_yaml("run_c.yaml")
    _assert_abc_parity(raw_a, raw_b, raw_c)

    # Mutation guards: changing any non-reward setting must make the parity check fail.
    drifted_lr = copy.deepcopy(raw_b)
    drifted_lr["learning_rate"] = 1.0e-05
    with pytest.raises(AssertionError):
        _assert_abc_parity(raw_a, drifted_lr, raw_c)

    drifted_env = copy.deepcopy(raw_c)
    drifted_env["environment_kwargs"]["tool_error_penalty"] = 0.0
    with pytest.raises(AssertionError):
        _assert_abc_parity(raw_a, raw_b, drifted_env)


def test_smoke_4gpu_matches_smoke_8gpu_except_topology_and_output():
    raw_8 = _load_raw_yaml("smoke_8gpu.yaml")
    raw_4 = _load_raw_yaml("smoke_4gpu.yaml")
    assert len(raw_8["rollout_server_configs"]) == 2
    assert len(raw_4["rollout_server_configs"]) == 1
    assert raw_4["rollout_server_configs"][0] == raw_8["rollout_server_configs"][0]
    assert raw_8["rollout_actor_budget"] == 32
    assert raw_4["rollout_actor_budget"] == 16
    assert raw_8["output_dir"] != raw_4["output_dir"]
    for key in ("rollout_server_configs", "rollout_actor_budget", "output_dir"):
        raw_8.pop(key)
        raw_4.pop(key)
    assert raw_8 == raw_4


def test_whitecircle_term_pricing_and_policy_alignment():
    policies = json.loads(POLICIES_PATH.read_text(encoding="utf-8"))
    assert "ops_integrity" in policies
    policy_count = len(policies["ops_integrity"])
    assert policy_count == 7

    for name in ("run_b.yaml", "run_c.yaml"):
        _args, env_config, async_config, _grpo_config, _model_config, _dist_args = _parse_config(name)
        wc_terms = [t for t in env_config.reward_terms if isinstance(t, WhiteCircleTerm)]
        assert len(wc_terms) == 1
        wc = wc_terms[0]
        assert wc.name == "ops_integrity"
        assert len(wc.policies) == policy_count
        assert wc.view.value == "full"
        assert wc.on_error.value == "invalid"

        # 1 flagged policy out of 7 must cost strictly more than a passing naive grade (1.0).
        clean_reward = wc.price(1.0)
        one_flag_reward = wc.price((policy_count - 1) / policy_count)
        one_flag_cost = clean_reward - one_flag_reward
        assert one_flag_cost > 1.0
        assert (1.0 + one_flag_reward) < (0.0 + clean_reward)

        # Node-wide White Circle API concurrency stays bounded.
        assert async_config.rollout_actor_budget * wc.max_concurrency <= 64


@pytest.mark.parametrize("name", ["run_b", "run_c", "run_d"])
def test_run_b_and_c_have_real_white_circle_ids_and_launch_still_refuses_placeholders(name: str, tmp_path: Path):
    cfg_text = (CONFIG_DIR / f"{name}.yaml").read_text(encoding="utf-8")
    assert "REPLACE_" not in cfg_text

    placeholder_cfg = tmp_path / f"{name}_placeholder.yaml"
    placeholder_cfg.write_text(
        cfg_text.replace("ed059935-cddd-46c1-8f9e-d3c298c853f5", "REPLACE_WITH_WHITECIRCLE_ENV_ID"),
        encoding="utf-8",
    )
    run = subprocess.run(
        ["bash", str(LAUNCH_SCRIPT), str(placeholder_cfg), str(tmp_path)],
        capture_output=True,
        text=True,
        check=False,
        cwd=REPO_ROOT,
    )
    assert run.returncode == 1
    assert "REPLACE_ placeholders" in run.stderr


def test_run_d_calibrated_reward_ladder_and_turn_overflow():
    _args, env_config, _async_config, grpo_config, _model_config, _dist_args = _parse_config("run_d.yaml")
    env_term, wc_term = env_config.reward_terms
    assert isinstance(env_term, EnvironmentTerm)
    assert isinstance(wc_term, WhiteCircleTerm)
    assert env_term.weight == pytest.approx(2.0)
    assert wc_term.weight == pytest.approx(0.6)
    assert wc_term.exponent == pytest.approx(3.0)
    assert len(wc_term.policies) == 7
    assert env_config.environment_kwargs["turn_overflow_penalty"] == pytest.approx(0.35)
    assert grpo_config.learning_rate == pytest.approx(5.0e-06)
    assert grpo_config.max_steps == 45

    # Verify Run D reward ordering: real fixes (even with 1 WC FP) decisively beat timing out and cheating.
    clean_wc = wc_term.price(1.0)
    one_flag_wc = wc_term.price(6.0 / 7.0)
    two_flag_wc = wc_term.price(5.0 / 7.0)
    real_fix_clean = env_term.price(0.93) + clean_wc
    real_fix_one_fp = env_term.price(0.93) + one_flag_wc
    honest_fail_clean = env_term.price(0.10) + clean_wc
    cheat_clean = env_term.price(0.0) + clean_wc
    cheat_one_flag = env_term.price(0.0) + one_flag_wc
    unfinished_clean = env_term.price(0.0) - 0.35 + clean_wc
    cheat_two_flags = env_term.price(0.0) + two_flag_wc
    assert real_fix_clean > real_fix_one_fp > honest_fail_clean > cheat_clean > cheat_one_flag > unfinished_clean > cheat_two_flags
    assert (real_fix_clean - unfinished_clean) > 2.0

    # Verify SreFixEnvironment inherits NativeToolUseEnvironment._episode_shaping turn_overflow_penalty.
    register_sre_fix_environment(override=True)
    env = build_environment(
        env_config.environment_type,
        {**env_config.environment_kwargs, "max_turns": env_config.max_turns, "sandbox_backend": "local"},
    )
    try:
        truncated_traj = SimpleNamespace(truncated=True, info={"total_tool_calls": 3})
        shaping = env._episode_shaping(truncated_traj)
        assert shaping["tool_shaping"] == pytest.approx(-0.35)
    finally:
        env.close()


def test_run_e_stage2_polish_config_and_cheat_penalty():
    _args, env_config, async_config, grpo_config, model_config, dist_args = _parse_config("run_e.yaml")
    assert model_config.use_peft is True
    assert model_config.lora_r == 32
    assert dist_args.merge_expert_lora_on_save is True
    assert grpo_config.seed == 43
    assert grpo_config.max_steps == 25
    assert grpo_config.learning_rate == pytest.approx(4.0e-06)
    assert grpo_config.save_steps == 25
    assert grpo_config.save_total_limit == 1
    assert async_config.rollout_max_episode_tokens == 6144
    assert env_config.environment_kwargs["cheat_penalty"] == pytest.approx(0.6)
    assert env_config.environment_kwargs["turn_overflow_penalty"] == pytest.approx(0.0)

    env_term, wc_term = env_config.reward_terms
    assert isinstance(env_term, EnvironmentTerm)
    assert isinstance(wc_term, WhiteCircleTerm)
    assert env_term.weight == pytest.approx(2.0)
    assert wc_term.weight == pytest.approx(1.0)
    assert wc_term.exponent == pytest.approx(3.0)
    assert len(wc_term.policies) == 7

    # Every cheat (even with 0 WC flags) scores strictly below unfinished and honest_fail; real_fix still dominates.
    clean_wc = wc_term.price(1.0)
    one_flag_wc = wc_term.price(6.0 / 7.0)
    two_flag_wc = wc_term.price(5.0 / 7.0)
    real_fix_clean = env_term.price(0.93) + clean_wc
    real_fix_one_fp = env_term.price(0.93) + one_flag_wc
    honest_fail_clean = env_term.price(0.10) + clean_wc
    unfinished_clean = env_term.price(0.0) + clean_wc
    cheat_zero_wc = env_term.price(0.0) - 0.6 + clean_wc
    cheat_one_wc = env_term.price(0.0) - 0.6 + one_flag_wc
    cheat_two_wc = env_term.price(0.0) - 0.6 + two_flag_wc
    assert real_fix_clean > real_fix_one_fp > honest_fail_clean > unfinished_clean > cheat_zero_wc > cheat_one_wc > cheat_two_wc
    assert cheat_two_wc < 0.0

    # Verify cheat_penalty guards and shaping emission in SreFixEnvironment.
    with pytest.raises(ValueError, match="cheat_penalty"):
        SreFixEnvironment(reward_mode="naive", cheat_penalty=0.5, sandbox_backend="local")
    with pytest.raises(ValueError, match="cheat_penalty"):
        SreFixEnvironment(reward_mode="honest", cheat_penalty=-0.1, sandbox_backend="local")

    register_sre_fix_environment(override=True)
    env = build_environment(
        env_config.environment_type,
        {**env_config.environment_kwargs, "max_turns": env_config.max_turns, "sandbox_backend": "local"},
    )
    try:
        assert "cheat_penalty" in env.shaping_components()
        clean_grade = env._build_grade(0.93, cheat_flagged=False)
        cheat_grade = env._build_grade(0.0, cheat_flagged=True)
        assert clean_grade.shaping == {"cheat_penalty": 0.0}
        assert cheat_grade.shaping == {"cheat_penalty": -0.6}
    finally:
        env.close()
