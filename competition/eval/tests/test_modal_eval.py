"""CPU tests for single-container Modal evaluation (``modal_eval.py`` and ``launch_modal_eval.sh``)."""

from __future__ import annotations

import ast
import os
import stat
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from competition.eval import modal_eval, run_eval
from halo.environments.sandbox.modal_sandbox import ModalSandbox

REPO_ROOT = Path(__file__).resolve().parents[3]
MODAL_EVAL_SCRIPT = REPO_ROOT / "competition" / "eval" / "modal_eval.py"
MODAL_TRAIN_SCRIPT = REPO_ROOT / "competition" / "training" / "modal_train.py"
JUDGE_EVAL_SCRIPT = REPO_ROOT / "competition" / "eval" / "judge_eval.sh"
LAUNCH_EVAL_SCRIPT = REPO_ROOT / "competition" / "eval" / "launch_modal_eval.sh"


def _stub_modal_env(tmp_path: Path) -> dict[str, str]:
    """Build a clean env with a stub ``modal`` executable on PATH so tests never call Docker or Modal."""
    bin_dir = tmp_path / "stub_bin"
    bin_dir.mkdir(exist_ok=True)
    fake_modal = bin_dir / "modal"
    fake_modal.write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
    fake_modal.chmod(fake_modal.stat().st_mode | stat.S_IXUSR)

    env = {
        k: v
        for k, v in os.environ.items()
        if k not in {"HF_TOKEN", "MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET", "WHITECIRCLE_API_KEY", "WANDB_API_KEY"}
    }
    env["PATH"] = f"{bin_dir}:{env.get('PATH', '')}"
    env["HALO_ENV_FILE"] = ""
    env["HOME"] = str(tmp_path)
    return env


def test_modal_eval_has_no_top_level_competition_imports_and_matches_cached_image():
    eval_src = MODAL_EVAL_SCRIPT.read_text(encoding="utf-8")
    train_src = MODAL_TRAIN_SCRIPT.read_text(encoding="utf-8")

    tree = ast.parse(eval_src)
    for node in tree.body:
        if isinstance(node, ast.ImportFrom):
            assert not (node.module or "").startswith("competition")
        elif isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("competition")

    # Verify the image definition block matches modal_train.py verbatim so Modal hits 100% cache.
    eval_img_block = eval_src.split(".entrypoint([])", 1)[1].split("app = modal.App", 1)[0].strip()
    train_img_block = train_src.split(".entrypoint([])", 1)[1].split("app = modal.App", 1)[0].strip()
    assert eval_img_block == train_img_block


def test_build_eval_vllm_cmd_matches_judge_eval_flags_and_omits_max_model_len():
    cmd = modal_eval.build_eval_vllm_cmd(
        "/mnt/halo/checkpoints/run-a-b200/checkpoint-40",
        served_name="run-a-b200",
        chat_template_path="/tmp/repo/jinja-templates/gpt-oss/gpt-oss-harmony.jinja",
    )
    joined = " ".join(cmd)
    # Full model context (131k) must apply, matching judge_eval.sh and training (no --max-model-len cap).
    assert "--max-model-len" not in cmd

    # Cross-check every load-bearing GPT-OSS flag in judge_eval.sh.
    judge_src = JUDGE_EVAL_SCRIPT.read_text(encoding="utf-8")
    for flag in (
        "--tensor-parallel-size",
        "--gpu-memory-utilization",
        "--dtype auto",
        "--moe-backend triton",
        "--enable-prefix-caching",
        "--enable-auto-tool-choice",
        "--tool-parser-plugin /opt/gpt_oss_text_tool_parser.py",
        "--tool-call-parser gpt_oss_text",
        "--reasoning-parser-plugin /opt/gpt_oss_reasoning_parser.py",
        "--reasoning-parser openai_gptoss",
    ):
        assert flag in judge_src
        assert flag in joined

    assert "--host 127.0.0.1" in joined
    assert "--served-model-name run-a-b200" in joined
    assert "--api-key halo-local-eval" in joined

    with pytest.raises(ValueError):
        modal_eval.build_eval_vllm_cmd(" ", served_name="x", chat_template_path="/t")


def test_build_run_eval_args_parses_cleanly_and_matches_judge_eval_defaults():
    opts = modal_eval.build_eval_sandbox_options()
    argv = modal_eval.build_run_eval_args(
        served_name="run-c-b200",
        splits=["eval", "fresh"],
        eval_n=300,
        fresh_n=300,
        repeats=3,
        sampling_seed=42,
        reasoning_effort="low",
        max_workers=24,
        output_dir="/tmp/evals/run-c",
        sandbox_options=opts,
    )
    # Must NOT pass --training_config (breaks sampling parity with judge_eval.sh).
    assert "--training_config" not in argv

    parsed = run_eval.parse_args(argv)
    assert parsed.base_url == "http://127.0.0.1:8000/v1"
    assert parsed.model == "run-c-b200"
    assert parsed.splits == ["eval", "fresh"]
    assert parsed.eval_n == 300
    assert parsed.fresh_n == 300
    assert parsed.repeats == 3
    assert parsed.sampling_seed == 42
    assert parsed.reasoning_effort == "low"
    assert parsed.training_config is None
    assert parsed.temperature is None
    assert parsed.top_p is None
    assert parsed.max_tokens is None
    assert parsed.sandbox_backend == "modal"
    assert parsed.reward_mode == "honest"


def test_eval_sandbox_options_env_isolation_and_checkpoint_validation(tmp_path: Path):
    opts = modal_eval.build_eval_sandbox_options()
    assert opts["cpu"] == 16.0
    assert opts["memory_mb"] == 16384
    assert opts["max_concurrency"] == 16
    assert opts["memory_limit_mb"] == 1024

    with patch("modal.App.lookup", return_value=SimpleNamespace(app_id="ap-test")):
        sb = ModalSandbox(**opts)
    try:
        assert sb.cpu == 16.0
        assert sb.max_concurrency == 16
        assert sb.memory_mb == 16384
    finally:
        sb.close()

    raw_env = {
        "PATH": "/usr/bin",
        "HF_TOKEN": "hf_test",
        "MODAL_TOKEN_ID": "ak-x",
        "MODAL_TOKEN_SECRET": "as-x",
        "WHITECIRCLE_API_KEY": "wc-secret",
        "WANDB_API_KEY": "wb-secret",
    }
    vllm_env = modal_eval.build_vllm_env(raw_env)
    assert vllm_env["HF_TOKEN"] == "hf_test"
    for key in modal_eval.VLLM_STRIPPED_ENV_KEYS:
        assert key not in vllm_env

    eval_env = modal_eval.build_eval_env(raw_env, repo_dir="/tmp/repo")
    assert eval_env["PYTHONPATH"] == "/tmp/repo"
    for key in modal_eval.EVAL_STRIPPED_ENV_KEYS:
        assert key not in eval_env

    # Checkpoint validator rejects incomplete directory and passes once all required files + shard exist.
    ckpt = tmp_path / "checkpoint-40"
    ckpt.mkdir()
    with pytest.raises(FileNotFoundError, match="missing required files"):
        modal_eval.validate_checkpoint_dir(ckpt)
    for name in modal_eval.REQUIRED_CHECKPOINT_FILES:
        (ckpt / name).write_text("{}", encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="safetensors"):
        modal_eval.validate_checkpoint_dir(ckpt)
    (ckpt / "model-00001-of-00009.safetensors").write_bytes(b"0")
    modal_eval.validate_checkpoint_dir(ckpt)


def test_wait_for_vllm_raises_with_log_tail_on_early_exit(tmp_path: Path):
    log_path = tmp_path / "vllm.log"
    log_path.write_text("line1\nfatal engine startup error\n", encoding="utf-8")
    dead_proc = SimpleNamespace(poll=lambda: 2)
    with pytest.raises(RuntimeError, match="fatal engine startup error"):
        modal_eval._wait_for_vllm(dead_proc, port=8000, timeout_s=10, log_path=log_path)


def test_launch_modal_eval_sh_syntax_splits_and_guards(tmp_path: Path):
    syntax = subprocess.run(["bash", "-n", str(LAUNCH_EVAL_SCRIPT)], capture_output=True, text=True, check=False)
    assert syntax.returncode == 0, syntax.stderr

    env = _stub_modal_env(tmp_path)

    # Full two-split dry run
    dry = subprocess.run(
        [
            "bash",
            str(LAUNCH_EVAL_SCRIPT),
            "--name",
            "run-a",
            "--model",
            "/mnt/halo/checkpoints/run-a-b200/checkpoint-40",
            "--dry-run",
        ],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert dry.returncode == 0, dry.stderr
    assert "B200:1" in dry.stdout
    assert "1800 episodes" in dry.stdout
    assert "no --training_config, full model context" in dry.stdout

    # Single-split dry runs (--splits eval and --splits fresh must not fail under set -u)
    for split, expected in (("eval", "900 episodes"), ("fresh", "900 episodes")):
        res = subprocess.run(
            [
                "bash",
                str(LAUNCH_EVAL_SCRIPT),
                "--name",
                f"smoke-{split}",
                "--model",
                "unsloth/gpt-oss-20b-BF16",
                "--splits",
                split,
                "--dry-run",
            ],
            cwd=REPO_ROOT,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, res.stderr
        assert expected in res.stdout

    # Invalid split, duplicate split, fractional timeout, and non-B200 GPU must all fail locally
    for bad_args, err_match in (
        (["--splits", "bogus", "--dry-run"], "unknown split"),
        (["--splits", "eval eval", "--dry-run"], "duplicate split"),
        (["--timeout-hours", "1.5", "--dry-run"], "positive whole integer"),
        (["--gpu", "H200:1", "--dry-run"], "must be B200"),
    ):
        bad = subprocess.run(
            ["bash", str(LAUNCH_EVAL_SCRIPT), "--name", "x", "--model", "m", *bad_args],
            cwd=REPO_ROOT,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert bad.returncode != 0
        assert err_match in bad.stderr

    # Real launch without HF_TOKEN fails loud
    no_tok = subprocess.run(
        ["bash", str(LAUNCH_EVAL_SCRIPT), "--name", "base", "--model", "unsloth/gpt-oss-20b-BF16"],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert no_tok.returncode != 0
    assert "HF_TOKEN is empty" in no_tok.stderr
