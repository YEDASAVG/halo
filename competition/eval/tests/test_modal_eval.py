"""CPU tests for single-container Modal evaluation (``modal_eval.py`` and ``launch_modal_eval.sh``)."""

from __future__ import annotations

import ast
import os
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from competition.eval import modal_eval
from halo.environments.sandbox.modal_sandbox import ModalSandbox

REPO_ROOT = Path(__file__).resolve().parents[3]
MODAL_EVAL_SCRIPT = REPO_ROOT / "competition" / "eval" / "modal_eval.py"
MODAL_TRAIN_SCRIPT = REPO_ROOT / "competition" / "training" / "modal_train.py"
LAUNCH_EVAL_SCRIPT = REPO_ROOT / "competition" / "eval" / "launch_modal_eval.sh"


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


def test_build_eval_vllm_cmd_binds_localhost_and_includes_gpt_oss_flags():
    cmd = modal_eval.build_eval_vllm_cmd(
        "/mnt/halo/checkpoints/run-a-b200/checkpoint-40",
        served_name="run-a-b200",
        chat_template_path="/tmp/repo/jinja-templates/gpt-oss/gpt-oss-harmony.jinja",
    )
    joined = " ".join(cmd)
    for required in (
        "vllm-serve /mnt/halo/checkpoints/run-a-b200/checkpoint-40",
        "--host 127.0.0.1",
        "--port 8000",
        "--moe-backend triton",
        "--enable-prefix-caching",
        "--enable-auto-tool-choice",
        "--tool-parser-plugin /opt/gpt_oss_text_tool_parser.py",
        "--tool-call-parser gpt_oss_text",
        "--reasoning-parser-plugin /opt/gpt_oss_reasoning_parser.py",
        "--reasoning-parser openai_gptoss",
        "--served-model-name run-a-b200",
        "--api-key halo-local-eval",
    ):
        assert required in joined

    with pytest.raises(ValueError):
        modal_eval.build_eval_vllm_cmd(" ", served_name="x", chat_template_path="/t")


def test_eval_sandbox_options_construct_valid_modal_sandbox():
    opts = modal_eval.build_eval_sandbox_options()
    assert opts["cpu"] == 8.0
    assert opts["memory_mb"] == 16384
    assert opts["max_concurrency"] == 16
    assert opts["memory_limit_mb"] == 1024

    with patch("modal.App.lookup", return_value=SimpleNamespace(app_id="ap-test")):
        sb = ModalSandbox(**opts)
    try:
        assert sb.max_concurrency == 16
        assert sb.memory_mb == 16384
    finally:
        sb.close()


def test_launch_modal_eval_sh_syntax_dry_run_and_guards():
    syntax = subprocess.run(["bash", "-n", str(LAUNCH_EVAL_SCRIPT)], capture_output=True, text=True, check=False)
    assert syntax.returncode == 0, syntax.stderr

    env = {
        k: v
        for k, v in os.environ.items()
        if k not in {"HF_TOKEN", "MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET", "WHITECIRCLE_API_KEY", "WANDB_API_KEY"}
    }
    env["HALO_ENV_FILE"] = ""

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
    assert "No job submitted and $0 spent." in dry.stdout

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
