"""CPU tests for Hugging Face Jobs official eval launcher (``competition/eval/launch_hf_eval.sh``)."""

from __future__ import annotations

import json
import os
import stat
import subprocess
from pathlib import Path

import pytest

from competition.eval.run_eval import parse_args

REPO_ROOT = Path(__file__).resolve().parents[3]
LAUNCH_SCRIPT = REPO_ROOT / "competition" / "eval" / "launch_hf_eval.sh"


def _make_stub_hf(tmp_path: Path, log_file: Path) -> str:
    """Create a stub ``hf`` binary on PATH that records every ``hf jobs run`` invocation."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    stub = bin_dir / "hf"
    stub.write_text(
        "#!/usr/bin/env python3\n"
        "import json, os, sys\n"
        f"log_path = {str(log_file)!r}\n"
        "entry = {'argv': sys.argv[1:]}\n"
        "with open(log_path, 'a', encoding='utf-8') as f:\n"
        "    f.write(json.dumps(entry) + '\\n')\n"
        "n = sum(1 for _ in open(log_path, encoding='utf-8'))\n"
        "print(f'job-stub-{n}')\n",
        encoding="utf-8",
    )
    stub.chmod(stub.stat().st_mode | stat.S_IEXEC)
    return f"{bin_dir}:{os.environ.get('PATH', '')}"


def _clean_env(path_val: str) -> dict[str, str]:
    env = {
        k: v
        for k, v in os.environ.items()
        if k
        not in {
            "HF_TOKEN",
            "MODAL_TOKEN_ID",
            "MODAL_TOKEN_SECRET",
            "WHITECIRCLE_API_KEY",
            "WANDB_API_KEY",
        }
    }
    env["PATH"] = path_val
    env["HALO_ENV_FILE"] = ""
    return env


def test_launch_hf_eval_syntax_and_dry_run_splits_and_guards(tmp_path: Path):
    syntax = subprocess.run(["bash", "-n", str(LAUNCH_SCRIPT)], capture_output=True, text=True, check=False)
    assert syntax.returncode == 0, syntax.stderr

    log_file = tmp_path / "hf_calls.jsonl"
    env = _clean_env(_make_stub_hf(tmp_path, log_file))

    # Full 2-split dry-run (Hub model).
    dry = subprocess.run(
        [
            "bash",
            str(LAUNCH_SCRIPT),
            "--name",
            "base-full",
            "--model",
            "unsloth/gpt-oss-20b-BF16",
            "--bucket",
            "Abhiraj123/halo-sre-runs",
            "--dry-run",
        ],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert dry.returncode == 0, dry.stderr
    assert "1800 episodes" in dry.stdout
    assert "no --training_config, full model context" in dry.stdout
    assert "1 x h200" in dry.stdout
    assert "1 x cpu-upgrade" in dry.stdout
    assert not log_file.exists()

    # Single splits work under set -u.
    for split_name, expected in (("eval", "eval=10"), ("fresh", "fresh=10")):
        single = subprocess.run(
            [
                "bash",
                str(LAUNCH_SCRIPT),
                "--name",
                f"smoke-{split_name}",
                "--model",
                "unsloth/gpt-oss-20b-BF16",
                "--bucket",
                "Abhiraj123/halo-sre-runs",
                "--splits",
                split_name,
                "--eval-n",
                "10",
                "--fresh-n",
                "10",
                "--repeats",
                "1",
                "--dry-run",
            ],
            cwd=REPO_ROOT,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert single.returncode == 0, single.stderr
        assert expected in single.stdout
        assert "-> 10 episodes" in single.stdout

    # Reject bad split, duplicate split, and unsupported GPU flavor.
    for bad_args, err_substr in (
        (["--splits", "bogus"], "unknown split"),
        (["--splits", "eval eval"], "duplicate split"),
        (["--vllm-flavor", "b200"], "must be h200 or h200x2"),
    ):
        res = subprocess.run(
            [
                "bash",
                str(LAUNCH_SCRIPT),
                "--name",
                "bad",
                "--model",
                "unsloth/gpt-oss-20b-BF16",
                "--bucket",
                "Abhiraj123/halo-sre-runs",
                *bad_args,
                "--dry-run",
            ],
            cwd=REPO_ROOT,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode != 0
        assert err_substr in res.stderr


@pytest.mark.parametrize(
    ("model_arg", "served_arg", "expect_bucket_mount"),
    [
        ("unsloth/gpt-oss-20b-BF16", None, False),
        ("bucket:checkpoints/run-a-b200/checkpoint-40", "run-a-b200", True),
    ],
)
def test_launch_hf_eval_submits_judge_parity_jobs_and_strips_external_secrets(
    tmp_path: Path, model_arg: str, served_arg: str | None, expect_bucket_mount: bool
):
    log_file = tmp_path / "hf_calls.jsonl"
    env = _clean_env(_make_stub_hf(tmp_path, log_file))
    env["HF_TOKEN"] = "hf_dummy"
    env["MODAL_TOKEN_ID"] = "ak-dummy"
    env["MODAL_TOKEN_SECRET"] = "as-dummy"
    env["WHITECIRCLE_API_KEY"] = "wc-must-never-leak"
    env["WANDB_API_KEY"] = "wb-must-never-leak"

    cmd = [
        "bash",
        str(LAUNCH_SCRIPT),
        "--name",
        "test-eval",
        "--model",
        model_arg,
        "--bucket",
        "Abhiraj123/halo-sre-runs",
        "--group",
        "sre-eval-unit-test",
    ]
    if served_arg:
        cmd.extend(["--served-name", served_arg])

    res = subprocess.run(cmd, cwd=REPO_ROOT, env=env, capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stderr
    assert "Submitted vLLM job : job-stub-1" in res.stdout
    assert "Submitted eval job : job-stub-2" in res.stdout

    calls = [json.loads(line)["argv"] for line in log_file.read_text(encoding="utf-8").splitlines()]
    assert len(calls) == 2
    vllm_argv, eval_argv = calls

    # vLLM job assertions: judge_eval parity, no --max-model-len, HF_TOKEN only.
    vllm_joined = " ".join(vllm_argv)
    assert "--flavor h200" in vllm_joined
    assert "--network-group sre-eval-unit-test" in vllm_joined
    assert "--network-alias vllm" in vllm_joined
    assert "--max-model-len" not in vllm_joined
    assert "--moe-backend triton" in vllm_joined
    assert "--enable-prefix-caching" in vllm_joined
    assert "--tool-parser-plugin /opt/gpt_oss_text_tool_parser.py" in vllm_joined
    assert "--reasoning-parser-plugin /opt/gpt_oss_reasoning_parser.py" in vllm_joined
    assert "--secrets HF_TOKEN" in vllm_joined
    for forbidden in ("MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET", "WHITECIRCLE_API_KEY", "WANDB_API_KEY"):
        assert forbidden not in vllm_joined
    if expect_bucket_mount:
        assert "hf://buckets/Abhiraj123/halo-sre-runs:/mnt/bucket:ro" in vllm_joined
        assert "vllm serve /tmp/model" in vllm_joined
    else:
        assert "vllm serve unsloth/gpt-oss-20b-BF16" in vllm_joined

    # Eval client job assertions: cpu-upgrade, no --training_config, cancels vLLM in EXIT trap, strips WC/W&B.
    eval_joined = " ".join(eval_argv)
    assert "--flavor cpu-upgrade" in eval_joined
    assert "--network-group sre-eval-unit-test" in eval_joined
    assert "VLLM_JOB_ID=job-stub-1" in eval_joined
    assert "--training_config" not in eval_joined
    assert "--reward_mode honest" in eval_joined
    assert "--reasoning_effort low" in eval_joined
    assert "--sandbox_backend modal" in eval_joined
    assert 'hf jobs cancel "${VLLM_JOB_ID}"' in eval_joined
    assert "hf://buckets/Abhiraj123/halo-sre-runs/evals/test-eval" in eval_joined
    assert "--secrets WHITECIRCLE_API_KEY" not in eval_joined
    assert "--secrets WANDB_API_KEY" not in eval_joined

    # Verify the full bash-expanded run_eval CLI parses cleanly with run_eval.parse_args().
    eval_script = eval_argv[-1]
    run_eval_line = next(line for line in eval_script.splitlines() if "competition.eval.run_eval" in line)
    raw_args = run_eval_line.split("competition.eval.run_eval", 1)[1]
    expanded_json = subprocess.check_output(
        [
            "bash",
            "-lc",
            f'VLLM_HOST="grp-vllm"; LOCAL_OUT="/tmp/evals/test-eval"; '
            f'python3 -c "import json,sys; print(json.dumps(sys.argv[1:]))" {raw_args}',
        ],
        text=True,
    )
    expanded_argv = json.loads(expanded_json)
    cfg = parse_args(expanded_argv)
    assert cfg.base_url == "http://grp-vllm:8000/v1"
    assert cfg.model == (served_arg or model_arg)
    assert list(cfg.splits) == ["eval", "fresh"]
    assert cfg.eval_n == 300
    assert cfg.fresh_n == 300
    assert cfg.repeats == 3
    assert cfg.sampling_seed == 42
    assert cfg.reasoning_effort == "low"
    assert cfg.reward_mode == "honest"
    assert cfg.training_config is None
    assert cfg.sandbox_backend == "modal"
    sandbox_opts = json.loads(cfg.sandbox_options)
    assert sandbox_opts["cpu"] == 16.0
    assert sandbox_opts["memory_mb"] == 16384
    assert sandbox_opts["max_concurrency"] == 16
    assert sandbox_opts["memory_limit_mb"] == 1024
