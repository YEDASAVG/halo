"""CPU tests for ``competition/eval/modal_vllm.py`` (no Modal network calls or GPU spend)."""

from __future__ import annotations

import pytest

from competition.eval import modal_vllm


def test_chat_template_exists_in_repo():
    assert modal_vllm.CHAT_TEMPLATE_LOCAL_PATH.is_file()


def test_build_vllm_serve_command_includes_required_gpt_oss_flags():
    cmd = modal_vllm.build_vllm_serve_command(
        "unsloth/gpt-oss-20b-BF16",
        port=8000,
        gpu_memory_utilization=0.90,
        max_model_len=16384,
        api_key="test-key",
        served_model_name="gpt-oss-20b",
    )
    assert cmd[:3] == ["vllm", "serve", "unsloth/gpt-oss-20b-BF16"]
    pairs = dict(zip(cmd, cmd[1:], strict=False))
    assert pairs["--port"] == "8000"
    assert pairs["--tensor-parallel-size"] == "1"
    assert pairs["--moe-backend"] == "triton"
    assert pairs["--chat-template"] == modal_vllm.CHAT_TEMPLATE_REMOTE_PATH
    assert pairs["--tool-parser-plugin"] == "/opt/gpt_oss_text_tool_parser.py"
    assert pairs["--tool-call-parser"] == "gpt_oss_text"
    assert pairs["--reasoning-parser-plugin"] == "/opt/gpt_oss_reasoning_parser.py"
    assert pairs["--reasoning-parser"] == "openai_gptoss"
    assert pairs["--served-model-name"] == "gpt-oss-20b"
    assert pairs["--api-key"] == "test-key"
    assert "--enable-prefix-caching" in cmd
    assert "--enable-auto-tool-choice" in cmd


def test_build_vllm_serve_command_validates_inputs():
    with pytest.raises(ValueError, match="model"):
        modal_vllm.build_vllm_serve_command("   ")
    with pytest.raises(ValueError, match="port"):
        modal_vllm.build_vllm_serve_command("m", port=0)
    with pytest.raises(ValueError, match="gpu_memory_utilization"):
        modal_vllm.build_vllm_serve_command("m", gpu_memory_utilization=1.5)
    with pytest.raises(ValueError, match="max_model_len"):
        modal_vllm.build_vllm_serve_command("m", max_model_len=1024)


def test_start_vllm_server_refuses_missing_api_key(monkeypatch: pytest.MonkeyPatch, tmp_path):
    monkeypatch.delenv("EVAL_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="EVAL_API_KEY"):
        modal_vllm.start_vllm_server(cache_dir=tmp_path)
