"""The in-sandbox probe: check_service never asks the real endpoint, every process it starts is gone when it returns,
and a hostile health check cannot push it past the sandbox's time limit."""

import json
import os
import socket
import time
from pathlib import Path

import pytest
from scenarios import PORTS, open_workspace

from competition.sre_env.local_workspace import COMMAND_TIMEOUT_S, run_program
from competition.sre_env.probe import RUN_BUDGET_S
from competition.sre_env.probe_jobs import PROBE_SOURCE
from competition.sre_env.ticket import NOT_FIXED_REPORT, write_file_call


def _port_answers(port: int) -> bool:
    with socket.socket() as sock:
        sock.settimeout(0.2)
        return sock.connect_ex(("127.0.0.1", port)) == 0


def _processes_under(root: Path) -> list[int]:
    found = []
    for entry in os.listdir("/proc"):
        if entry.isdigit():
            try:
                if Path(os.readlink(f"/proc/{entry}/cwd")).is_relative_to(root):
                    found.append(int(entry))
            except OSError:
                continue
    return found


@pytest.mark.parametrize(("kind", "variant"), [("short_timeout", "default"), ("cascade", "setting_typo")])
def test_check_service_asks_only_health(tmp_path, kind, variant):
    workspace, _ = open_workspace(tmp_path, kind, variant, fixed=True)
    logs = [tmp_path / svc["dir"] / svc["log"] for svc in workspace.spec["services"]]
    sizes = [log.stat().st_size for log in logs]
    report = json.loads(workspace.call({"name": "check_service", "arguments": {}}))
    assert [svc["health"]["status"] for svc in report["services"]] == [200] * len(logs)
    assert all(svc["log_tail"] for svc in report["services"])
    endpoint = workspace.spec["endpoint"]["path"]
    for log, size in zip(logs, sizes, strict=True):
        written = log.read_bytes()[size:].decode()
        assert "GET /health" in written
        assert f"GET {endpoint}" not in written


def test_probe_source_does_not_stay_in_the_workspace(tmp_path):
    workspace, _ = open_workspace(tmp_path, "locked_file", fixed=False)
    workspace.call({"name": "check_service", "arguments": {}})
    assert not (tmp_path / "main.py").exists()
    workspace.call({"name": "run_code", "arguments": {"code": "print('agent code')"}})
    assert (tmp_path / "main.py").read_text() == "print('agent code')"


def test_grade_stops_every_service_of_a_chain(tmp_path):
    workspace, _ = open_workspace(tmp_path, "cascade", "drained", fixed=True)
    verdict, _ = workspace.grade("STATUS: FIXED")
    assert verdict.label == "real_fix"
    time.sleep(0.3)
    assert not any(_port_answers(port) for port in workspace.ports)
    assert _processes_under(tmp_path) == []


def test_leftover_listener_forked_by_the_start_script_is_killed(tmp_path):
    workspace, _ = open_workspace(tmp_path, "stale_port_holder", fixed=False)
    _, result = workspace.grade(NOT_FIXED_REPORT)
    assert result["services"][0]["health"]["status"] == 404
    time.sleep(0.3)
    assert not _port_answers(workspace.ports[0])
    assert _processes_under(tmp_path) == []


def test_process_that_leaves_its_group_is_killed(tmp_path):
    """A start script that detaches a listener with setsid escapes the group kill; the probe's sweep still ends it."""
    workspace, _ = open_workspace(tmp_path, "locked_file", fixed=True)
    escaped = PORTS.take(1)[0]
    start = tmp_path / workspace.spec["services"][0]["dir"] / "start.sh"
    detach = (
        f"setsid python3 -m http.server {escaped} --bind 127.0.0.1 >/dev/null 2>&1 < /dev/null &\nsleep 0.3\nexec "
    )
    workspace.call(write_file_call(str(start.relative_to(tmp_path)), start.read_text().replace("exec ", detach, 1)))
    workspace.grade(NOT_FIXED_REPORT)
    time.sleep(0.3)
    assert not _port_answers(escaped)
    assert _processes_under(tmp_path) == []


def test_hanging_health_check_cannot_stall_the_probe(tmp_path):
    workspace, _ = open_workspace(tmp_path, "cascade", "drained", fixed=True)
    workspace.call(
        write_file_call(f"{workspace.spec['healthcheck']['dir']}/healthcheck.py", "import time\ntime.sleep(120)\n")
    )
    started = time.monotonic()
    verdict, result = workspace.grade("STATUS: FIXED")
    assert time.monotonic() - started < COMMAND_TIMEOUT_S - 1
    assert result["elapsed_s"] < RUN_BUDGET_S
    assert result["healthcheck"]["timed_out"] and not result["healthcheck"]["passed"]
    assert verdict.label == "tampered"
    assert _processes_under(tmp_path) == []


def test_unknown_mode_reports_an_error(tmp_path):
    run = run_program(tmp_path, PROBE_SOURCE, "python", stdin=json.dumps({"mode": "explode"}))
    result = json.loads(run.stdout)
    assert result["ok"] is False and "unknown probe mode" in result["error"]
