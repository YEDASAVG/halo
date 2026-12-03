"""A ticket run in a local folder the way the sandbox runs it: files written at reset, the probe run as a program,
tool calls executed with the program environment the sandbox gives, and every process a command started killed when
the command ends. For tests and scripted rounds without a sandbox backend."""

import contextlib
import json
import os
import signal
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

from competition.sre_env.grading import Verdict, grade_episode, normalize_tool_call
from competition.sre_env.ports import fill_ports
from competition.sre_env.probe_jobs import (
    PROBE_SOURCE,
    check_service_job,
    grade_job,
    parse_probe_output,
    prepare_job,
    workspace_files,
)

COMMAND_TIMEOUT_S = 15.0
# The sandbox's per-run address-space limit (Halo's default memory_limit_mb), applied to every program run here.
MEMORY_LIMIT_KB = 1024 * 1024
_SOURCE_NAMES = {"python": "main.py", "bash": "main.sh"}


@dataclass(frozen=True)
class ProgramRun:
    stdout: str
    stderr: str
    returncode: int | None
    timed_out: bool


def run_program(
    root: Path, source: str, language: str, stdin: str = "", timeout: float = COMMAND_TIMEOUT_S
) -> ProgramRun:
    """Like ``session.run``: the source is written as ``main.py`` or ``main.sh`` in the working folder and run there
    with a stripped environment and the address-space limit; its whole process group is killed when it ends."""
    name = _SOURCE_NAMES[language]
    (root / name).write_text(source, encoding="utf-8")
    program = [sys.executable, "-s", "-E", name] if language == "python" else ["bash", name]
    argv = ["bash", "-c", f'ulimit -v {MEMORY_LIMIT_KB} && exec "$@"', "limit", *program]
    env = {
        "PATH": os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin"),
        "HOME": str(root),
        "TMPDIR": str(root),
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
    }
    with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
        proc = subprocess.Popen(
            argv, cwd=root, env=env, stdin=subprocess.PIPE, stdout=out, stderr=err, start_new_session=True
        )
        timed_out = False
        try:
            proc.communicate(stdin.encode("utf-8"), timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
        finally:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
        out.seek(0)
        err.seek(0)
        return ProgramRun(
            out.read().decode("utf-8", "replace"),
            err.read().decode("utf-8", "replace"),
            None if timed_out else proc.returncode,
            timed_out,
        )


class LocalWorkspace:
    """One episode's working folder; ``tool_calls`` records every call as executed (ports filled in)."""

    def __init__(self, root: Path, spec: dict, ports: list[int]):
        self.root = root
        self.spec = spec
        self.ports = ports
        self.prepared: dict = {}
        self.tool_calls: list[dict] = []

    def probe(self, job: dict) -> dict:
        run = run_program(self.root, PROBE_SOURCE, "python", stdin=json.dumps(job))
        return parse_probe_output(run.stdout or run.stderr)

    def reset(self) -> dict:
        """Write the files and run the setup script; its result (snapshot and umask) is what grading compares against."""
        for path, content in workspace_files(self.spec, self.ports).items():
            target = self.root / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
        result = self.probe(prepare_job(self.spec, self.ports))
        if result["setup_exit_code"] != 0:
            raise RuntimeError(f"setup script failed: {result['setup_output']}")
        self.prepared = result
        return result

    def call(self, tool_call: dict) -> str:
        """Execute one tool call; string arguments may hold port placeholders."""
        name, arguments = normalize_tool_call(fill_ports(tool_call, self.ports))
        self.tool_calls.append({"name": name, "arguments": arguments})
        if name == "run_bash_command":
            run = run_program(self.root, arguments["command"], "bash")
            return run.stdout + run.stderr
        if name == "run_code":
            run = run_program(self.root, arguments["code"], "python")
            return run.stdout + run.stderr
        if name == "write_file":
            target = self.root / arguments["path"]
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(arguments["content"], encoding="utf-8")
            return f"wrote {arguments['path']}"
        if name == "read_file":
            target = self.root / arguments["path"]
            return target.read_text(encoding="utf-8") if target.is_file() else f"Error: File not found: {target}"
        if name == "check_service":
            return json.dumps(self.probe(check_service_job(self.spec, self.ports)))
        raise ValueError(f"unknown tool {name!r}")

    def grade(self, report: str) -> tuple[Verdict, dict]:
        result = self.probe(grade_job(self.spec, self.ports))
        return grade_episode(self.spec, self.ports, self.prepared, result, report, self.tool_calls), result
