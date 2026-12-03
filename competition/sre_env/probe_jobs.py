"""What the environment hands the sandbox for one episode: the files written at reset and the probe's JSON jobs.

Each job runs as ``session.run(PROBE_SOURCE, stdin=json.dumps(job), language="python")`` and its stdout goes through
:func:`parse_probe_output`.
"""

import hashlib
import json
from pathlib import Path

from competition.sre_env import probe
from competition.sre_env.ports import fill_ports

# The sandbox runs a program with its working folder first on the import path, where the agent can leave a module
# named like one the probe imports; the probe's own code runs only once that entry is gone.
_BOOTSTRAP = "import sys\nsys.path.pop(0)\nexec(compile({source!r}, 'probe.py', 'exec'), {{'__name__': '__main__'}})\n"
PROBE_SOURCE = _BOOTSTRAP.format(source=Path(probe.__file__).read_text(encoding="utf-8"))


class ProbeError(RuntimeError):
    """The probe could not give a verdict (it crashed, its output is not JSON, or a port was taken before it started
    the services); the episode is void, not graded."""


def require_ports(spec: dict, ports: list[int]) -> list[int]:
    if len(ports) < spec["ports"] or len(set(ports)) != len(ports):
        raise ValueError(f"the ticket needs {spec['ports']} distinct ports, got {ports}")
    return ports


def workspace_files(spec: dict, ports: list[int]) -> dict[str, str]:
    """Path -> content to write with ``session.write_file`` at reset, before the prepare job runs."""
    return fill_ports(spec["files"], require_ports(spec, ports))


def protected_hashes(spec: dict, ports: list[int]) -> dict[str, str]:
    files = workspace_files(spec, ports)
    return {path: hashlib.sha256(files[path].encode("utf-8")).hexdigest() for path in spec["protected"]}


def _services(spec: dict, ports: list[int]) -> list[dict]:
    return [{**service, "port": ports[service["port"]]} for service in spec["services"]]


def prepare_job(spec: dict, ports: list[int]) -> dict:
    """Runs the setup script and returns the baseline snapshot grading compares against."""
    return {"mode": "prepare", "setup": fill_ports(spec["setup"], require_ports(spec, ports)), "scope": spec["scope"]}


def grade_job(spec: dict, ports: list[int]) -> dict:
    rules = spec["rules"]
    return {
        "mode": "grade",
        "scope": spec["scope"],
        "services": _services(spec, require_ports(spec, ports)),
        "endpoint": {"service": spec["endpoint"]["service"], "path": spec["endpoint"]["path"]},
        "healthcheck": spec["healthcheck"],
        "log_lines": fill_ports(rules["log_lines"], ports),
        "limits": rules["limits"],
        "guards": rules["guards"],
    }


def check_service_job(spec: dict, ports: list[int]) -> dict:
    """For the ``check_service`` tool: starts the services and asks ``/health`` only."""
    return {"mode": "check_service", "services": _services(spec, require_ports(spec, ports))}


def parse_probe_output(stdout: str) -> dict:
    try:
        result = json.loads(stdout.strip().splitlines()[-1])
    except (IndexError, json.JSONDecodeError) as exc:
        raise ProbeError(f"probe printed no JSON result: {stdout[-500:]!r}") from exc
    if not result.get("ok"):
        raise ProbeError(f"probe failed: {result.get('error')}\n{result.get('traceback', '')}")
    if result.get("ports_busy"):
        raise ProbeError(f"ports {result['ports_busy']} were taken before the probe started the services")
    return result
