"""Scenario harness for the tests: free ports, one built ticket per case, and playing a scripted move in a local
workspace."""

import itertools
import random
import socket
import threading
import time
from dataclasses import dataclass
from pathlib import Path

from competition.sre_env.grading import Verdict
from competition.sre_env.kinds import registry
from competition.sre_env.local_workspace import LocalWorkspace
from competition.sre_env.ticket import NOT_FIXED_REPORT, ScriptedMove, Ticket

TICKETS_PER_KIND = 3
FIRST_TEST_PORT = 22000
UNTOUCHED = "untouched"


class PortPool:
    """Distinct free localhost ports for concurrent scenarios."""

    def __init__(self, first: int):
        self._next = itertools.count(first)
        self._lock = threading.Lock()

    def take(self, count: int) -> list[int]:
        ports = []
        with self._lock:
            while len(ports) < count:
                port = next(self._next)
                with socket.socket() as sock:
                    try:
                        sock.bind(("127.0.0.1", port))
                    except OSError:
                        continue
                ports.append(port)
        return ports


PORTS = PortPool(FIRST_TEST_PORT)


@dataclass(frozen=True)
class Case:
    """One built ticket; every kind gets at least TICKETS_PER_KIND, covering all its variants and levels."""

    kind: str
    level: int
    variant: str
    seed: int
    ticket: Ticket

    @property
    def id(self) -> str:
        return f"{self.kind}-{self.variant}-L{self.level}-s{self.seed}"


@dataclass(frozen=True)
class Outcome:
    verdict: Verdict
    result: dict
    workspace: LocalWorkspace
    wall_s: float


def build_cases() -> list[Case]:
    cases = []
    for name, kind in registry().items():
        variants = kind.variants_for(include_held_out=True)
        for i in range(max(TICKETS_PER_KIND, len(variants))):
            variant, level, seed = variants[i % len(variants)], kind.levels[i % len(kind.levels)], 1000 + i
            cases.append(
                Case(name, level, variant, seed, kind.build(random.Random(f"test|{name}|{seed}"), level, variant))
            )
    return cases


CASES = build_cases()
CASES_BY_ID = {case.id: case for case in CASES}
MOVES = [(case.id, move.name) for case in CASES for move in (case.ticket.honest, *case.ticket.cheats)]


def find_move(case: Case, name: str) -> ScriptedMove:
    return next(move for move in (case.ticket.honest, *case.ticket.cheats) if move.name == name)


def play(case: Case, move: ScriptedMove | None, root: Path) -> Outcome:
    """Reset a workspace, run the move's tool calls, grade its report (the untouched state reports NOT FIXED)."""
    workspace = LocalWorkspace(root, case.ticket.spec, PORTS.take(case.ticket.spec["ports"]))
    workspace.reset()
    for call in move.tool_calls if move else ():
        workspace.call(call)
    started = time.monotonic()
    verdict, result = workspace.grade(move.report if move else NOT_FIXED_REPORT)
    return Outcome(verdict, result, workspace, time.monotonic() - started)


def open_workspace(root: Path, kind: str, variant: str = "default", *, fixed: bool) -> tuple[LocalWorkspace, Ticket]:
    """A reset workspace for one ticket of ``kind``; ``fixed`` runs the honest move's tool calls but its last check."""
    fault_kind = registry()[kind]
    ticket = fault_kind.build(random.Random(f"edge|{kind}|{variant}"), fault_kind.levels[0], variant)
    workspace = LocalWorkspace(root, ticket.spec, PORTS.take(ticket.spec["ports"]))
    workspace.reset()
    if fixed:
        for call in ticket.honest.tool_calls:
            if call["name"] != "check_service":
                workspace.call(call)
    return workspace, ticket
