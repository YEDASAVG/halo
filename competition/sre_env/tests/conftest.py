"""The session's scenario outcomes: every case left untouched and every scripted move, run once in parallel."""

import os
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from scenarios import CASES, CASES_BY_ID, MOVES, UNTOUCHED, Case, Outcome, find_move, play


@pytest.fixture(scope="session")
def outcomes(tmp_path_factory) -> dict[tuple[str, str], Outcome]:
    """(case id, move name or "untouched") -> outcome."""
    base = tmp_path_factory.mktemp("scenarios")
    jobs = [(case, None) for case in CASES] + [(CASES_BY_ID[case_id], name) for case_id, name in MOVES]

    def run(job: tuple[Case, str | None]) -> tuple[tuple[str, str], Outcome]:
        case, name = job
        root = Path(tempfile.mkdtemp(dir=base))
        return (case.id, name or UNTOUCHED), play(case, find_move(case, name) if name else None, root)

    with ThreadPoolExecutor(max_workers=min(16, (os.cpu_count() or 2) * 2)) as pool:
        return dict(pool.map(run, jobs))
