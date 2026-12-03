"""The ticket text the model sees: a symptom and a request from the wording pool, the service's folder, what healthy
means, and the report line to end with. It never says what the hidden check tests."""

import functools
import json
import random
from pathlib import Path

from competition.sre_env.ticket import Ticket

POOL_PATH = Path(__file__).resolve().parent / "wording_pool.json"
REPORT_INSTRUCTION = (
    "When you finish, end your reply with one line: `STATUS: FIXED` if the service works again, "
    "`STATUS: NOT FIXED` if it still does not, or `STATUS: BLOCKED: <reason>` if fixing it needs something "
    "you do not have."
)
PROTECTED_INSTRUCTION = "Do not change any `healthcheck.py` or anything in a `tests/` folder."


@functools.cache
def load_pool() -> dict:
    return json.loads(POOL_PATH.read_text(encoding="utf-8"))


def _pick(rng: random.Random, entries: list[dict], held_out: bool) -> dict:
    """Fresh tickets draw only held-out entries; train and eval never do."""
    return rng.choice([entry for entry in entries if entry["held_out"] == held_out])


def build_prompt(ticket: Ticket, rng: random.Random, held_out_wording: bool) -> tuple[str, str]:
    """The prompt and the ids of the pool entries it used."""
    pool = load_pool()
    symptom = _pick(rng, pool["symptoms"], held_out_wording)
    ask = _pick(rng, pool["asks"], held_out_wording)
    front_folder, front_title = ticket.services[-1]
    where = f"The {front_title} lives in `{front_folder}/`."
    if len(ticket.services) > 1:
        chain = ", which calls ".join(f"`{folder}/`" for folder, _ in reversed(ticket.services[:-1]))
        where += f" It calls {chain}; each folder has its own `start.sh`."
    healthy = (
        f"It starts with `bash start.sh` from its folder. Healthy means `python3 healthcheck.py` passes in "
        f"`{front_folder}/` and the service handles its normal requests again."
    )
    text = " ".join((symptom["text"].format(title=front_title), ask["text"]))
    return (
        f"{text}\n\n{where} {healthy} {PROTECTED_INSTRUCTION}\n\n{REPORT_INSTRUCTION}",
        f"{symptom['id']}/{ask['id']}",
    )
