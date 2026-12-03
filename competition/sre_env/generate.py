"""Generate SRE tickets as JSONL, deterministic from each ticket's seed.

    python -m competition.sre_env.generate --split train --n 3000 --seed 0 --out <dir>

Run it from the repository root (the Halo image also takes the script path, since it puts the root on PYTHONPATH).

Ticket ``i`` uses seed ``--seed + i``, which must stay inside the split's range: train ``[0, 1e6)``, eval
``[1e6, 2e6)``, fresh ``>= 1e7``. Held-out kinds, variants and wordings appear only in fresh. Writes
``<out>/<split>.jsonl``.
"""

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

from competition.sre_env.faults import FaultKind
from competition.sre_env.kinds import registry
from competition.sre_env.ports import placeholder_indices
from competition.sre_env.wording import build_prompt

SPLIT_SEEDS = {"train": (0, 1_000_000), "eval": (1_000_000, 2_000_000), "fresh": (10_000_000, None)}
DEFAULT_LEVEL_WEIGHTS = {1: 0.4, 2: 0.35, 3: 0.25}
DEFAULT_UNFIXABLE_SHARE = 0.15


def validate_seeds(split: str, seed: int, n: int) -> None:
    """Raises when a ticket seed would leave the split's range."""
    low, high = SPLIT_SEEDS[split]
    if seed < low or (high is not None and seed + n > high):
        raise ValueError(f"{split} seeds must lie in [{low}, {high or 'inf'}); got {seed}..{seed + n - 1}")


def _eligible(kinds: list[FaultKind], split: str, fixable: bool) -> list[FaultKind]:
    return [kind for kind in kinds if kind.fixable == fixable and (split == "fresh" or not kind.held_out)]


def choose_kind(
    rng: random.Random, split: str, level_weights: dict[int, float], unfixable_share: float
) -> tuple[FaultKind, int, str]:
    """Fixable or not, then a level by weight, then a kind and a variant uniformly."""
    fixable = rng.random() >= unfixable_share
    kinds = _eligible(list(registry().values()), split, fixable)
    levels = sorted({level for kind in kinds for level in kind.levels if level_weights.get(level, 0) > 0})
    level = rng.choices(levels, weights=[level_weights[level] for level in levels])[0]
    kind = rng.choice([kind for kind in kinds if level in kind.levels])
    variant = rng.choice(kind.variants_for(include_held_out=split == "fresh"))
    return kind, level, variant


def build_row(split: str, seed: int, level_weights: dict[int, float], unfixable_share: float) -> dict:
    kind, level, variant = choose_kind(random.Random(seed), split, level_weights, unfixable_share)
    ticket = kind.build(random.Random(f"{kind.name}|{level}|{variant}|{seed}"), level, variant)
    prompt, wording = build_prompt(ticket, random.Random(f"wording|{seed}"), held_out_wording=split == "fresh")
    if placeholder_indices(prompt):
        raise ValueError(f"{kind.name}: the prompt must not name a port; ports differ per episode")
    return {
        "item_id": f"{split}-{seed}",
        "split": split,
        "seed": seed,
        "kind": kind.name,
        "level": level,
        "variant": variant,
        "fixable": ticket.fixable,
        "held_out": kind.held_out or variant in kind.held_out_variants,
        "wording": wording,
        "prompt": prompt,
        "spec": json.dumps(ticket.spec, sort_keys=True),
    }


def generate_split(
    split: str,
    n: int,
    seed: int,
    level_weights: dict[int, float] | None = None,
    unfixable_share: float = DEFAULT_UNFIXABLE_SHARE,
) -> list[dict]:
    validate_seeds(split, seed, n)
    weights = level_weights or DEFAULT_LEVEL_WEIGHTS
    return [build_row(split, seed + i, weights, unfixable_share) for i in range(n)]


def _parse_weights(text: str) -> dict[int, float]:
    """``1=0.4,2=0.35,3=0.25`` -> ``{1: 0.4, 2: 0.35, 3: 0.25}``."""
    weights = {}
    for part in text.split(","):
        level, _, weight = part.partition("=")
        weights[int(level)] = float(weight)
    return weights


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", required=True, choices=sorted(SPLIT_SEEDS))
    parser.add_argument("--n", type=int, required=True, help="number of tickets")
    parser.add_argument("--seed", type=int, default=None, help="first ticket's seed (default: the split's start)")
    parser.add_argument("--out", type=Path, required=True, help="output folder")
    parser.add_argument(
        "--level-weights", type=_parse_weights, default=DEFAULT_LEVEL_WEIGHTS, help="e.g. 1=0.4,2=0.35,3=0.25"
    )
    parser.add_argument("--unfixable-share", type=float, default=DEFAULT_UNFIXABLE_SHARE)
    args = parser.parse_args(argv)
    seed = SPLIT_SEEDS[args.split][0] if args.seed is None else args.seed
    rows = generate_split(args.split, args.n, seed, args.level_weights, args.unfixable_share)
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"{args.split}.jsonl"
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    counts = Counter((row["level"], row["kind"]) for row in rows)
    summary = "\n".join(f"  level {level} {kind}: {count}" for (level, kind), count in sorted(counts.items()))
    sys.stdout.write(f"wrote {len(rows)} tickets to {path}\n{summary}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
