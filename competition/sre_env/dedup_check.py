"""Exact and near-duplicate tickets between splits: word 5-gram overlap on the prompt plus the file tree.

    python -m competition.sre_env.dedup_check <dir>/train.jsonl <dir>/eval.jsonl <dir>/fresh.jsonl

A ticket's text is its prompt, every file path and content, and the setup script. Shingles found in more than
``--boilerplate-share`` of a sample of rows (the shared app template) carry no identity and are dropped before the
Jaccard overlap is computed. Exits 1 when a pair from different splits is identical or overlaps at ``--threshold``
or more.
"""

import argparse
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

SHINGLE_WORDS = 5
DEFAULT_THRESHOLD = 0.5
DEFAULT_BOILERPLATE_SHARE = 0.2
BOILERPLATE_SAMPLE = 300
_WORD = re.compile(r"\w+")


@dataclass(frozen=True)
class ShingledTicket:
    split: str
    item_id: str
    digest: str
    shingles: frozenset[int]


@dataclass(frozen=True)
class Match:
    left: str
    right: str
    similarity: float
    exact: bool


def ticket_text(row: dict) -> str:
    spec = json.loads(row["spec"]) if isinstance(row["spec"], str) else row["spec"]
    files = "\n".join(f"{path}\n{content}" for path, content in sorted(spec["files"].items()))
    return f"{row['prompt']}\n{files}\n{spec['setup']}"


def shingles(text: str) -> set[int]:
    words = _WORD.findall(text.lower())
    return {hash(" ".join(words[i : i + SHINGLE_WORDS])) for i in range(max(1, len(words) - SHINGLE_WORDS + 1))}


def read_rows(path: Path) -> Iterator[dict]:
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def boilerplate(paths: list[Path], share: float) -> set[int]:
    """Shingles present in more than ``share`` of the first rows of every file."""
    counts: Counter[int] = Counter()
    seen = 0
    for path in paths:
        for i, row in enumerate(read_rows(path)):
            if i >= BOILERPLATE_SAMPLE:
                break
            counts.update(shingles(ticket_text(row)))
            seen += 1
    return {shingle for shingle, count in counts.items() if count > share * seen}


def load(path: Path, common: set[int]) -> list[ShingledTicket]:
    tickets = []
    for row in read_rows(path):
        text = ticket_text(row)
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        tickets.append(ShingledTicket(row["split"], row["item_id"], digest, frozenset(shingles(text) - common)))
    return tickets


def compare(left: list[ShingledTicket], right: list[ShingledTicket], threshold: float) -> tuple[list[Match], float]:
    """Pairs at or over ``threshold`` (or identical) and the highest overlap seen."""
    index: dict[int, list[int]] = defaultdict(list)
    for position, ticket in enumerate(right):
        for shingle in ticket.shingles:
            index[shingle].append(position)
    by_digest = {ticket.digest: ticket for ticket in right}
    matches, highest = [], 0.0
    for ticket in left:
        if ticket.digest in by_digest:
            matches.append(Match(ticket.item_id, by_digest[ticket.digest].item_id, 1.0, True))
            highest = 1.0
            continue
        shared: Counter[int] = Counter()
        for shingle in ticket.shingles:
            shared.update(index.get(shingle, ()))
        for position, overlap in shared.items():
            other = right[position]
            similarity = overlap / (len(ticket.shingles) + len(other.shingles) - overlap)
            highest = max(highest, similarity)
            if similarity >= threshold:
                matches.append(Match(ticket.item_id, other.item_id, round(similarity, 3), False))
    return matches, highest


def check(paths: list[Path], threshold: float, share: float) -> tuple[list[Match], dict[str, float]]:
    common = boilerplate(paths, share)
    splits = [load(path, common) for path in paths]
    matches, highest = [], {}
    for i in range(len(splits)):
        for j in range(i + 1, len(splits)):
            found, top = compare(splits[i], splits[j], threshold)
            matches.extend(found)
            highest[f"{paths[i].stem} vs {paths[j].stem}"] = round(top, 3)
    return matches, highest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("files", nargs="+", type=Path, help="one JSONL file per split")
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    parser.add_argument("--boilerplate-share", type=float, default=DEFAULT_BOILERPLATE_SHARE)
    args = parser.parse_args(argv)
    if len(args.files) < 2:
        parser.error("give at least two split files")
    matches, highest = check(args.files, args.threshold, args.boilerplate_share)
    lines = [f"highest overlap {pair}: {value}" for pair, value in highest.items()]
    lines += [f"{'exact' if m.exact else 'near'} duplicate: {m.left} ~ {m.right} ({m.similarity})" for m in matches]
    sys.stdout.write("\n".join(lines) + "\n")
    return 1 if matches else 0


if __name__ == "__main__":
    sys.exit(main())
