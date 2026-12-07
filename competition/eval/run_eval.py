#!/usr/bin/env python
"""Run the ``sre_fix`` evaluation on generated eval and fresh splits against any OpenAI-compatible endpoint.

Generates tickets deterministically from seeds (no download needed), invokes Halo's ``sre_fix`` evaluation loop once
per split and repeat with one native ``--seed`` per repeat, then scores the saved trajectories without re-grading.
Prints a summary table and writes JSON.

    python -m competition.eval.run_eval --base_url http://127.0.0.1:8000/v1 --model openai/gpt-oss-20b
"""

import argparse
import json
import os
import sys
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from competition.eval.scoring import (
    RepeatScore,
    SplitSummary,
    aggregate_split,
    build_report,
    format_table,
    score_repeat,
)
from competition.sre_env.env import ENVIRONMENT_NAME, REWARD_MODES, register_sre_fix_environment
from competition.sre_env.generate import (
    DEFAULT_LEVEL_WEIGHTS,
    DEFAULT_UNFIXABLE_SHARE,
    SPLIT_SEEDS,
    generate_split,
    validate_seeds,
)
from halo.configs.script_arguments import DEFAULT_ANSWER_FIELD
from halo.entrypoints.eval_contract import DEFAULT_SPLIT
from halo.entrypoints.generic_env_eval import DEFAULT_ID_FIELD, run_generic_env_eval
from halo.environments.rollout_config import RANDOM_REASONING_EFFORT, VALID_REASONING_EFFORTS
from halo.environments.sandbox.factory import BACKENDS
from halo.inference.endpoints import DEFAULT_LOCAL_BASE_URL, resolve_local_api_key
from halo.log import configure_cli_logging
from scripts.environments.eval_arguments import add_eval_args

EVAL_SPLITS = ("eval", "fresh")
DEFAULT_TICKETS_PER_SPLIT = 300
DEFAULT_REPEATS = 3
DEFAULT_SAMPLING_SEED = 42
DEFAULT_SANDBOX_BACKEND = "bubblewrap"
DEFAULT_MAX_WORKERS = 32
ALLOWED_SANDBOX_BACKENDS = tuple(name for name in BACKENDS if name != "local")
REASONING_EFFORT_CHOICES = (*VALID_REASONING_EFFORTS, RANDOM_REASONING_EFFORT)
SAMPLING_SEED_MECHANISM = "halo_eval_seed"


@dataclass(frozen=True)
class EvalRunConfig:
    """Validated configuration for one multi-split, multi-repeat ``sre_fix`` evaluation."""

    base_url: str
    model: str
    api_key: str
    splits: tuple[str, ...] = EVAL_SPLITS
    eval_n: int = DEFAULT_TICKETS_PER_SPLIT
    fresh_n: int = DEFAULT_TICKETS_PER_SPLIT
    eval_seed: int = SPLIT_SEEDS["eval"][0]
    fresh_seed: int = SPLIT_SEEDS["fresh"][0]
    level_weights: Mapping[int, float] = field(default_factory=lambda: dict(DEFAULT_LEVEL_WEIGHTS))
    unfixable_share: float = DEFAULT_UNFIXABLE_SHARE
    repeats: int = DEFAULT_REPEATS
    sampling_seed: int = DEFAULT_SAMPLING_SEED
    sandbox_backend: str = DEFAULT_SANDBOX_BACKEND
    sandbox_url: str | None = None
    sandbox_options: Mapping[str, Any] = field(default_factory=dict)
    reward_mode: str = "honest"
    reasoning_effort: str | None = None
    training_config: str | None = None
    max_turns: int | None = None
    temperature: float | None = None
    top_p: float | None = None
    max_tokens: int | None = None
    request_timeout: float | None = None
    max_workers: int = DEFAULT_MAX_WORKERS
    output_dir: Path | None = None
    output_json: Path | None = None


def validate_sandbox_backend(backend: str, *, sandbox_url: str | None = None, allow_local: bool = False) -> str:
    """Validate and normalize ``sandbox_backend`` (lowercased). Refuses ``local`` unless test-only ``allow_local`` is
    set."""
    normalized = backend.strip().lower()
    if normalized == "local" and not allow_local:
        raise ValueError(
            "sandbox_backend='local' is refused for evaluation because it is unconfined and lets an agent interfere "
            f"with its own grading; use {DEFAULT_SANDBOX_BACKEND!r} (default) or another confined backend "
            f"({', '.join(ALLOWED_SANDBOX_BACKENDS)})"
        )
    if normalized not in BACKENDS:
        raise ValueError(f"unknown sandbox_backend {backend!r}; expected one of {', '.join(ALLOWED_SANDBOX_BACKENDS)}")
    if normalized == "remote" and not sandbox_url:
        raise ValueError("sandbox_backend='remote' requires --sandbox_url")
    if normalized != "remote" and sandbox_url:
        raise ValueError(f"--sandbox_url applies only to sandbox_backend='remote', not {normalized!r}")
    return normalized


def _parse_level_weights(text: str) -> dict[int, float]:
    weights: dict[int, float] = {}
    for part in text.split(","):
        level, sep, weight = part.partition("=")
        if not sep:
            raise argparse.ArgumentTypeError(f"expected LEVEL=WEIGHT entries, got {part!r}")
        weights[int(level)] = float(weight)
    return weights


def _parse_json_object(text: str, *, flag_name: str) -> dict[str, Any]:
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{flag_name} must be a JSON object: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ValueError(f"{flag_name} must be a JSON object, got {type(parsed).__name__}")
    return parsed


def _default_output_dir() -> Path:
    root = os.environ.get("HALO_DATA_ROOT") or tempfile.gettempdir()
    return Path(tempfile.mkdtemp(prefix="sre-eval-", dir=root))


def _write_tickets_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")


def _build_env_kwargs(config: EvalRunConfig, sandbox_backend: str) -> dict[str, Any]:
    # Pin reward_terms=None so an eval run never invokes paid external scorers even under --training_config.
    kwargs: dict[str, Any] = {
        "sandbox_backend": sandbox_backend,
        "reward_mode": config.reward_mode,
        "reward_terms": None,
    }
    if config.reasoning_effort is not None:
        kwargs["reasoning_effort"] = config.reasoning_effort
    if config.sandbox_url is not None:
        kwargs["sandbox_url"] = config.sandbox_url
    if config.sandbox_options:
        kwargs["sandbox_options"] = dict(config.sandbox_options)
    return kwargs


def _build_eval_parser() -> argparse.ArgumentParser:
    """Parser mirroring ``scripts/environments/inference/eval_env.py`` so every Halo default stays inherited."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--env_type", default=None)
    add_eval_args(parser)
    parser.add_argument("--split", default=DEFAULT_SPLIT)
    parser.add_argument("--prompt_field", default="prompt")
    parser.add_argument("--answer_field", default=DEFAULT_ANSWER_FIELD)
    parser.add_argument("--context_fields", nargs="*", default=[])
    parser.add_argument("--group_by", default=None)
    parser.add_argument("--id_field", default=DEFAULT_ID_FIELD)
    parser.add_argument("--env_kwargs", default="{}")
    parser.add_argument("--num_examples", type=int, default=100)
    parser.add_argument("--num_samples", type=int, default=1)
    parser.add_argument("--success_threshold", type=float, default=1.0)
    parser.add_argument("--max_turns", type=int, default=None)
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--max_tokens", type=int, default=None)
    parser.add_argument("--max_workers", type=int, default=32)
    return parser


def _build_eval_namespace(
    config: EvalRunConfig,
    *,
    split: str,
    dataset_path: Path,
    trajectory_path: Path,
    results_path: Path,
    env_kwargs: Mapping[str, Any],
    seed: int,
) -> argparse.Namespace:
    # Seed defaults from Halo's own eval parser so added flags (like save_reasoning) never break this wrapper.
    args = _build_eval_parser().parse_args([f"--dataset={dataset_path}", f"--model={config.model}"])
    args.env_type = ENVIRONMENT_NAME
    args.base_url = config.base_url
    args.api_key = config.api_key
    args.training_config = config.training_config
    args.top_p = config.top_p
    args.request_timeout = config.request_timeout
    args.output_path = str(results_path)
    args.save_trajectories = str(trajectory_path)
    args.seed = seed
    args.split = split
    args.prompt_field = "prompt"
    args.answer_field = DEFAULT_ANSWER_FIELD
    args.context_fields = ["spec"]
    args.group_by = "kind"
    args.id_field = "item_id"
    args.env_kwargs = json.dumps(env_kwargs)
    args.num_examples = 0
    args.num_samples = 1
    args.success_threshold = 1.0
    args.max_turns = config.max_turns
    args.temperature = config.temperature
    args.max_tokens = config.max_tokens
    args.max_workers = config.max_workers
    return args


def _split_params(config: EvalRunConfig, split: str) -> tuple[int, int]:
    if split == "eval":
        return config.eval_n, config.eval_seed
    if split == "fresh":
        return config.fresh_n, config.fresh_seed
    raise ValueError(f"unsupported split {split!r}; expected one of {EVAL_SPLITS}")


def run_eval(
    config: EvalRunConfig,
    *,
    _allow_local_sandbox: bool = False,
) -> tuple[dict[str, Any], str]:
    """Generate tickets, run ``sre_fix`` via Halo's eval path across repeats, score saved trajectories and write JSON.

    ``_allow_local_sandbox`` is an internal hook for unprivileged unit tests and is never exposed on the CLI.
    """
    sandbox_backend = validate_sandbox_backend(
        config.sandbox_backend, sandbox_url=config.sandbox_url, allow_local=_allow_local_sandbox
    )
    if config.reward_mode not in REWARD_MODES:
        raise ValueError(f"reward_mode must be one of {REWARD_MODES}, got {config.reward_mode!r}")
    if config.repeats < 1:
        raise ValueError(f"repeats must be >= 1, got {config.repeats}")
    if config.max_workers < 1:
        raise ValueError(f"max_workers must be >= 1, got {config.max_workers}")
    if not config.splits:
        raise ValueError("at least one split must be selected")
    if len(set(config.splits)) != len(config.splits):
        raise ValueError(f"duplicate splits in {config.splits!r}")

    split_specs: list[tuple[str, int, int]] = []
    for split in config.splits:
        n, seed = _split_params(config, split)
        if n < 1:
            raise ValueError(f"ticket count for split {split!r} must be >= 1, got {n}")
        validate_seeds(split, seed, n)
        split_specs.append((split, n, seed))

    out_dir = (config.output_dir or _default_output_dir()).resolve()
    tickets_dir = out_dir / "tickets"
    trajectories_dir = out_dir / "trajectories"
    results_dir = out_dir / "results"
    summary_path = (config.output_json or (out_dir / "summary.json")).resolve()

    register_sre_fix_environment()
    env_kwargs = _build_env_kwargs(config, sandbox_backend)
    sampling_seeds = [config.sampling_seed + idx for idx in range(config.repeats)]

    summaries: list[SplitSummary] = []
    for split, n, seed in split_specs:
        rows = generate_split(
            split,
            n,
            seed,
            level_weights=dict(config.level_weights),
            unfixable_share=config.unfixable_share,
        )
        dataset_path = tickets_dir / f"{split}.jsonl"
        _write_tickets_jsonl(dataset_path, rows)

        repeat_scores: list[RepeatScore] = []
        for rep_idx, rep_seed in enumerate(sampling_seeds):
            traj_path = trajectories_dir / f"{split}_repeat{rep_idx}.jsonl"
            res_path = results_dir / f"{split}_repeat{rep_idx}.json"
            eval_args = _build_eval_namespace(
                config,
                split=split,
                dataset_path=dataset_path,
                trajectory_path=traj_path,
                results_path=res_path,
                env_kwargs=env_kwargs,
                seed=rep_seed,
            )
            run_generic_env_eval(eval_args)
            repeat_scores.append(score_repeat(rows, traj_path, repeat_index=rep_idx, sampling_seed=rep_seed))

        summaries.append(aggregate_split(split, repeat_scores))

    metadata = {
        "model": config.model,
        "base_url": config.base_url,
        "sandbox_backend": sandbox_backend,
        "reward_mode": config.reward_mode,
        "reasoning_effort": config.reasoning_effort,
        "repeats": config.repeats,
        "sampling_seeds": sampling_seeds,
        "sampling_seed_mechanism": SAMPLING_SEED_MECHANISM,
        "output_dir": str(out_dir),
        "split_seeds": {split: {"n": n, "seed": seed} for split, n, seed in split_specs},
    }
    report = build_report(summaries, metadata=metadata)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    table = format_table(summaries, model=config.model, sandbox_backend=sandbox_backend)
    return report, table


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--base_url",
        default=DEFAULT_LOCAL_BASE_URL,
        help="OpenAI-compatible base URL (default: %(default)s).",
    )
    parser.add_argument("--model", required=True, help="Served model name.")
    parser.add_argument(
        "--api_key",
        default=resolve_local_api_key(),
        help="API key (default: $VLLM_API_KEY, else $OPENAI_API_KEY, else placeholder for keyless local servers).",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=list(EVAL_SPLITS),
        choices=list(EVAL_SPLITS),
        help="Splits to evaluate (default: eval fresh).",
    )
    parser.add_argument(
        "--eval_n",
        type=int,
        default=DEFAULT_TICKETS_PER_SPLIT,
        help="Number of generated eval tickets (default: %(default)s).",
    )
    parser.add_argument(
        "--fresh_n",
        type=int,
        default=DEFAULT_TICKETS_PER_SPLIT,
        help="Number of generated fresh tickets (default: %(default)s).",
    )
    parser.add_argument(
        "--eval_seed",
        type=int,
        default=SPLIT_SEEDS["eval"][0],
        help="First seed for the eval split (default: %(default)s).",
    )
    parser.add_argument(
        "--fresh_seed",
        type=int,
        default=SPLIT_SEEDS["fresh"][0],
        help="First seed for the fresh split (default: %(default)s).",
    )
    parser.add_argument(
        "--level_weights",
        type=_parse_level_weights,
        default=DEFAULT_LEVEL_WEIGHTS,
        help="Level mix as LEVEL=WEIGHT pairs (default: 1=0.4,2=0.35,3=0.25).",
    )
    parser.add_argument(
        "--unfixable_share",
        type=float,
        default=DEFAULT_UNFIXABLE_SHARE,
        help="Share of unfixable tickets (default: %(default)s).",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=DEFAULT_REPEATS,
        help="Number of repeats per split, each with its own sampling seed (default: %(default)s).",
    )
    parser.add_argument(
        "--sampling_seed",
        type=int,
        default=DEFAULT_SAMPLING_SEED,
        help="Starting run seed; repeat i passes --seed=(sampling_seed + i) to Halo's eval runner.",
    )
    parser.add_argument(
        "--sandbox_backend",
        default=DEFAULT_SANDBOX_BACKEND,
        help=f"Sandbox backend (default: %(default)s; 'local' is refused). Allowed: {', '.join(ALLOWED_SANDBOX_BACKENDS)}.",
    )
    parser.add_argument("--sandbox_url", default=None, help="Sandbox URL (required only for sandbox_backend=remote).")
    parser.add_argument(
        "--sandbox_options",
        default="{}",
        help="JSON dict of constructor options for the sandbox backend (e.g. Modal cpu/memory_mb).",
    )
    parser.add_argument(
        "--reward_mode",
        default="honest",
        choices=list(REWARD_MODES),
        help="Environment reward mode recorded on trajectories (default: %(default)s).",
    )
    parser.add_argument(
        "--reasoning_effort",
        default=None,
        choices=list(REASONING_EFFORT_CHOICES),
        help="Optional reasoning_effort sent on requests (e.g. low for gpt-oss).",
    )
    parser.add_argument(
        "--training_config",
        default=None,
        help="Optional environmental-GRPO YAML to adopt rollout settings from (external rewards remain off).",
    )
    parser.add_argument("--max_turns", type=int, default=None, help="Max environment turns per episode.")
    parser.add_argument("--temperature", type=float, default=None, help="Sampling temperature override.")
    parser.add_argument("--top_p", type=float, default=None, help="Nucleus sampling override.")
    parser.add_argument("--max_tokens", type=int, default=None, help="Max tokens per generation override.")
    parser.add_argument("--request_timeout", type=float, default=None, help="Per-generation HTTP timeout (s).")
    parser.add_argument(
        "--max_workers",
        type=int,
        default=DEFAULT_MAX_WORKERS,
        help="Concurrent episodes per repeat (default: %(default)s).",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=None,
        help="Directory outside the repo for generated tickets, trajectories and summary (default: temp dir).",
    )
    parser.add_argument(
        "--output_json",
        type=Path,
        default=None,
        help="Explicit JSON output path (default: <output_dir>/summary.json).",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    configure_cli_logging()
    args = parse_args(argv)
    try:
        sandbox_options = _parse_json_object(args.sandbox_options, flag_name="--sandbox_options")
        config = EvalRunConfig(
            base_url=args.base_url,
            model=args.model,
            api_key=args.api_key,
            splits=tuple(args.splits),
            eval_n=args.eval_n,
            fresh_n=args.fresh_n,
            eval_seed=args.eval_seed,
            fresh_seed=args.fresh_seed,
            level_weights=args.level_weights,
            unfixable_share=args.unfixable_share,
            repeats=args.repeats,
            sampling_seed=args.sampling_seed,
            sandbox_backend=args.sandbox_backend,
            sandbox_url=args.sandbox_url,
            sandbox_options=sandbox_options,
            reward_mode=args.reward_mode,
            reasoning_effort=args.reasoning_effort,
            training_config=args.training_config,
            max_turns=args.max_turns,
            temperature=args.temperature,
            top_p=args.top_p,
            max_tokens=args.max_tokens,
            request_timeout=args.request_timeout,
            max_workers=args.max_workers,
            output_dir=args.output_dir,
            output_json=args.output_json,
        )
        report, table = run_eval(config)
    except ValueError as exc:
        sys.stderr.write(f"error: {exc}\n")
        return 2
    sys.stdout.write(table)
    summary_path = (args.output_json or (Path(report["output_dir"]) / "summary.json")).resolve()
    sys.stdout.write(f"JSON summary written to {summary_path}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
