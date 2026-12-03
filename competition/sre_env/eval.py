#!/usr/bin/env python
"""Evaluation wrapper that registers ``sre_fix`` before calling Halo's stock ``eval_env`` entry point.

Usage:
    python competition/sre_env/eval.py --env_type sre_fix --dataset <path-or-hf-id> \\
        --context_fields spec --base_url http://localhost:8000/v1 --model <served-model>
"""

from competition.sre_env.env import register_sre_fix_environment
from scripts.environments.inference.eval_env import main as run_eval_env


def main() -> None:
    register_sre_fix_environment()
    run_eval_env()


if __name__ == "__main__":
    main()
