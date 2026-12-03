#!/usr/bin/env python
"""Environmental GRPO training wrapper that registers ``sre_fix`` before calling Halo's stock trainer.

Usage:
    torchrun --nproc_per_node=4 competition/sre_env/train.py <config.yaml>
"""

from competition.sre_env.env import register_sre_fix_environment
from halo.entrypoints.script import with_distributed_teardown
from scripts.training.grpo.environmental import main as run_environmental_grpo


def main() -> None:
    register_sre_fix_environment()
    run_environmental_grpo()


if __name__ == "__main__":
    with_distributed_teardown(main)()
