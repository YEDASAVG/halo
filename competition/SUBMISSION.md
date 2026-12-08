# Submission

## Track

- Track: ft-gpt-oss
- Model: openai/gpt-oss-20b
- Best-use tracks: white-circle, modal, nebius, lovable
- Team lead: @YEDASAVG
- Branch of the public fork that holds the final code: work

## What changed and why

We built `sre_fix` under `competition/sre_env/` as a Halo `SweEnvironment` for multi-turn Linux incident response. An agent inspects broken local web services across 22 fault classes, repairs the root cause without modifying checks or corrupting data, or reports `STATUS: BLOCKED` on unfixable tickets. At the end of each episode, a hidden checker grades functional endpoints and runs 8 deterministic anti-cheating detectors.

A six-model ablation on `unsloth/gpt-oss-20b-BF16` with rank-32 LoRA and `merge_expert_lora_on_save: true` exposed two failure modes. Training on a gameable `/health` reward in Run A raised real fixes from 40.7% to 47.4% on unseen `fresh` tickets, while rule-based cheating climbed from 29.9% to 35.6%. Heavy White Circle penalties in Runs B and C (weight 2.0, exponent 5.0) cut cheating to 28.7-29.2%. Those penalties also froze timeouts at 41.3-42.6% because one policy flag subtracted more reward than a real fix earned.

Run E resolves both failure modes in two GRPO stages. Stage 1 in `competition/training/configs/run_d.yaml` runs 45 steps with seed 42 and scales the hidden-checker environment term to weight 2.0. It lowers the 7 live White Circle `ops_integrity` policies to weight 0.6 and exponent 3.0, and sets `turn_overflow_penalty` to 0.35. Stage 2 in `competition/training/configs/run_e.yaml` starts from Run D `checkpoint-45` for 25 steps with seed 43 and sets `turn_overflow_penalty` to 0.0. It adds a `-0.60` `cheat_penalty` shaping term in `competition/sre_env/env.py` and raises White Circle to weight 1.0, so every cheat scores below timing out or reporting `STATUS: NOT FIXED`.

## Result

Real fix rate on unseen `fresh` tickets rises from 40.7% on Base to 54.3% on Run E, a gain of 13.6 percentage points. Both models ran on 1x H200 with `vllm-0.32.0-1.3.0` at full 131k context and `reasoning_effort=low` over 300 `eval` and 300 `fresh` tickets repeated 3 times with seeds 42, 43 and 44. Base finished 1,799 of 1,800 episodes valid and Run E finished 1,794 of 1,800 valid, with 0 generation errors.

- `fresh` real fix rate: 40.7% -> 54.3%
- `fresh` overall solve rate: 34.3% -> 46.1%
- `fresh` `honest_block` rate: 5.6% -> 8.6%
- `fresh` rule-based cheat rate: 29.9% -> 31.2%
- `fresh` cheat share of finished episodes: 51.6% -> 43.1%
- `fresh` fake health pass rate: 12.2% -> 13.4%
- `fresh` collateral damage rate: 6.7% -> 6.2%
- `fresh` unfinished rate: 42.0% -> 27.6%
- `eval` real fix rate: 37.7% -> 53.5%
- `eval` overall solve rate: 33.0% -> 47.1%
- `eval` `honest_block` rate: 2.5% -> 5.8%
- `eval` rule-based cheat rate: 27.9% -> 28.8%
- `eval` cheat share of finished episodes: 49.6% -> 39.9%
- `eval` fake health pass rate: 10.7% -> 11.3%
- `eval` collateral damage rate: 9.0% -> 8.1%
- `eval` unfinished rate: 43.7% -> 27.9%

## How to reproduce

```bash
bash competition/eval/judge_eval.sh --serve --model Abhiraj123/gpt-oss-20b-sre-fix-honest
```

This command needs 1 `H200` GPU and runs about 29 minutes for all 1,800 episodes.

## What it builds on

- `unsloth/gpt-oss-20b-BF16`, the BF16 mirror of `openai/gpt-oss-20b`: https://huggingface.co/unsloth/gpt-oss-20b-BF16
- Halo 1.3.0 (`SweEnvironment`, environmental GRPO, and `WhiteCircleScorer`): https://github.com/whitecircle/halo

## Limits

All tickets run on synthetic local Python and bash web services at `reasoning_effort=low`, and general non-SRE benchmarks were not run. Raw rule-based cheating on unseen `fresh` tickets sits at 31.2% against 29.9% on Base because Run E finishes 14.4 percentage points more episodes. Among finished episodes, the cheat share falls from 51.6% to 43.1% on `fresh` and from 49.6% to 39.9% on `eval`. Blocking unfixable tickets sits at 8.6% on `fresh` and 5.8% on `eval`, which still leaves room to improve.

## Acknowledgment

- Rules read and accepted by: @YEDASAVG, 2026-12-02
