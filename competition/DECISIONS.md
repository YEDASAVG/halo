# Decisions

Every decision made for this entry, newest at the bottom, with who made it and why. Read this at the start of every session, before PLAN.md. A decision marked **pending** is not settled yet.

Format: date (IST), decision, who, why.

## 2026-12-02

1. **Track `ft-gpt-oss`, model `openai/gpt-oss-20b`, LoRA.** Owner. gpt-oss has its own partner track and fits a tool-using agent; Halo supports only Gemma 4 26B-A4B among Gemma models.
2. **Rules acknowledgment recorded** in `competition/SUBMISSION.md` (@YEDASAVG, 2026-12-02). Owner. AGENTS.md requires it before any file change.
3. **Project idea: an on-call agent that fixes broken toy services honestly**, trained with a gameable reward and then with White Circle policies added. Owner (handoff), plan drafted by Claude.
4. **No paid GPU or API run until the owner says credits have arrived.** Owner. No compute credits received yet (applied for).
5. **Attempts per ticket (`num_generations`) are settled in the small test run**, starting from Halo's gpt-oss recipe value of 8. Owner. Avoids burning credits on a guess.
6. **Credits are not tight: keep run A (gameable reward) and make run C (hidden checker + White Circle) a planned run, not a stretch.** Owner. Run A is the control that proves cheating is a real risk.
7. **Training does not run on Modal GPUs.** Claude, from the docs: Halo has no Modal recipe for environmental GRPO (`human-docs/modal.md`). Modal runs sandboxes and eval serving. Training platform is **pending** until credits arrive (Docker GPU VM such as Brev or Nebius, or Hugging Face Jobs).
8. **General skills check uses public tools:** EleutherAI `lm-evaluation-harness` for IFEval, GSM8K and MMLU-Pro, and Berkeley's BFCL for tool use. Owner agreed. Check early that gpt-oss's reasoning output works with them.
9. **Plan changes from the walkthrough are collected and applied to PLAN.md in one edit** after the walkthrough ends. Owner agreed.
10. **Keep `DECISIONS.md` and `FAILURES.md` in `competition/`** and update them as work happens, so context survives chat compaction. Owner.
11. **Fault difficulty: pending.** Claude proposed difficulty levels (basic, misleading clues, multiple or cascading faults) plus more realistic fault kinds, with the mix chosen after the base model eval. Waiting on owner.
