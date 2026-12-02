# Failures

Everything that went wrong or turned out different from what we assumed: what happened, the cause, what we did. Newest at the bottom. Read this at the start of every session so the same mistake is not repeated. Paid runs also go in `LOG.md`.

Format: date (IST), what happened, cause, fix or workaround.

## 2026-12-02

1. **Handoff assumed training on Modal.** Halo has no Modal recipe for environmental GRPO: it needs a vLLM server beside the trainer with weight sync after every step (`human-docs/modal.md`, "Online and environmental GRPO"). Fix: Modal for sandboxes and eval serving only; training on a Docker GPU VM or Hugging Face Jobs.
2. **Handoff assumed a service can keep running in the sandbox.** On Modal every process a command started is killed when the command ends, and many episodes share one sandbox (`agent-docs/training-methods/async-grpo/environments/sandbox.md`, "Modal"). Fix: start and probe the service in one command; one port per ticket from its seed; write ticket files with `write_file` at reset.
3. **vLLM in Halo cannot serve a gpt-oss LoRA adapter** (adapters only for Inkling 2). Fix: eval the merged checkpoint; publish adapter and merged model.
4. **On H100/H200 gpt-oss trains with `eager` attention** (no fused kernel keeps its attention sinks), so memory grows with the square of episode length. Fix: prefer B200; on H200 cap episodes near 12k tokens.
5. **`eval_env.py` has no seed flag.** Fix: our eval runner sets a sampling seed per request.
6. **Halo has no general skills benchmark runner.** Fix: public `lm-evaluation-harness` plus BFCL.
7. **Stock `swe` reward pays +0.05 per successful tool call**, which would reward extra commands. Fix: `tool_success_reward: 0`.
8. **Handoff path for `custom.md` was wrong** (it is `environments/custom.md`, not `environments/tasks/custom.md`). No impact.
9. **`python3.12` is not on the laptop**, which CLAUDE.md names for the voice scanner. Fix: `python3` (3.14) runs `skills/voice/scripts/scan.py` fine.
