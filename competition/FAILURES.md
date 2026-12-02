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
10. **Plan assumed a 3-GPU training layout (2 trainer + 1 vLLM).** That layout is Halo's *online* GRPO smoke test, a full fine-tune whose fit was never measured. Every *environmental* gpt-oss recipe uses 4 trainer GPUs + 2 vLLM servers at TP=2 (8 GPUs). Fix: budget for one 8-GPU machine (DECISIONS 21); a smaller layout is only an experiment in the smoke run.
11. **Plan underestimated Modal sandbox count.** Halo keeps one Modal sandbox per Ray environment actor (`rollout_actor_budget`, default 256 per node, gpt-oss recipe 128), each reserving 4 CPU and 8 GiB by default (`sandbox.md` "How it runs"). Fix: shrink `cpu`/`memory_mb` (our services are tiny; keep `memory_mb >= max_concurrency x 2048`), lower the actor count, and redo the Modal cost estimate before any run. Also: one failed call drops a whole shared sandbox and voids the other episodes on it that wrote files.
12. **The local bubblewrap sandbox needs extra Docker permissions** (`--privileged`, or `SYS_ADMIN` with seccomp and AppArmor unconfined, plus `--init` and a clean `/proc` mount). The standard `docker run` line has none. Fix: the judges' one eval command must include these flags; test it from a clean copy.
13. **Lexar SSD is NTFS** (`ntfs3`, mounted at `/mnt/storage` with fixed owner 1000). Docker's image storage cannot live on NTFS and the bubblewrap sandbox cannot change file owners there. Fix proposed: an ext4 image file on the SSD, loop-mounted (DECISIONS 20).
14. **Moving Docker's storage is not a one-line change on this laptop.** Docker 29 here uses the system containerd image store, so images live under `/var/lib/containerd`, not Docker's `data-root`, and two other containers (`editree-ci-runner`, `editree-ci-dind`) are running. Moving the main storage would restart Docker and stop them. Fix proposed: a separate Halo-only Docker engine whose storage is on the SSD file, leaving the main Docker untouched (DECISIONS 20).
15. **While setting up the SSD storage, Claude listed the top-level folder names of `/mnt/storage`** to check for a name clash, which went beyond "nothing else on it is read" (DECISIONS 20). No file was opened. Fix: from now on only `/mnt/storage/halo-docker` is touched.
16. **`WALKTHROUGH.md` was committed and pushed to `origin work`** under the handoff rule "commit and push after every meaningful step", but the owner wants it internal only. Fix: the commit was amended to drop the file and force-pushed (with lease); the file stays on disk, ignored through `.git/info/exclude`. Lesson: ask before committing any new kind of file that holds chat text or personal context.
