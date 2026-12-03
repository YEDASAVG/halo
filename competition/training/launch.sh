#!/usr/bin/env bash
# Serve the policy with vLLM and train it on one Docker GPU node: 8 GPUs (2 servers at TP=2, 4 trainer GPUs) or
# 4 GPUs (1 server, 2 trainer GPUs), read from the config's rollout_server_configs.
#
#   bash competition/training/launch.sh <config.yaml> <scratch-dir> [trainer overrides, e.g. --max_steps=2]
#
# Run it from the repository root. <scratch-dir> is a local ext4, xfs or btrfs disk for models, checkpoints and
# sandboxes. Secrets come from .env.
set -euo pipefail

CONFIG="${1:?usage: launch.sh <config.yaml> <scratch-dir> [trainer overrides]}"
SCRATCH="$(realpath "${2:?usage: launch.sh <config.yaml> <scratch-dir> [trainer overrides]}")"
shift 2
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

REGISTRY=public.ecr.aws/whitecircle/halo
MODEL="$(sed -n 's/^model_name_or_path: *\([^ #]*\).*/\1/p' "$CONFIG")"
RUN="$(basename "$CONFIG" .yaml)"
SERVERS="$(grep -c '^ *- *url:' "$CONFIG")"
GPUS=$((SERVERS * 4))
MIN_FREE_GB=200

fail() { echo "error: $*" >&2; exit 1; }
grep -q REPLACE_ "$CONFIG" && fail "$CONFIG still holds REPLACE_ placeholders; create the White Circle policies first"
[[ -f .env ]] || fail "no .env in the repository root (it may be empty for the smoke run)"
FREE_GB="$(df -BG --output=avail "$SCRATCH" | tail -1 | tr -dc '0-9')"
((FREE_GB >= MIN_FREE_GB)) || fail "$SCRATCH has $FREE_GB GB free, needs $MIN_FREE_GB"
mapfile -t USED_MIB < <(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
((${#USED_MIB[@]} >= GPUS)) || fail "found ${#USED_MIB[@]} GPUs, $CONFIG needs $GPUS"
for used in "${USED_MIB[@]:0:GPUS}"; do ((used < 4096)) || fail "a GPU already holds $used MiB"; done

# Hopper has no FA4, and its other fused kernels drop gpt-oss's attention sinks.
IMAGE="$REGISTRY:blackwell-1.3.0" ATTENTION=()
if [[ "$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader -i 0)" == 9.* ]]; then
  IMAGE="$REGISTRY:hopper-1.3.0" ATTENTION=(--attn_implementation=eager)
fi

mkdir -p "$SCRATCH"/{hf,tmp,checkpoints}
chmod 1777 "$SCRATCH/tmp"
trap 'docker rm -f sre-trainer sre-vllm-0 sre-vllm-1 >/dev/null 2>&1 || true' EXIT
trap 'exit 130' INT TERM
COMMON=(--gpus all --ipc=host --network host -v "$SCRATCH:$SCRATCH" -e HF_HOME="$SCRATCH/hf"
  -e NCCL_IB_DISABLE=1 -e NCCL_NET=Socket -e NCCL_P2P_LEVEL=NVL -e "NCCL_SOCKET_IFNAME=^docker,veth")

for ((i = 0; i < SERVERS; i++)); do
  docker run -d --name "sre-vllm-$i" "${COMMON[@]}" -e CUDA_VISIBLE_DEVICES="$((2 * i)),$((2 * i + 1))" \
    -v "$PWD/jinja-templates:/jinja-templates:ro" "$REGISTRY:vllm-0.32.0" "$MODEL" \
    --port $((8000 + i)) --tensor-parallel-size 2 --gpu-memory-utilization 0.85 --dtype auto \
    --weight-transfer-config '{"backend": "nccl"}' --moe-backend triton --enable-return-routed-experts \
    --return-tokens-as-token-ids --logprobs-mode processed_logprobs --enable-prefix-caching \
    --chat-template /jinja-templates/gpt-oss/gpt-oss-harmony.jinja --enable-auto-tool-choice \
    --tool-parser-plugin /opt/gpt_oss_text_tool_parser.py --tool-call-parser gpt_oss_text \
    --reasoning-parser-plugin /opt/gpt_oss_reasoning_parser.py --reasoning-parser openai_gptoss
done
for ((i = 0; i < SERVERS; i++)); do
  until curl -fsS "http://127.0.0.1:$((8000 + i))/health" >/dev/null 2>&1; do
    [[ "$(docker inspect -f '{{.State.Running}}' "sre-vllm-$i")" == true ]] ||
      { docker logs --tail 80 "sre-vllm-$i" >&2; fail "vLLM server $i stopped"; }
    sleep 5
  done
done

# The bubblewrap sandbox needs SYS_ADMIN, unconfined seccomp and AppArmor, --init and a clean /proc mount.
TRAINER_GPUS="$(seq -s, $((SERVERS * 2)) $((GPUS - 1)))"
docker run --rm --init --name sre-trainer "${COMMON[@]}" --env-file .env -e CUDA_VISIBLE_DEVICES="$TRAINER_GPUS" \
  --cap-add SYS_ADMIN --cap-add SYS_PTRACE --security-opt seccomp=unconfined --security-opt apparmor=unconfined \
  --ulimit memlock=-1 --ulimit stack=67108864 --ulimit nofile=1048576 \
  -e HF_DATASETS_CACHE="$SCRATCH/hf/datasets" -e HALO_DATA_ROOT="$SCRATCH" -e TMPDIR="$SCRATCH/tmp" \
  -e HALO_SANDBOX_MAX_CONCURRENCY=2 -e DIST_NCCL_TIMEOUT_MINUTES=60 \
  -v "$PWD:/workspace" -w /workspace "$IMAGE" \
  bash -c 'mkdir -p /run/fullproc && mount -t proc proc /run/fullproc && exec torchrun "$@"' _ \
  --nproc_per_node=$((SERVERS * 2)) competition/sre_env/train.py "$CONFIG" \
  --output_dir="$SCRATCH/checkpoints/$RUN" "${ATTENTION[@]}" "$@" &
wait $!
