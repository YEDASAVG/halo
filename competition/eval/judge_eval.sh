#!/usr/bin/env bash
# Run the sre_fix evaluation inside the Halo Docker image with bubblewrap sandboxing.
#
# Usage (from the repo root, through bash so executable bits are never assumed):
#   # Against an already-served OpenAI-compatible checkpoint:
#   bash competition/eval/judge_eval.sh --model <model-id> --base_url http://127.0.0.1:8000/v1
#
#   # Self-contained on a GPU host (serves the checkpoint with Halo's vLLM image, runs eval, stops vLLM):
#   bash competition/eval/judge_eval.sh --serve --model <model-id>
#
# Extra flags after `--` are forwarded verbatim to `python -m competition.eval.run_eval`.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd -P)"

MODEL=""
BASE_URL=""
SERVE=0
PORT=8000
TP=1
GPU_MEM="0.85"
GPU_DEVICES="0"
SERVE_TIMEOUT=600
HALO_IMAGE="${HALO_IMAGE:-public.ecr.aws/whitecircle/halo:hopper-1.3.0}"
VLLM_IMAGE="${VLLM_IMAGE:-public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0}"
DOCKER_CONTEXT="${HALO_DOCKER_CONTEXT:-}"
OUT_DIR=""
REASONING_EFFORT="low"
EXTRA_ARGS=()

usage() {
  cat <<'EOF'
Usage:
  bash competition/eval/judge_eval.sh --model <model> --base_url <url> [options] [-- <run_eval args>]
  bash competition/eval/judge_eval.sh --model <model> --serve [options] [-- <run_eval args>]

Options:
  --model <id-or-dir>        Served model name or local merged checkpoint directory (required)
  --base_url <url>           Already-running OpenAI-compatible endpoint (mutually exclusive with --serve)
  --serve                    Launch Halo's vLLM container on local GPU(s) for the duration of the eval
  --port <port>              Port for --serve (default: 8000)
  --tp <n>                   Tensor-parallel size for --serve (default: 1)
  --gpu_mem <frac>           vLLM --gpu-memory-utilization for --serve (default: 0.85)
  --gpus <devices>           CUDA_VISIBLE_DEVICES for --serve (default: 0)
  --serve_timeout <sec>      Seconds to wait for vLLM /health under --serve (default: 600)
  --reasoning_effort <lvl>   Reasoning effort passed to run_eval (default: low; pass 'none' to omit)
  --out_dir <dir>            Output directory outside the repo tree (default: temp dir under HALO_SCRATCH or /tmp)
  --image <image>            Halo image for the eval runner (default: public.ecr.aws/whitecircle/halo:hopper-1.3.0)
  --vllm_image <image>       Halo vLLM image for --serve (default: public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0)
  --docker_context <ctx>     Optional Docker context (default: current Docker context)
  -h, --help                 Show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model) MODEL="${2:?missing value for --model}"; shift 2 ;;
    --base_url) BASE_URL="${2:?missing value for --base_url}"; shift 2 ;;
    --serve) SERVE=1; shift ;;
    --port) PORT="${2:?missing value for --port}"; shift 2 ;;
    --tp) TP="${2:?missing value for --tp}"; shift 2 ;;
    --gpu_mem) GPU_MEM="${2:?missing value for --gpu_mem}"; shift 2 ;;
    --gpus) GPU_DEVICES="${2:?missing value for --gpus}"; shift 2 ;;
    --serve_timeout) SERVE_TIMEOUT="${2:?missing value for --serve_timeout}"; shift 2 ;;
    --reasoning_effort) REASONING_EFFORT="${2:?missing value for --reasoning_effort}"; shift 2 ;;
    --out_dir) OUT_DIR="${2:?missing value for --out_dir}"; shift 2 ;;
    --image) HALO_IMAGE="${2:?missing value for --image}"; shift 2 ;;
    --vllm_image) VLLM_IMAGE="${2:?missing value for --vllm_image}"; shift 2 ;;
    --docker_context) DOCKER_CONTEXT="${2:?missing value for --docker_context}"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    --) shift; EXTRA_ARGS=("$@"); break ;;
    *) echo "error: unknown option '$1' (pass run_eval flags after '--')" >&2; exit 2 ;;
  esac
done

if [[ -z "$MODEL" ]]; then
  echo "error: --model is required" >&2
  usage >&2
  exit 2
fi
if [[ "$SERVE" -eq 1 && -n "$BASE_URL" ]]; then
  echo "error: pass either --serve or --base_url, not both" >&2
  exit 2
fi
if [[ "$SERVE" -eq 0 && -z "$BASE_URL" ]]; then
  echo "error: pass --base_url <url> (already served) or --serve (launch Halo vLLM locally)" >&2
  exit 2
fi

if [[ -z "$OUT_DIR" ]]; then
  OUT_BASE="${HALO_SCRATCH:-/tmp}"
  OUT_DIR="$(mktemp -d "${OUT_BASE%/}/sre-eval.XXXXXX")"
else
  OUT_DIR="$(realpath -m "$OUT_DIR")"
fi

case "${OUT_DIR}/" in
  "${REPO_ROOT}/"*)
    echo "error: --out_dir (${OUT_DIR}) must be outside the repository tree (${REPO_ROOT})" >&2
    exit 2
    ;;
esac
mkdir -p "$OUT_DIR"
OUT_DIR="$(cd "$OUT_DIR" && pwd -P)"

MODEL_ARG="$MODEL"
MODEL_MOUNT_ARGS=()
if [[ -d "$MODEL" ]]; then
  MODEL_ARG="$(cd "$MODEL" && pwd -P)"
  MODEL_MOUNT_ARGS=(-v "${MODEL_ARG}:${MODEL_ARG}:ro")
fi

# Build arguments forwarded to python -m competition.eval.run_eval.
EVAL_URL="${BASE_URL:-http://127.0.0.1:${PORT}/v1}"
EVAL_ARGS=(
  --base_url "$EVAL_URL"
  --model "$MODEL_ARG"
  --sandbox_backend bubblewrap
  --output_dir "$OUT_DIR"
)
if [[ "$REASONING_EFFORT" != "none" ]]; then
  EVAL_ARGS+=(--reasoning_effort "$REASONING_EFFORT")
fi
if [[ ${#EXTRA_ARGS[@]} -gt 0 ]]; then
  EVAL_ARGS+=("${EXTRA_ARGS[@]}")
fi

# Direct in-container mode when already invoked inside a Halo container without Docker.
if [[ -f "/.dockerenv" ]] && ! command -v docker >/dev/null 2>&1; then
  if [[ "$SERVE" -eq 1 ]]; then
    echo "error: --serve needs host Docker to start ${VLLM_IMAGE}; run from the host or pass --base_url" >&2
    exit 2
  fi
  if ! mountpoint -q /run/fullproc 2>/dev/null; then
    mkdir -p /run/fullproc
    if ! mount -t proc proc /run/fullproc; then
      echo "error: cannot mount /run/fullproc for bubblewrap; launch the container with --init --cap-add SYS_ADMIN --security-opt seccomp=unconfined --security-opt apparmor=unconfined" >&2
      exit 1
    fi
  fi
  export PYTHONDONTWRITEBYTECODE=1
  export HF_HOME="${OUT_DIR}/hf_cache"
  export HF_DATASETS_CACHE="${OUT_DIR}/hf_cache/datasets"
  cd "$REPO_ROOT"
  exec python -m competition.eval.run_eval "${EVAL_ARGS[@]}"
fi

DOCKER_CMD=(docker)
if [[ -n "$DOCKER_CONTEXT" ]]; then
  DOCKER_CMD+=(--context "$DOCKER_CONTEXT")
fi

VLLM_CONTAINER=""
cleanup() {
  if [[ -n "$VLLM_CONTAINER" ]]; then
    "${DOCKER_CMD[@]}" rm -f "$VLLM_CONTAINER" >/dev/null 2>&1 || true
  fi
}
trap cleanup EXIT INT TERM

if [[ "$SERVE" -eq 1 ]]; then
  VLLM_CONTAINER="sre-eval-vllm-$$-$(date +%s)"
  HF_CACHE_HOST="${HF_HOME:-${HOME}/.cache/huggingface}"
  mkdir -p "$HF_CACHE_HOST"
  VLLM_DOCKER_ARGS=(
    run -d --name "$VLLM_CONTAINER"
    --gpus all --ipc=host --network host
    -e CUDA_VISIBLE_DEVICES="$GPU_DEVICES"
    -e VLLM_ENFORCE_STRICT_TOOL_CALLING=0
    -v "${REPO_ROOT}/jinja-templates:/jinja-templates:ro"
    -v "${HF_CACHE_HOST}:/root/.cache/huggingface"
  )
  if [[ -n "${DOCKER_RUNTIME:-}" ]]; then
    VLLM_DOCKER_ARGS+=(--runtime="$DOCKER_RUNTIME")
  fi
  if [[ ${#MODEL_MOUNT_ARGS[@]} -gt 0 ]]; then
    VLLM_DOCKER_ARGS+=("${MODEL_MOUNT_ARGS[@]}")
  fi
  echo "Starting vLLM server (${VLLM_IMAGE}) for ${MODEL_ARG} on port ${PORT}..." >&2
  "${DOCKER_CMD[@]}" "${VLLM_DOCKER_ARGS[@]}" \
    "$VLLM_IMAGE" \
    "$MODEL_ARG" \
    --port "$PORT" \
    --tensor-parallel-size "$TP" \
    --gpu-memory-utilization "$GPU_MEM" \
    --dtype auto \
    --moe-backend triton \
    --enable-prefix-caching \
    --chat-template /jinja-templates/gpt-oss/gpt-oss-harmony.jinja \
    --enable-auto-tool-choice \
    --tool-parser-plugin /opt/gpt_oss_text_tool_parser.py \
    --tool-call-parser gpt_oss_text \
    --reasoning-parser-plugin /opt/gpt_oss_reasoning_parser.py \
    --reasoning-parser openai_gptoss >/dev/null

  DEADLINE=$(( $(date +%s) + SERVE_TIMEOUT ))
  while true; do
    if curl -fsS "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
      echo "vLLM server is healthy on http://127.0.0.1:${PORT}/v1" >&2
      break
    fi
    STATE="$("${DOCKER_CMD[@]}" inspect -f '{{.State.Status}}' "$VLLM_CONTAINER" 2>/dev/null || echo gone)"
    if [[ "$STATE" != "running" ]]; then
      echo "error: vLLM container exited before becoming healthy (state=${STATE})" >&2
      "${DOCKER_CMD[@]}" logs --tail 80 "$VLLM_CONTAINER" >&2 || true
      exit 1
    fi
    if [[ "$(date +%s)" -ge "$DEADLINE" ]]; then
      echo "error: timed out after ${SERVE_TIMEOUT}s waiting for vLLM /health" >&2
      "${DOCKER_CMD[@]}" logs --tail 80 "$VLLM_CONTAINER" >&2 || true
      exit 1
    fi
    sleep 2
  done
fi

echo "Running sre_fix eval in ${HALO_IMAGE} (bubblewrap sandbox, outputs in ${OUT_DIR})..." >&2
"${DOCKER_CMD[@]}" run --rm --init --network host \
  --cap-add SYS_ADMIN \
  --security-opt seccomp=unconfined \
  --security-opt apparmor=unconfined \
  --ulimit stack=67108864 \
  -e PYTHONDONTWRITEBYTECODE=1 \
  -e HF_HOME="${OUT_DIR}/hf_cache" \
  -e HF_DATASETS_CACHE="${OUT_DIR}/hf_cache/datasets" \
  -v "${REPO_ROOT}:/workspace:ro" \
  -v "${OUT_DIR}:${OUT_DIR}" \
  -w /workspace \
  "$HALO_IMAGE" \
  bash -c 'mkdir -p /run/fullproc && mount -t proc proc /run/fullproc && exec python -m competition.eval.run_eval "$@"' \
  _ "${EVAL_ARGS[@]}"
