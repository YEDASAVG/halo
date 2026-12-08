#!/usr/bin/env bash
# Launch sre_fix environmental GRPO on Hugging Face Jobs (H200 network group) with Modal sandboxes.
#
#   bash competition/training/launch_hf.sh <config.yaml> --bucket <user/bucket> [options] [-- trainer overrides]
#
# Examples:
#   bash competition/training/launch_hf.sh competition/training/configs/smoke_4gpu.yaml \
#     --bucket user/halo-runs --dry-run
#   bash competition/training/launch_hf.sh competition/training/configs/run_c.yaml \
#     --bucket user/halo-runs --vllm-tp 1 --timeout 4h
#
# Stages only allowlisted runtime code (no .env, .git or personal notes), runs vLLM job(s) and the trainer job
# in one HF network group, and registers a trainer EXIT trap that cancels the vLLM job(s) automatically.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd -P)"

REGISTRY="public.ecr.aws/whitecircle/halo"
TRAIN_IMAGE="${REGISTRY}:hopper-1.3.0"
VLLM_IMAGE="${REGISTRY}:vllm-0.32.0-1.3.0"
DOCKER_CONTEXT="${HALO_DOCKER_CONTEXT:-halo}"

CONFIG=""
BUCKET=""
BASE_MODEL_BUCKET=""
GROUP=""
SERVERS_OVERRIDE=""
VLLM_TP=1
TIMEOUT=""
TRAIN_N=3000
MODAL_APP="halo-sre-fix"
MODAL_IMAGE="python:3.12-slim"
DRY_RUN=0
EXTRA_ARGS=()

usage() {
  cat <<'EOF'
Usage:
  bash competition/training/launch_hf.sh <config.yaml> --bucket <user/bucket> [options] [-- <trainer overrides>]

Options:
  --bucket <user/bucket>   Private Hugging Face Storage Bucket for checkpoints (required)
  --base-model-bucket <p>  Optional relpath inside --bucket to start from a merged checkpoint (e.g. checkpoints/run-d/checkpoint-45)
  --group <name>           HF network group name (default: sre-<run>-<timestamp>, <=46 chars)
  --servers <1|2>          Override rollout server count (1 -> 2 train GPUs + 1 vLLM; 2 -> 4 train + 2 vLLM)
  --vllm-tp <1|2>          GPUs per vLLM job: 1 -> h200 ($5/hr), 2 -> h200x2 ($10/hr) (default: 1)
  --timeout <dur>          Hard HF Jobs timeout per job (default: 1h for smoke*, 4h otherwise)
  --train-n <N>            Deterministic train tickets generated at trainer start (default: 3000)
  --modal-app <name>       Modal app name for sandboxes (default: halo-sre-fix)
  --modal-image <image>    Container image for Modal sandboxes (default: python:3.12-slim)
  --dry-run                Validate, stage and preview commands without submitting or spending credits
  -h, --help               Show this help
EOF
}

ORIG_ARGS=("$@")
while [[ $# -gt 0 ]]; do
  case "$1" in
    --bucket) BUCKET="${2:?missing value for --bucket}"; shift 2 ;;
    --base-model-bucket) BASE_MODEL_BUCKET="${2:?missing value for --base-model-bucket}"; shift 2 ;;
    --group) GROUP="${2:?missing value for --group}"; shift 2 ;;
    --servers) SERVERS_OVERRIDE="${2:?missing value for --servers}"; shift 2 ;;
    --vllm-tp) VLLM_TP="${2:?missing value for --vllm-tp}"; shift 2 ;;
    --timeout) TIMEOUT="${2:?missing value for --timeout}"; shift 2 ;;
    --train-n) TRAIN_N="${2:?missing value for --train-n}"; shift 2 ;;
    --modal-app) MODAL_APP="${2:?missing value for --modal-app}"; shift 2 ;;
    --modal-image) MODAL_IMAGE="${2:?missing value for --modal-image}"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    --) shift; EXTRA_ARGS=("$@"); break ;;
    -*) echo "error: unknown option '$1' (pass trainer overrides after '--')" >&2; exit 2 ;;
    *)
      if [[ -z "$CONFIG" ]]; then
        CONFIG="$1"; shift
      else
        echo "error: unexpected positional argument '$1'" >&2; exit 2
      fi
      ;;
  esac
done

fail() { echo "error: $*" >&2; exit 1; }

[[ -n "$CONFIG" ]] || { usage >&2; fail "config path is required"; }
[[ -n "$BUCKET" ]] || { usage >&2; fail "--bucket <user/bucket> is required"; }
[[ "$VLLM_TP" == "1" || "$VLLM_TP" == "2" ]] || fail "--vllm-tp must be 1 or 2, got '$VLLM_TP'"
[[ "$TRAIN_N" =~ ^[1-9][0-9]*$ ]] || fail "--train-n must be a positive integer, got '$TRAIN_N'"

ENV_FILE="${HALO_ENV_FILE-${REPO_ROOT}/.env}"

# When hf is absent on the host (e.g. laptop), re-exec inside the Halo Docker image on the configured context.
if ! command -v hf >/dev/null 2>&1; then
  command -v docker >/dev/null 2>&1 || fail "neither 'hf' nor 'docker' is available on PATH"
  ENV_FILE_ARGS=()
  if [[ -n "$ENV_FILE" && -f "$ENV_FILE" ]]; then
    ENV_FILE_ARGS=(--env-file "$ENV_FILE")
  fi
  exec docker --context "$DOCKER_CONTEXT" run --rm --network host \
    "${ENV_FILE_ARGS[@]}" \
    -v "${REPO_ROOT}:/workspace:ro" -w /workspace \
    "$TRAIN_IMAGE" \
    bash competition/training/launch_hf.sh "${ORIG_ARGS[@]}"
fi

cd "$REPO_ROOT"
[[ -f "$CONFIG" ]] || fail "config not found: $CONFIG"
CONFIG_REL="${CONFIG#./}"
RUN_RAW="$(basename "$CONFIG_REL" .yaml)"
RUN_SLUG="$(printf '%s' "$RUN_RAW" | tr '[:upper:]_' '[:lower:]-' | tr -cd 'a-z0-9-')"

if [[ -z "$TIMEOUT" ]]; then
  if [[ "$RUN_SLUG" == smoke* ]]; then TIMEOUT="1h"; else TIMEOUT="4h"; fi
fi
if [[ -z "$GROUP" ]]; then
  GROUP="$(printf 'sre-%s-%s' "$RUN_SLUG" "$(date -u +%m%d%H%M)" | cut -c1-46 | sed 's/-$//')"
fi
[[ "$GROUP" =~ ^[a-z0-9]([a-z0-9-]{0,44}[a-z0-9])?$ ]] || fail "invalid --group '$GROUP' (lowercase alnum/dash, <=46 chars)"

# Load missing vars from .env safely (without shell eval; Docker --env-file already loaded them if wrapped).
if [[ -n "$ENV_FILE" && -f "$ENV_FILE" ]]; then
  while IFS='=' read -r raw_key raw_val || [[ -n "${raw_key:-}" ]]; do
    key="${raw_key#"${raw_key%%[![:space:]]*}"}"
    [[ -z "$key" || "$key" == \#* ]] && continue
    [[ "$key" =~ ^[A-Za-z_][A-Za-z0-9_]*$ ]] || continue
    if [[ -z "${!key:-}" ]]; then
      export "${key}=${raw_val}"
    fi
  done < "$ENV_FILE"
fi

MODEL="$(sed -n 's/^model_name_or_path: *\([^ #]*\).*/\1/p' "$CONFIG_REL")"
[[ -n "$MODEL" ]] || fail "could not read model_name_or_path from $CONFIG_REL"
CONFIG_SERVERS="$(grep -c '^ *- *url:' "$CONFIG_REL")"
SERVERS="${SERVERS_OVERRIDE:-$CONFIG_SERVERS}"
((SERVERS >= 1 && SERVERS <= CONFIG_SERVERS && SERVERS <= 2)) || fail "invalid server count '$SERVERS' for $CONFIG_REL (config declares $CONFIG_SERVERS)"
TRAINER_GPUS=$((SERVERS * 2))
TRAINER_FLAVOR="h200x${TRAINER_GPUS}"
if [[ "$VLLM_TP" -eq 1 ]]; then VLLM_FLAVOR="h200"; else VLLM_FLAVOR="h200x2"; fi
HAS_WC=0
grep -q 'source: *whitecircle' "$CONFIG_REL" && HAS_WC=1

if [[ "$DRY_RUN" -eq 0 ]]; then
  grep -q 'REPLACE_' "$CONFIG_REL" && fail "$CONFIG_REL still holds REPLACE_ placeholders; create White Circle policies first"
  [[ -n "${HF_TOKEN:-}" ]] || fail "HF_TOKEN is empty; fill it in .env"
  [[ -n "${MODAL_TOKEN_ID:-}" ]] || fail "MODAL_TOKEN_ID is empty; add Modal token ID to .env"
  [[ -n "${MODAL_TOKEN_SECRET:-}" ]] || fail "MODAL_TOKEN_SECRET is empty; add Modal token secret to .env"
  if [[ "$HAS_WC" -eq 1 && -z "${WHITECIRCLE_API_KEY:-}" ]]; then
    fail "WHITECIRCLE_API_KEY is empty and $CONFIG_REL uses White Circle"
  fi
fi

# Stage only allowlisted runtime code outside the repo and validate the rendered HF+Modal config locally.
STAGE_ROOT="$(mktemp -d "${TMPDIR:-/tmp}/halo-hf-stage.XXXXXX")"
VLLM_JOB_IDS=()
SUBMITTED_OK=0
cleanup_launch() {
  if [[ "$SUBMITTED_OK" -eq 0 && ${#VLLM_JOB_IDS[@]} -gt 0 ]]; then
    echo "Launch failed mid-way; cancelling already-submitted vLLM job(s): ${VLLM_JOB_IDS[*]}" >&2
    for jid in "${VLLM_JOB_IDS[@]}"; do
      hf jobs cancel "$jid" >/dev/null 2>&1 || true
    done
  fi
  rm -rf "$STAGE_ROOT"
}
trap cleanup_launch EXIT
STAGE_DIR="${STAGE_ROOT}/repo"
STAGE_BUNDLE="${STAGE_ROOT}/bundle"
mkdir -p "$STAGE_BUNDLE"
python -m competition.training.hf_config stage --repo-root "$REPO_ROOT" --out "$STAGE_DIR"
tar -czf "${STAGE_BUNDLE}/code.tar.gz" -C "$STAGE_DIR" .

RENDER_FLAGS=(--base "$CONFIG_REL" --out "${STAGE_ROOT}/preview.yaml" --run-name "$RUN_SLUG" --network-group-prefix "preview-" --modal-app "$MODAL_APP" --modal-image "$MODAL_IMAGE" --num-servers "$SERVERS" --disable-wandb-if-unset)
if [[ -n "$BASE_MODEL_BUCKET" ]]; then
  BASE_MODEL_BUCKET="${BASE_MODEL_BUCKET#/}"
  RENDER_FLAGS+=(--model-path /tmp/base_model)
fi
if [[ "$DRY_RUN" -eq 1 ]]; then
  RENDER_FLAGS+=(--allow-placeholders)
fi
python -m competition.training.hf_config render "${RENDER_FLAGS[@]}"

VLLM_COMMON_ARGS=(
  --flavor "$VLLM_FLAVOR"
  --timeout "$TIMEOUT"
  --network-group "$GROUP"
  -e VLLM_SERVER_DEV_MODE=1
  -e VLLM_ENFORCE_STRICT_TOOL_CALLING=0
  -e NCCL_DEBUG=WARN
  -e NCCL_IB_DISABLE=1
  -e NCCL_NET=Socket
  -e NCCL_P2P_LEVEL=NVL
  -e HF_HOME=/tmp/hf
  --secrets HF_TOKEN
  -v "${STAGE_DIR}/jinja-templates/gpt-oss:/jinja-templates/gpt-oss:ro"
)

VLLM_MODEL_ARG="$MODEL"
if [[ -n "$BASE_MODEL_BUCKET" ]]; then
  VLLM_MODEL_ARG="/tmp/base_model"
fi
VLLM_SERVE_CMD=(
  vllm serve "$VLLM_MODEL_ARG"
  --port 8000
  --tensor-parallel-size "$VLLM_TP"
  --gpu-memory-utilization 0.85
  --dtype auto
  --weight-transfer-config '{"backend":"nccl"}'
  --moe-backend triton
  --enable-return-routed-experts
  --return-tokens-as-token-ids
  --logprobs-mode processed_logprobs
  --enable-prefix-caching
  --chat-template /jinja-templates/gpt-oss/gpt-oss-harmony.jinja
  --enable-auto-tool-choice
  --tool-parser-plugin /opt/gpt_oss_text_tool_parser.py
  --tool-call-parser gpt_oss_text
  --reasoning-parser-plugin /opt/gpt_oss_reasoning_parser.py
  --reasoning-parser openai_gptoss
)
if [[ -n "$BASE_MODEL_BUCKET" ]]; then
  VLLM_SERVE_CMD+=(--served-model-name /tmp/base_model)
  printf -v VLLM_CMD_STR ' %q' "${VLLM_SERVE_CMD[@]}"
  printf -v BASE_MODEL_URI_Q '%q' "hf://buckets/${BUCKET}/${BASE_MODEL_BUCKET}"
  VLLM_JOB_CMD=(
    bash -lc
    "set -euo pipefail; mkdir -p /tmp/base_model; echo 'Syncing base checkpoint -> /tmp/base_model...' >&2; hf buckets sync ${BASE_MODEL_URI_Q} /tmp/base_model --exclude '*.tmp*' --exclude 'optimizer*' --exclude 'rng_state*' --exclude 'resume_adapter*' --exclude 'scheduler.pt' --exclude 'prefetch_pending*'; exec${VLLM_CMD_STR}"
  )
else
  VLLM_JOB_CMD=("${VLLM_SERVE_CMD[@]}")
fi

# Build trainer secret flags (never send unused keys; vLLM receives HF_TOKEN only).
TRAINER_SECRET_ARGS=(--secrets HF_TOKEN --secrets MODAL_TOKEN_ID --secrets MODAL_TOKEN_SECRET)
if [[ "$HAS_WC" -eq 1 ]]; then
  TRAINER_SECRET_ARGS+=(--secrets WHITECIRCLE_API_KEY)
fi
if [[ -n "${WANDB_API_KEY:-}" ]] && grep -q 'wandb' "$CONFIG_REL"; then
  TRAINER_SECRET_ARGS+=(--secrets WANDB_API_KEY)
fi

printf -v CONFIG_Q '%q' "$CONFIG_REL"
printf -v RUN_SLUG_Q '%q' "$RUN_SLUG"
printf -v BUCKET_Q '%q' "$BUCKET"
printf -v MODAL_APP_Q '%q' "$MODAL_APP"
printf -v MODAL_IMAGE_Q '%q' "$MODAL_IMAGE"
EXTRA_QUOTED=""
if [[ ${#EXTRA_ARGS[@]} -gt 0 ]]; then
  printf -v EXTRA_QUOTED ' %q' "${EXTRA_ARGS[@]}"
fi

TRAINER_SYNC_BASE_BLOCK=""
TRAINER_MODEL_PATH_FLAG=""
if [[ -n "$BASE_MODEL_BUCKET" ]]; then
  printf -v TRAINER_BASE_URI_Q '%q' "hf://buckets/${BUCKET}/${BASE_MODEL_BUCKET}"
  TRAINER_SYNC_BASE_BLOCK=$(cat <<SYNC_EOF
mkdir -p /tmp/base_model
echo "Syncing base checkpoint ${TRAINER_BASE_URI_Q} -> /tmp/base_model..." >&2
hf buckets sync ${TRAINER_BASE_URI_Q} /tmp/base_model --exclude "*.tmp*" --exclude "optimizer*" --exclude "rng_state*" --exclude "resume_adapter*" --exclude "scheduler.pt" --exclude "prefetch_pending*"
SYNC_EOF
  )
  TRAINER_MODEL_PATH_FLAG=" --model-path /tmp/base_model"
fi

TRAINER_SCRIPT=$(cat <<EOF
set -euo pipefail
LOCAL_OUT="/tmp/checkpoints/${RUN_SLUG}"
REMOTE_OUT="hf://buckets/${BUCKET}/checkpoints/${RUN_SLUG}"
cleanup() {
  local rc=\$?
  ray stop --force >/dev/null 2>&1 || true
  for jid in \${VLLM_JOB_IDS:-}; do
    echo "Stopping vLLM job \${jid}..." >&2
    hf jobs cancel "\${jid}" >/dev/null 2>&1 || true
  done
  if [[ -d "\${LOCAL_OUT}" ]] && [[ -n "\$(ls -A "\${LOCAL_OUT}" 2>/dev/null || true)" ]]; then
    echo "Syncing \${LOCAL_OUT} -> \${REMOTE_OUT} (inference files only; excluding optimizer/resume_adapter/scheduler/prefetch)..." >&2
    hf buckets sync "\${LOCAL_OUT}" "\${REMOTE_OUT}" \
      --exclude "*.tmp*" \
      --exclude "*/optimizer*" \
      --exclude "*/rng_state*" \
      --exclude "*/resume_adapter/*" \
      --exclude "*/resume_adapter.json" \
      --exclude "*/scheduler.pt" \
      --exclude "*/prefetch_pending*" >&2 || echo "warning: bucket sync failed" >&2
    echo "Bucket sync finished." >&2
  fi
  exit "\${rc}"
}
trap cleanup EXIT
mkdir -p /tmp/repo "\${LOCAL_OUT}"
tar -xzf /repo/code.tar.gz -C /tmp/repo
${TRAINER_SYNC_BASE_BLOCK}
export PYTHONPATH=/tmp/repo
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export RAY_NUM_SERVER_CALL_THREAD=2
cd /tmp/repo
# Start one shared Ray head so ranks do not spawn duplicate clusters and hit container thread limits.
ray start --head --node-ip-address=127.0.0.1 --port=6379 --num-cpus=$((TRAINER_GPUS * 4 + 4)) --num-gpus=0 --include-dashboard=false --disable-usage-stats
python -m competition.sre_env.generate --split train --n ${TRAIN_N} --seed 0 --out /tmp/sre_fix_data
python -m competition.training.hf_config render \
  --base ${CONFIG_Q} \
  --out /tmp/hf_run.yaml \
  --run-name ${RUN_SLUG_Q} \
  --network-group-prefix "\${HF_NETWORK_GROUP_PREFIX:-}" \
  --dataset /tmp/sre_fix_data/train.jsonl \
  --output-dir "\${LOCAL_OUT}" \
  --modal-app ${MODAL_APP_Q} \
  --modal-image ${MODAL_IMAGE_Q} \
  --num-servers ${SERVERS}${TRAINER_MODEL_PATH_FLAG} \
  --disable-wandb-if-unset
for i in \$(seq 0 $((SERVERS - 1))); do
  url="http://\${HF_NETWORK_GROUP_PREFIX:-}vllm-\${i}:8000/health"
  echo "Waiting for \${url}..." >&2
  deadline=\$(( \$(date +%s) + 900 ))
  until curl -fsS "\${url}" >/dev/null 2>&1; do
    if (( \$(date +%s) >= deadline )); then
      echo "error: timed out waiting for \${url}" >&2
      exit 1
    fi
    sleep 10
  done
  echo "vLLM server \${i} healthy." >&2
done
torchrun --nproc_per_node=${TRAINER_GPUS} competition/sre_env/train.py /tmp/hf_run.yaml --ray_address=127.0.0.1:6379${EXTRA_QUOTED}
EOF
)

TOTAL_GPUS=$((SERVERS * VLLM_TP + TRAINER_GPUS))
HOURLY_USD=$((TOTAL_GPUS * 5))
echo "=== HF Jobs plan: ${RUN_SLUG} ==="
echo "Network group : ${GROUP}"
echo "vLLM servers  : ${SERVERS} x ${VLLM_FLAVOR} (TP=${VLLM_TP})"
echo "Trainer       : 1 x ${TRAINER_FLAVOR} (DP=${TRAINER_GPUS})"
echo "Total GPUs    : ${TOTAL_GPUS} x H200 (~\$${HOURLY_USD}/hr while running, hard timeout ${TIMEOUT})"
if [[ -n "$BASE_MODEL_BUCKET" ]]; then
  echo "Base model    : hf://buckets/${BUCKET}/${BASE_MODEL_BUCKET} -> /tmp/base_model"
fi
echo "Checkpoints   : hf://buckets/${BUCKET}/checkpoints/${RUN_SLUG}"
echo "Modal app     : ${MODAL_APP} (${MODAL_IMAGE}, $((TRAINER_GPUS * 4)) sandboxes max)"
echo "Staged code   : ${STAGE_BUNDLE}/code.tar.gz ($(du -sh "${STAGE_BUNDLE}/code.tar.gz" | awk '{print $1}'))"

if [[ "$DRY_RUN" -eq 1 ]]; then
  echo ""
  echo "[dry-run] No jobs submitted and \$0 spent."
  for key in HF_TOKEN MODAL_TOKEN_ID MODAL_TOKEN_SECRET; do
    if [[ -z "${!key:-}" ]]; then
      echo "[dry-run] Note: ${key} is currently empty in .env (required before a real launch)."
    fi
  done
  if [[ "$HAS_WC" -eq 1 && -z "${WHITECIRCLE_API_KEY:-}" ]]; then
    echo "[dry-run] Note: WHITECIRCLE_API_KEY is empty in .env (required for this config)."
  fi
  if grep -q 'REPLACE_' "$CONFIG_REL"; then
    echo "[dry-run] Note: ${CONFIG_REL} still has REPLACE_ placeholders (fill White Circle IDs before launch)."
  fi
  echo "[dry-run] Rendered HF+Modal config validated cleanly at ${STAGE_ROOT}/preview.yaml."
  exit 0
fi

extract_job_id() {
  local raw="$1"
  local id
  id="$(printf '%s\n' "$raw" | awk 'NF{last=$0} END{print last}')"
  [[ "$id" =~ ^[A-Za-z0-9_-]+$ ]] || fail "could not parse HF job ID from output: ${raw}"
  printf '%s' "$id"
}

for ((i = 0; i < SERVERS; i++)); do
  raw_out="$(hf jobs run --detach --quiet \
    --name "sre-${RUN_SLUG}-vllm-${i}" \
    --network-alias "vllm-${i}" \
    "${VLLM_COMMON_ARGS[@]}" \
    "$VLLM_IMAGE" -- "${VLLM_JOB_CMD[@]}")"
  jid="$(extract_job_id "$raw_out")"
  echo "Submitted vLLM job ${i}: ${jid}"
  VLLM_JOB_IDS+=("$jid")
done

raw_trainer="$(hf jobs run --detach --quiet \
  --name "sre-${RUN_SLUG}-trainer" \
  --network-alias trainer \
  --flavor "$TRAINER_FLAVOR" \
  --timeout "$TIMEOUT" \
  --network-group "$GROUP" \
  -e PYTHONUNBUFFERED=1 \
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  -e NCCL_DEBUG=WARN \
  -e NCCL_IB_DISABLE=1 \
  -e NCCL_NET=Socket \
  -e NCCL_P2P_LEVEL=NVL \
  -e DIST_NCCL_TIMEOUT_MINUTES=60 \
  -e HF_HOME=/tmp/hf \
  -e HF_DATASETS_CACHE=/tmp/hf/datasets \
  -e TMPDIR=/tmp \
  -e HALO_DATA_ROOT=/tmp \
  -e "VLLM_JOB_IDS=${VLLM_JOB_IDS[*]}" \
  "${TRAINER_SECRET_ARGS[@]}" \
  -v "${STAGE_BUNDLE}:/repo:ro" \
  "$TRAIN_IMAGE" -- bash -lc "$TRAINER_SCRIPT")"
TRAINER_JOB_ID="$(extract_job_id "$raw_trainer")"
SUBMITTED_OK=1

echo "Submitted trainer job: ${TRAINER_JOB_ID}"
echo ""
echo "Monitor : hf jobs logs ${TRAINER_JOB_ID}"
echo "Cancel  : hf jobs cancel ${TRAINER_JOB_ID} ${VLLM_JOB_IDS[*]}"
