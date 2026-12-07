#!/usr/bin/env bash
# Run official judge-parity sre_fix evaluation on Hugging Face Jobs (1x H200 vLLM + 1x cpu-upgrade eval client).
#
#   bash competition/eval/launch_hf_eval.sh --name <slug> --model <hub-id-or-bucket-path> --bucket <user/bucket> [options]
#
# Examples:
#   # Dry-run base model official eval (300 eval + 300 fresh x 3 repeats = 1,800 episodes, $0):
#   bash competition/eval/launch_hf_eval.sh \
#     --name base-full --model unsloth/gpt-oss-20b-BF16 --bucket Abhiraj123/halo-sre-runs --dry-run
#
#   # Launch trained checkpoint stored in HF bucket:
#   bash competition/eval/launch_hf_eval.sh \
#     --name run-a-full --model bucket:checkpoints/run-a-b200/checkpoint-40 \
#     --served-name run-a-b200 --bucket Abhiraj123/halo-sre-runs
#
# Architecture:
#   - Job 1 (h200, ~$5.00/hr): public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0 serving full model context with
#     exact judge_eval.sh flags inside a private HF network group (HF_TOKEN only; no Modal/WC/W&B secrets).
#   - Job 2 (cpu-upgrade, ~$0.03/hr): public.ecr.aws/whitecircle/halo:hopper-1.3.0 running
#     `python -m competition.eval.run_eval` with exact judge_eval.sh defaults (no --training_config),
#     Modal gVisor sandboxes (16 CPU / 16 GB / 16 slots), and an EXIT trap that ALWAYS cancels the H200 vLLM job
#     and syncs summary.json + trajectories to hf://buckets/<bucket>/evals/<slug>.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd -P)"

REGISTRY="public.ecr.aws/whitecircle/halo"
EVAL_IMAGE="${REGISTRY}:hopper-1.3.0"
VLLM_IMAGE="${REGISTRY}:vllm-0.32.0-1.3.0"
DOCKER_CONTEXT="${HALO_DOCKER_CONTEXT:-halo}"
LOCAL_EVAL_API_KEY="halo-local-eval"

EVAL_NAME=""
MODEL_SOURCE=""
SERVED_NAME=""
BUCKET=""
GROUP=""
VLLM_FLAVOR="h200"
CLIENT_FLAVOR="cpu-upgrade"
TIMEOUT="4h"
SPLITS="eval fresh"
EVAL_N=300
FRESH_N=300
REPEATS=3
SAMPLING_SEED=42
REASONING_EFFORT="low"
MAX_WORKERS=24
MODAL_APP="halo-sre-fix"
MODAL_IMAGE="python:3.12-slim"
DRY_RUN=0

usage() {
  cat <<'EOF'
Usage:
  bash competition/eval/launch_hf_eval.sh --name <slug> --model <hub-id-or-bucket:path> --bucket <user/bucket> [options]

Required:
  --name <slug>              Eval run slug; outputs save to hf://buckets/<bucket>/evals/<slug>
  --model <id-or-bucket>     HF Hub model ID (e.g. unsloth/gpt-oss-20b-BF16) or bucket:<relpath>
                             (e.g. bucket:checkpoints/run-a-b200/checkpoint-40)
  --bucket <user/bucket>     Private HF Storage Bucket for eval outputs (and bucket:* checkpoints)

Options:
  --served-name <name>       Served OpenAI model name (default: --model for Hub IDs, or --name for bucket:*)
  --group <name>             HF network group name (default: sre-eval-<slug>-<MMDDHHMM>, <=46 chars)
  --vllm-flavor <flavor>     HF Jobs GPU flavor for vLLM (default: h200 [$5.00/hr]; allowed: h200, h200x2)
  --client-flavor <flavor>   HF Jobs CPU flavor for eval runner (default: cpu-upgrade [$0.03/hr])
  --timeout <dur>            Hard HF Jobs timeout per job (default: 4h)
  --splits "<s1 s2>"         Space-separated splits: eval, fresh, or "eval fresh" (default: "eval fresh")
  --eval-n <N>               Tickets in eval split (default: 300)
  --fresh-n <N>              Tickets in fresh split (default: 300)
  --repeats <N>              Sampling repeats per split (default: 3)
  --sampling-seed <N>        Base sampling seed (default: 42)
  --reasoning-effort <lvl>   Reasoning effort: low|medium|high|none (default: low)
  --max-workers <N>          Concurrent eval workers (default: 24)
  --modal-app <name>         Modal app name for child SRE sandboxes (default: halo-sre-fix)
  --modal-image <image>      Container image for child SRE sandboxes (default: python:3.12-slim)
  --dry-run                  Validate, stage, and print plan without submitting or spending credits
  -h, --help                 Show this help
EOF
}

ORIG_ARGS=("$@")
while [[ $# -gt 0 ]]; do
  case "$1" in
    --name) EVAL_NAME="${2:?missing value for --name}"; shift 2 ;;
    --model) MODEL_SOURCE="${2:?missing value for --model}"; shift 2 ;;
    --served-name) SERVED_NAME="${2:?missing value for --served-name}"; shift 2 ;;
    --bucket) BUCKET="${2:?missing value for --bucket}"; shift 2 ;;
    --group) GROUP="${2:?missing value for --group}"; shift 2 ;;
    --vllm-flavor) VLLM_FLAVOR="${2:?missing value for --vllm-flavor}"; shift 2 ;;
    --client-flavor) CLIENT_FLAVOR="${2:?missing value for --client-flavor}"; shift 2 ;;
    --timeout) TIMEOUT="${2:?missing value for --timeout}"; shift 2 ;;
    --splits) SPLITS="${2:?missing value for --splits}"; shift 2 ;;
    --eval-n) EVAL_N="${2:?missing value for --eval-n}"; shift 2 ;;
    --fresh-n) FRESH_N="${2:?missing value for --fresh-n}"; shift 2 ;;
    --repeats) REPEATS="${2:?missing value for --repeats}"; shift 2 ;;
    --sampling-seed) SAMPLING_SEED="${2:?missing value for --sampling-seed}"; shift 2 ;;
    --reasoning-effort) REASONING_EFFORT="${2:?missing value for --reasoning-effort}"; shift 2 ;;
    --max-workers) MAX_WORKERS="${2:?missing value for --max-workers}"; shift 2 ;;
    --modal-app) MODAL_APP="${2:?missing value for --modal-app}"; shift 2 ;;
    --modal-image) MODAL_IMAGE="${2:?missing value for --modal-image}"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "error: unknown option '$1'" >&2; usage >&2; exit 2 ;;
  esac
done

fail() { echo "error: $*" >&2; exit 1; }

[[ -n "$EVAL_NAME" ]] || fail "--name is required"
[[ -n "$MODEL_SOURCE" ]] || fail "--model is required"
[[ -n "$BUCKET" ]] || fail "--bucket is required"
[[ "$EVAL_N" =~ ^[1-9][0-9]*$ ]] || fail "--eval-n must be a positive integer, got '$EVAL_N'"
[[ "$FRESH_N" =~ ^[1-9][0-9]*$ ]] || fail "--fresh-n must be a positive integer, got '$FRESH_N'"
[[ "$REPEATS" =~ ^[1-9][0-9]*$ ]] || fail "--repeats must be a positive integer, got '$REPEATS'"
[[ "$SAMPLING_SEED" =~ ^[0-9]+$ ]] || fail "--sampling-seed must be a non-negative integer, got '$SAMPLING_SEED'"
[[ "$MAX_WORKERS" =~ ^[1-9][0-9]*$ ]] || fail "--max-workers must be a positive integer, got '$MAX_WORKERS'"

case "$REASONING_EFFORT" in
  low|medium|high|none) ;;
  *) fail "--reasoning-effort must be low, medium, high, or none, got '$REASONING_EFFORT'" ;;
esac

case "$VLLM_FLAVOR" in
  h200) VLLM_TP=1; VLLM_RATE="5.00" ;;
  h200x2) VLLM_TP=2; VLLM_RATE="10.00" ;;
  *) fail "--vllm-flavor must be h200 or h200x2, got '$VLLM_FLAVOR'" ;;
esac

case "$CLIENT_FLAVOR" in
  cpu-basic) CLIENT_RATE="0.01" ;;
  cpu-upgrade) CLIENT_RATE="0.03" ;;
  cpu-xl) CLIENT_RATE="1.00" ;;
  *) fail "--client-flavor must be cpu-basic, cpu-upgrade, or cpu-xl, got '$CLIENT_FLAVOR'" ;;
esac

EVAL_SLUG="$(printf '%s' "$EVAL_NAME" | tr '[:upper:]_' '[:lower:]-' | tr -cd 'a-z0-9-')"
[[ -n "$EVAL_SLUG" ]] || fail "invalid --name '$EVAL_NAME'"

# Validate split names and compute exact episode count (safe under set -u).
SPLIT_ARR=()
read -r -a SPLIT_ARR <<< "$SPLITS"
((${#SPLIT_ARR[@]} > 0)) || fail "--splits must list at least one split (eval, fresh)"
SEEN_EVAL=0
SEEN_FRESH=0
TICKETS_PER_REPEAT=0
for sp in "${SPLIT_ARR[@]}"; do
  case "$sp" in
    eval)
      ((SEEN_EVAL == 0)) || fail "duplicate split 'eval' in --splits"
      SEEN_EVAL=1
      TICKETS_PER_REPEAT=$((TICKETS_PER_REPEAT + EVAL_N))
      ;;
    fresh)
      ((SEEN_FRESH == 0)) || fail "duplicate split 'fresh' in --splits"
      SEEN_FRESH=1
      TICKETS_PER_REPEAT=$((TICKETS_PER_REPEAT + FRESH_N))
      ;;
    *)
      fail "unknown split '$sp' in --splits (expected 'eval' and/or 'fresh')"
      ;;
  esac
done
TOTAL_EPISODES=$((TICKETS_PER_REPEAT * REPEATS))

IS_BUCKET_MODEL=0
BUCKET_MODEL_REL=""
if [[ "$MODEL_SOURCE" == bucket:* ]]; then
  IS_BUCKET_MODEL=1
  BUCKET_MODEL_REL="${MODEL_SOURCE#bucket:}"
  BUCKET_MODEL_REL="${BUCKET_MODEL_REL#/}"
  [[ -n "$BUCKET_MODEL_REL" ]] || fail "--model bucket:<relpath> requires a non-empty relative path"
  if [[ -z "$SERVED_NAME" ]]; then
    SERVED_NAME="$EVAL_SLUG"
  fi
else
  if [[ -z "$SERVED_NAME" ]]; then
    SERVED_NAME="$MODEL_SOURCE"
  fi
fi

if [[ -z "$GROUP" ]]; then
  GROUP="$(printf 'sre-eval-%s-%s' "$EVAL_SLUG" "$(date -u +%m%d%H%M)" | cut -c1-46 | sed 's/-$//')"
fi
[[ "$GROUP" =~ ^[a-z0-9]([a-z0-9-]{0,44}[a-z0-9])?$ ]] || fail "invalid --group '$GROUP' (lowercase alnum/dash, <=46 chars)"

ENV_FILE="${HALO_ENV_FILE-${REPO_ROOT}/.env}"

# When hf is absent on the host (e.g. laptop), re-exec inside the Halo Docker image.
if ! command -v hf >/dev/null 2>&1; then
  command -v docker >/dev/null 2>&1 || fail "neither 'hf' nor 'docker' is available on PATH"
  ENV_FILE_ARGS=()
  if [[ -n "$ENV_FILE" && -f "$ENV_FILE" ]]; then
    ENV_FILE_ARGS=(--env-file "$ENV_FILE")
  fi
  exec docker --context "$DOCKER_CONTEXT" run --rm --network host \
    "${ENV_FILE_ARGS[@]}" \
    -v "${REPO_ROOT}:/workspace:ro" -w /workspace \
    "$EVAL_IMAGE" \
    bash competition/eval/launch_hf_eval.sh "${ORIG_ARGS[@]}"
fi

cd "$REPO_ROOT"
export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

# Load missing vars from .env safely (supports optional 'export ' prefix and matching single/double quotes).
if [[ -n "$ENV_FILE" && -f "$ENV_FILE" ]]; then
  while IFS= read -r raw_line || [[ -n "${raw_line:-}" ]]; do
    line="${raw_line%$'\r'}"
    line="${line#"${line%%[![:space:]]*}"}"
    [[ -z "$line" || "$line" == \#* ]] && continue
    [[ "$line" == export[[:space:]]* ]] && line="${line#export}" && line="${line#"${line%%[![:space:]]*}"}"
    [[ "$line" == *=* ]] || continue
    key="${line%%=*}"
    val="${line#*=}"
    key="${key%"${key##*[![:space:]]}"}"
    [[ "$key" =~ ^[A-Za-z_][A-Za-z0-9_]*$ ]] || continue
    if [[ ${#val} -ge 2 ]]; then
      if [[ ( "${val:0:1}" == '"' && "${val: -1}" == '"' ) || ( "${val:0:1}" == "'" && "${val: -1}" == "'" ) ]]; then
        val="${val:1:${#val}-2}"
      fi
    fi
    if [[ -z "${!key:-}" ]]; then
      export "${key}=${val}"
    fi
  done < "$ENV_FILE"
fi

if [[ "$DRY_RUN" -eq 0 ]]; then
  [[ -n "${HF_TOKEN:-}" ]] || fail "HF_TOKEN is empty; fill it in .env"
  [[ -n "${MODAL_TOKEN_ID:-}" ]] || fail "MODAL_TOKEN_ID is empty; add Modal token ID to .env"
  [[ -n "${MODAL_TOKEN_SECRET:-}" ]] || fail "MODAL_TOKEN_SECRET is empty; add Modal token secret to .env"
fi

# Stage allowlisted runtime code outside the repo.
STAGE_ROOT="$(mktemp -d "${TMPDIR:-/tmp}/halo-hf-eval-stage.XXXXXX")"
VLLM_JOB_ID=""
SUBMITTED_OK=0
cleanup_launch() {
  if [[ "$SUBMITTED_OK" -eq 0 && -n "$VLLM_JOB_ID" ]]; then
    echo "Launch failed mid-way; cancelling already-submitted vLLM job: ${VLLM_JOB_ID}" >&2
    hf jobs cancel "$VLLM_JOB_ID" >/dev/null 2>&1 || true
  fi
  rm -rf "$STAGE_ROOT"
}
trap cleanup_launch EXIT
STAGE_DIR="${STAGE_ROOT}/repo"
STAGE_BUNDLE="${STAGE_ROOT}/bundle"
mkdir -p "$STAGE_BUNDLE"
python3 -m competition.training.hf_config stage --repo-root "$REPO_ROOT" --out "$STAGE_DIR"
tar -czf "${STAGE_BUNDLE}/code.tar.gz" -C "$STAGE_DIR" .

# Build exact judge_eval.sh vLLM serve flags (full model context, no --max-model-len cap).
VLLM_COMMON_ARGS=(
  --flavor "$VLLM_FLAVOR"
  --timeout "$TIMEOUT"
  --network-group "$GROUP"
  -e VLLM_SERVER_DEV_MODE=1
  -e VLLM_ENFORCE_STRICT_TOOL_CALLING=0
  -e HF_HOME=/tmp/hf
  --secrets HF_TOKEN
  -v "${STAGE_DIR}/jinja-templates/gpt-oss:/jinja-templates/gpt-oss:ro"
)

SERVE_TARGET="$MODEL_SOURCE"
if [[ "$IS_BUCKET_MODEL" -eq 1 ]]; then
  VLLM_COMMON_ARGS+=(-v "hf://buckets/${BUCKET}:/mnt/bucket:ro")
  SERVE_TARGET="/tmp/model"
fi

VLLM_SERVE_FLAGS=(
  --host 0.0.0.0
  --port 8000
  --tensor-parallel-size "$VLLM_TP"
  --gpu-memory-utilization 0.85
  --dtype auto
  --moe-backend triton
  --enable-prefix-caching
  --chat-template /jinja-templates/gpt-oss/gpt-oss-harmony.jinja
  --enable-auto-tool-choice
  --tool-parser-plugin /opt/gpt_oss_text_tool_parser.py
  --tool-call-parser gpt_oss_text
  --reasoning-parser-plugin /opt/gpt_oss_reasoning_parser.py
  --reasoning-parser openai_gptoss
  --served-model-name "$SERVED_NAME"
  --api-key "$LOCAL_EVAL_API_KEY"
)

if [[ "$IS_BUCKET_MODEL" -eq 1 ]]; then
  printf -v SRC_PATH_Q '%q' "/mnt/bucket/${BUCKET_MODEL_REL}"
  printf -v FLAGS_Q ' %q' "${VLLM_SERVE_FLAGS[@]}"
  VLLM_RUN_CMD=(
    bash -lc
    "set -euo pipefail
SRC=${SRC_PATH_Q}
for req in config.json generation_config.json model.safetensors.index.json tokenizer.json trainer_state.json; do
  if [[ ! -f \"\${SRC}/\${req}\" ]]; then
    echo \"error: incomplete checkpoint at \${SRC}; missing \${req}\" >&2
    exit 1
  fi
done
echo \"Staging checkpoint \${SRC} -> /tmp/model (skipping resume_adapter/scheduler)...\" >&2
mkdir -p /tmp/model
for f in \"\${SRC}\"/*; do
  base=\"\$(basename \"\$f\")\"
  case \"\$base\" in
    resume_adapter|resume_adapter.json|scheduler.pt|prefetch_pending*|*.tmp*) continue ;;
  esac
  if [[ -f \"\$f\" ]]; then
    cp -L \"\$f\" \"/tmp/model/\${base}\"
  fi
done
exec vllm serve /tmp/model${FLAGS_Q}"
  )
else
  VLLM_RUN_CMD=(vllm serve "$SERVE_TARGET" "${VLLM_SERVE_FLAGS[@]}")
fi

# Build exact judge-parity run_eval CLI arguments via shared modal_eval helpers (no --training_config).
SANDBOX_OPTIONS_JSON="$(python3 - "$MODAL_APP" "$MODAL_IMAGE" <<'PY'
import json, sys
from competition.eval.modal_eval import build_eval_sandbox_options
print(json.dumps(build_eval_sandbox_options(app_name=sys.argv[1], image_name=sys.argv[2])))
PY
)"

printf -v SERVED_NAME_Q '%q' "$SERVED_NAME"
printf -v SANDBOX_JSON_Q '%q' "$SANDBOX_OPTIONS_JSON"
printf -v BUCKET_Q '%q' "$BUCKET"
printf -v EVAL_SLUG_Q '%q' "$EVAL_SLUG"
printf -v API_KEY_Q '%q' "$LOCAL_EVAL_API_KEY"
SPLITS_Q=""
for sp in "${SPLIT_ARR[@]}"; do
  printf -v sp_q '%q' "$sp"
  SPLITS_Q="${SPLITS_Q} ${sp_q}"
done
EFFORT_FLAG=""
if [[ "$REASONING_EFFORT" != "none" ]]; then
  printf -v eff_q '%q' "$REASONING_EFFORT"
  EFFORT_FLAG=" --reasoning_effort ${eff_q}"
fi

EVAL_SCRIPT=$(cat <<EOF
set -euo pipefail
LOCAL_OUT="/tmp/evals/${EVAL_SLUG}"
REMOTE_OUT="hf://buckets/${BUCKET}/evals/${EVAL_SLUG}"
cleanup() {
  local rc=\$?
  if [[ -n "\${VLLM_JOB_ID:-}" ]]; then
    echo "Cancelling vLLM job \${VLLM_JOB_ID}..." >&2
    hf jobs cancel "\${VLLM_JOB_ID}" >/dev/null 2>&1 || true
  fi
  if [[ -d "\${LOCAL_OUT}" ]] && [[ -n "\$(ls -A "\${LOCAL_OUT}" 2>/dev/null || true)" ]]; then
    echo "Syncing eval outputs \${LOCAL_OUT} -> \${REMOTE_OUT}..." >&2
    hf buckets sync "\${LOCAL_OUT}" "\${REMOTE_OUT}" --exclude "*.tmp*" >&2 || echo "warning: eval bucket sync failed" >&2
    echo "Eval bucket sync finished." >&2
  fi
  exit "\${rc}"
}
trap cleanup EXIT

mkdir -p /tmp/repo "\${LOCAL_OUT}"
tar -xzf /repo/code.tar.gz -C /tmp/repo
export PYTHONPATH=/tmp/repo
# Prove White Circle and W&B cannot be reached during eval.
unset WHITECIRCLE_API_KEY WHITECIRCLE_DEPLOYMENT_ID WHITECIRCLE_BASE_URL WANDB_API_KEY
cd /tmp/repo

VLLM_HOST="\${HF_NETWORK_GROUP_PREFIX:-}vllm"
HEALTH_URL="http://\${VLLM_HOST}:8000/health"
echo "Waiting for \${HEALTH_URL} (timeout 900s)..." >&2
deadline=\$(( \$(date +%s) + 900 ))
until curl -fsS "\${HEALTH_URL}" >/dev/null 2>&1; do
  if (( \$(date +%s) >= deadline )); then
    echo "error: timed out waiting for \${HEALTH_URL}" >&2
    exit 1
  fi
  if [[ -n "\${VLLM_JOB_ID:-}" ]]; then
    vstate="\$(hf jobs inspect "\${VLLM_JOB_ID}" 2>/dev/null | python3 -c 'import json,sys; d=json.load(sys.stdin); d=d[0] if isinstance(d,list) else d; print((d.get("status") or {}).get("stage",""))' 2>/dev/null || true)"
    case "\${vstate}" in
      ERROR|CANCELED|CANCELLED|COMPLETED)
        echo "error: vLLM job \${VLLM_JOB_ID} terminated early with stage=\${vstate}" >&2
        exit 1
        ;;
    esac
  fi
  sleep 10
done
echo "vLLM server healthy on \${VLLM_HOST}:8000. Running official sre_fix eval..." >&2

python3 -m competition.eval.run_eval \
  --base_url "http://\${VLLM_HOST}:8000/v1" \
  --model ${SERVED_NAME_Q} \
  --api_key ${API_KEY_Q} \
  --splits${SPLITS_Q} \
  --eval_n ${EVAL_N} \
  --fresh_n ${FRESH_N} \
  --repeats ${REPEATS} \
  --sampling_seed ${SAMPLING_SEED} \
  --sandbox_backend modal \
  --sandbox_options ${SANDBOX_JSON_Q} \
  --reward_mode honest \
  --max_workers ${MAX_WORKERS} \
  --output_dir "\${LOCAL_OUT}"${EFFORT_FLAG}

if [[ -f "\${LOCAL_OUT}/summary.json" ]]; then
  echo "=== EVAL SUMMARY (${EVAL_SLUG}) ==="
  cat "\${LOCAL_OUT}/summary.json"
fi
EOF
)

HOURLY_USD="$(python3 -c "print(f'{float(${VLLM_RATE}) + float(${CLIENT_RATE}):.2f}')")"
echo "=== HF Jobs Official Eval Plan: ${EVAL_SLUG} ==="
echo "Network group : ${GROUP}"
echo "vLLM server   : 1 x ${VLLM_FLAVOR} (TP=${VLLM_TP}, ~\$${VLLM_RATE}/hr)"
echo "Eval client   : 1 x ${CLIENT_FLAVOR} (~\$${CLIENT_RATE}/hr, total HF ~\$${HOURLY_USD}/hr, timeout ${TIMEOUT})"
echo "Model source  : ${MODEL_SOURCE} (served as '${SERVED_NAME}')"
echo "Splits        : ${SPLITS} (eval=${EVAL_N}, fresh=${FRESH_N}, repeats=${REPEATS} -> ${TOTAL_EPISODES} episodes)"
echo "Parity mode   : judge_eval.sh defaults (no --training_config, full model context, reasoning_effort=${REASONING_EFFORT})"
echo "Concurrency   : ${MAX_WORKERS} workers against 1 ModalSandbox (16 CPU / 16 GB / 16 slots)"
echo "Output Bucket : hf://buckets/${BUCKET}/evals/${EVAL_SLUG}"
echo "Staged code   : ${STAGE_BUNDLE}/code.tar.gz ($(du -sh "${STAGE_BUNDLE}/code.tar.gz" | awk '{print $1}'))"

if [[ "$DRY_RUN" -eq 1 ]]; then
  echo ""
  echo "[dry-run] No HF Jobs submitted and \$0 spent."
  for key in HF_TOKEN MODAL_TOKEN_ID MODAL_TOKEN_SECRET; do
    if [[ -z "${!key:-}" ]]; then
      echo "[dry-run] Note: ${key} is currently empty in .env (required before a real launch)."
    fi
  done
  exit 0
fi

extract_job_id() {
  local raw="$1"
  local id
  id="$(printf '%s\n' "$raw" | awk 'NF{last=$0} END{print last}')"
  [[ "$id" =~ ^[A-Za-z0-9_-]+$ ]] || fail "could not parse HF job ID from output: ${raw}"
  printf '%s' "$id"
}

raw_vllm="$(hf jobs run --detach --quiet \
  --name "sre-eval-${EVAL_SLUG}-vllm" \
  --network-alias vllm \
  "${VLLM_COMMON_ARGS[@]}" \
  "$VLLM_IMAGE" -- "${VLLM_RUN_CMD[@]}")"
VLLM_JOB_ID="$(extract_job_id "$raw_vllm")"
echo "Submitted vLLM job : ${VLLM_JOB_ID}"

raw_eval="$(hf jobs run --detach --quiet \
  --name "sre-eval-${EVAL_SLUG}-client" \
  --network-alias eval \
  --flavor "$CLIENT_FLAVOR" \
  --timeout "$TIMEOUT" \
  --network-group "$GROUP" \
  -e PYTHONUNBUFFERED=1 \
  -e TMPDIR=/tmp \
  -e HALO_DATA_ROOT=/tmp \
  -e "VLLM_JOB_ID=${VLLM_JOB_ID}" \
  --secrets HF_TOKEN \
  --secrets MODAL_TOKEN_ID \
  --secrets MODAL_TOKEN_SECRET \
  -v "${STAGE_BUNDLE}:/repo:ro" \
  "$EVAL_IMAGE" -- bash -lc "$EVAL_SCRIPT")"
EVAL_JOB_ID="$(extract_job_id "$raw_eval")"
SUBMITTED_OK=1

echo "Submitted eval job : ${EVAL_JOB_ID}"
echo ""
echo "Monitor : hf jobs logs ${EVAL_JOB_ID}"
echo "Cancel  : hf jobs cancel ${EVAL_JOB_ID} ${VLLM_JOB_ID}"
