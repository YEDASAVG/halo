#!/usr/bin/env bash
# Launch sre_fix environmental GRPO on Modal Blackwell (B200:3 default) in a single container.
#
#   bash competition/training/launch_modal.sh <config.yaml> [options] [-- <trainer overrides>]
#
# Examples:
#   bash competition/training/launch_modal.sh competition/training/configs/run_a.yaml --dry-run
#   bash competition/training/launch_modal.sh competition/training/configs/run_a.yaml \
#     --bucket Abhiraj123/halo-sre-runs --run-name run-a-b200 -- \
#     --gradient_accumulation_steps=16 --max_concurrent_rollouts=16 \
#     --max_steps=40 --warmup_steps=4 --save_steps=10 --save_total_limit=2 --save_only_model=true
#
# Stages only allowlisted runtime code (no .env, .git or personal notes), ensures the Modal secret exists
# without ever printing secret values, and runs `modal run --detach competition/training/modal_train.py`.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd -P)"

HELPER_IMAGE="public.ecr.aws/whitecircle/halo:hopper-1.3.0"
DOCKER_CONTEXT="${HALO_DOCKER_CONTEXT:-halo}"

CONFIG=""
GPU_SPEC="B200:3"
VLLM_TP=1
RUN_NAME_OVERRIDE=""
BUCKET=""
VOLUME="halo-sre-runs"
SECRET_NAME="halo-sre-secrets"
TIMEOUT_H=4
TRAIN_N=3000
MODAL_APP="halo-sre-fix"
MODAL_IMAGE="python:3.12-slim"
DETACH=1
DRY_RUN=0
EXTRA_ARGS=()

usage() {
  cat <<'EOF'
Usage:
  bash competition/training/launch_modal.sh <config.yaml> [options] [-- <trainer overrides>]

Options:
  --gpu <TYPE:N>           Modal GPU spec (default: B200:3 -> 1 vLLM + 2 trainer GPUs, FA4)
  --vllm-tp <N>            GPUs assigned to vLLM inside the container (default: 1)
  --run-name <slug>        Output folder slug (default: config filename slug, e.g. run-a)
  --bucket <user/bucket>   Optional HF Storage Bucket backup synced on exit (e.g. Abhiraj123/halo-sre-runs)
  --volume <name>          Modal Volume v2 name for HF cache + checkpoints (default: halo-sre-runs)
  --secret <name>          Modal Secret name synced from .env (default: halo-sre-secrets)
  --timeout-hours <H>      Hard Modal container timeout in hours (default: 4)
  --train-n <N>            Deterministic train tickets generated at start (default: 3000)
  --modal-app <name>       Modal app name for child SRE sandboxes (default: halo-sre-fix)
  --modal-image <image>    Container image for child SRE sandboxes (default: python:3.12-slim)
  --no-detach              Stream logs in foreground instead of `modal run --detach`
  --dry-run                Validate, stage and preview plan without syncing secrets or spending credits
  -h, --help               Show this help
EOF
}

ORIG_ARGS=("$@")
while [[ $# -gt 0 ]]; do
  case "$1" in
    --gpu) GPU_SPEC="${2:?missing value for --gpu}"; shift 2 ;;
    --vllm-tp) VLLM_TP="${2:?missing value for --vllm-tp}"; shift 2 ;;
    --run-name) RUN_NAME_OVERRIDE="${2:?missing value for --run-name}"; shift 2 ;;
    --bucket) BUCKET="${2:?missing value for --bucket}"; shift 2 ;;
    --volume) VOLUME="${2:?missing value for --volume}"; shift 2 ;;
    --secret) SECRET_NAME="${2:?missing value for --secret}"; shift 2 ;;
    --timeout-hours) TIMEOUT_H="${2:?missing value for --timeout-hours}"; shift 2 ;;
    --train-n) TRAIN_N="${2:?missing value for --train-n}"; shift 2 ;;
    --modal-app) MODAL_APP="${2:?missing value for --modal-app}"; shift 2 ;;
    --modal-image) MODAL_IMAGE="${2:?missing value for --modal-image}"; shift 2 ;;
    --no-detach) DETACH=0; shift ;;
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
[[ "$VLLM_TP" =~ ^[1-9][0-9]*$ ]] || fail "--vllm-tp must be a positive integer, got '$VLLM_TP'"
[[ "$TIMEOUT_H" =~ ^[1-9][0-9]*$ ]] || fail "--timeout-hours must be a positive integer, got '$TIMEOUT_H'"
[[ "$TRAIN_N" =~ ^[1-9][0-9]*$ ]] || fail "--train-n must be a positive integer, got '$TRAIN_N'"

ENV_FILE="${HALO_ENV_FILE-${REPO_ROOT}/.env}"

# When modal is absent on the host (e.g. laptop), re-exec inside the Halo Docker image.
if ! command -v modal >/dev/null 2>&1; then
  command -v docker >/dev/null 2>&1 || fail "neither 'modal' nor 'docker' is available on PATH"
  ENV_FILE_ARGS=()
  if [[ -n "$ENV_FILE" && -f "$ENV_FILE" ]]; then
    ENV_FILE_ARGS=(--env-file "$ENV_FILE")
  fi
  exec docker --context "$DOCKER_CONTEXT" run --rm --network host \
    "${ENV_FILE_ARGS[@]}" \
    -v "${REPO_ROOT}:/workspace:ro" -w /workspace \
    "$HELPER_IMAGE" \
    bash competition/training/launch_modal.sh "${ORIG_ARGS[@]}"
fi

cd "$REPO_ROOT"
export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
[[ -f "$CONFIG" ]] || fail "config not found: $CONFIG"
CONFIG_REL="${CONFIG#./}"
RUN_RAW="${RUN_NAME_OVERRIDE:-$(basename "$CONFIG_REL" .yaml)}"
RUN_SLUG="$(printf '%s' "$RUN_RAW" | tr '[:upper:]_' '[:lower:]-' | tr -cd 'a-z0-9-')"
[[ -n "$RUN_SLUG" ]] || fail "invalid run slug derived from '$RUN_RAW'"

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

# Validate GPU spec and compute layout via modal_config.
read -r GPU_TYPE GPU_COUNT ATTN_IMPL < <(
  python3 - "$GPU_SPEC" <<'PY'
import sys
from competition.training.modal_config import default_attn_for_gpu, parse_gpu_spec
gtype, count = parse_gpu_spec(sys.argv[1])
print(gtype, count, default_attn_for_gpu(gtype))
PY
)
TRAINER_GPUS=$((GPU_COUNT - VLLM_TP))
((TRAINER_GPUS >= 1)) || fail "--vllm-tp=${VLLM_TP} leaves no trainer GPUs in ${GPU_SPEC}"

MODEL="$(sed -n 's/^model_name_or_path: *\([^ #]*\).*/\1/p' "$CONFIG_REL")"
[[ -n "$MODEL" ]] || fail "could not read model_name_or_path from $CONFIG_REL"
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

# Stage allowlisted runtime code outside the repo and validate rendered Modal YAML locally.
STAGE_ROOT="$(mktemp -d "${TMPDIR:-/tmp}/halo-modal-stage.XXXXXX")"
trap 'rm -rf "$STAGE_ROOT"' EXIT
STAGE_DIR="${STAGE_ROOT}/repo"
BUNDLE_PATH="${STAGE_ROOT}/code.tar.gz"
python3 -m competition.training.hf_config stage --repo-root "$REPO_ROOT" --out "$STAGE_DIR"
tar -czf "$BUNDLE_PATH" -C "$STAGE_DIR" .

RENDER_FLAGS=(
  --base "$CONFIG_REL"
  --out "${STAGE_ROOT}/preview.yaml"
  --run-name "$RUN_SLUG"
  --trainer-gpus "$TRAINER_GPUS"
  --attn-implementation "$ATTN_IMPL"
  --modal-app "$MODAL_APP"
  --modal-image "$MODAL_IMAGE"
  --disable-wandb-if-unset
)
if [[ "$DRY_RUN" -eq 1 ]]; then
  RENDER_FLAGS+=(--allow-placeholders)
fi
python3 -m competition.training.modal_config render "${RENDER_FLAGS[@]}"

case "$GPU_TYPE" in
  B200) GPU_RATE="7.50" ;;
  H200) GPU_RATE="4.54" ;;
  H100) GPU_RATE="3.95" ;;
  *) GPU_RATE="0" ;;
esac
HOURLY_USD="$(python3 -c "print(f'{float(${GPU_RATE}) * ${GPU_COUNT}:.2f}')")"

echo "=== Modal Single-Container Plan: ${RUN_SLUG} ==="
echo "GPU spec      : ${GPU_SPEC} (${VLLM_TP} vLLM + ${TRAINER_GPUS} trainer, ~\$${HOURLY_USD}/hr while running)"
echo "Attention     : ${ATTN_IMPL}"
echo "Timeout       : ${TIMEOUT_H}h"
echo "Modal Volume  : ${VOLUME}:/checkpoints/${RUN_SLUG} (HF cache persisted at /mnt/halo/hf)"
if [[ -n "$BUCKET" ]]; then
  echo "HF Backup     : hf://buckets/${BUCKET}/checkpoints/${RUN_SLUG}"
else
  echo "HF Backup     : disabled"
fi
echo "Modal Sandboxes: ${MODAL_APP} (${MODAL_IMAGE}, $((TRAINER_GPUS * 4)) actors)"
echo "Staged code   : ${BUNDLE_PATH} ($(du -sh "$BUNDLE_PATH" | awk '{print $1}'))"

if [[ "$DRY_RUN" -eq 1 ]]; then
  echo ""
  echo "[dry-run] No Modal secret updated, no job submitted, and \$0 spent."
  for key in HF_TOKEN MODAL_TOKEN_ID MODAL_TOKEN_SECRET; do
    if [[ -z "${!key:-}" ]]; then
      echo "[dry-run] Note: ${key} is currently empty in .env (required before a real launch)."
    fi
  done
  if [[ "$HAS_WC" -eq 1 && -z "${WHITECIRCLE_API_KEY:-}" ]]; then
    echo "[dry-run] Note: WHITECIRCLE_API_KEY is empty in .env (required for this config)."
  fi
  echo "[dry-run] Rendered Modal config validated cleanly at ${STAGE_ROOT}/preview.yaml."
  exit 0
fi

# Sync Modal Secret from env without ever printing secret values.
SECRET_KV_ARGS=(
  "HF_TOKEN=${HF_TOKEN}"
  "MODAL_TOKEN_ID=${MODAL_TOKEN_ID}"
  "MODAL_TOKEN_SECRET=${MODAL_TOKEN_SECRET}"
)
if [[ -n "${WHITECIRCLE_API_KEY:-}" ]]; then
  SECRET_KV_ARGS+=("WHITECIRCLE_API_KEY=${WHITECIRCLE_API_KEY}")
fi
if [[ -n "${WANDB_API_KEY:-}" ]]; then
  SECRET_KV_ARGS+=("WANDB_API_KEY=${WANDB_API_KEY}")
fi
modal secret create "$SECRET_NAME" --force "${SECRET_KV_ARGS[@]}" >/dev/null
echo "Synced Modal secret '${SECRET_NAME}' (${#SECRET_KV_ARGS[@]} keys)."

EXTRA_ARGS_JSON="$(python3 -c 'import json, sys; print(json.dumps(sys.argv[1:]))' "${EXTRA_ARGS[@]}")"

export MODAL_IMAGE_BUILDER_VERSION="${MODAL_IMAGE_BUILDER_VERSION:-2025.06}"
export HALO_MODAL_GPU="$GPU_SPEC"
export HALO_MODAL_VOLUME="$VOLUME"
export HALO_MODAL_SECRET="$SECRET_NAME"
export HALO_MODAL_TIMEOUT_S="$((TIMEOUT_H * 3600))"

MODAL_RUN_FLAGS=()
SPAWN_FLAG="--no-spawn-only"
if [[ "$DETACH" -eq 1 ]]; then
  MODAL_RUN_FLAGS+=(--detach)
  SPAWN_FLAG="--spawn-only"
fi

modal run "${MODAL_RUN_FLAGS[@]}" competition/training/modal_train.py \
  --bundle-path "$BUNDLE_PATH" \
  --config-relpath "$CONFIG_REL" \
  --run-slug "$RUN_SLUG" \
  --model-id "$MODEL" \
  --vllm-tp "$VLLM_TP" \
  --train-n "$TRAIN_N" \
  --modal-sandbox-app "$MODAL_APP" \
  --modal-sandbox-image "$MODAL_IMAGE" \
  --hf-bucket "$BUCKET" \
  --extra-args-json "$EXTRA_ARGS_JSON" \
  "$SPAWN_FLAG"
