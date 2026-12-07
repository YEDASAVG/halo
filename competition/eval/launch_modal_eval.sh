#!/usr/bin/env bash
# Launch single-container sre_fix evaluation on Modal B200:1 (reuses cached training image & Modal Volume).
#
#   bash competition/eval/launch_modal_eval.sh --name <slug> --model <hf-id-or-/mnt/halo/checkpoints/...> [options]
#
# Examples:
#   bash competition/eval/launch_modal_eval.sh --name base --model unsloth/gpt-oss-20b-BF16 --dry-run
#   bash competition/eval/launch_modal_eval.sh --name run-a --model /mnt/halo/checkpoints/run-a-b200/checkpoint-40
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd -P)"

HELPER_IMAGE="public.ecr.aws/whitecircle/halo:hopper-1.3.0"
DOCKER_CONTEXT="${HALO_DOCKER_CONTEXT:-halo}"

EVAL_NAME=""
MODEL_SOURCE=""
SERVED_NAME=""
GPU_SPEC="B200:1"
VOLUME="halo-sre-runs"
SECRET_NAME="halo-sre-secrets"
SPLITS="eval fresh"
EVAL_N=300
FRESH_N=300
REPEATS=3
SAMPLING_SEED=42
REASONING_EFFORT="low"
MAX_WORKERS=24
MODAL_APP="halo-sre-fix"
MODAL_IMAGE="python:3.12-slim"
TIMEOUT_H=4
OVERWRITE=0
DETACH=1
DRY_RUN=0

usage() {
  cat <<'EOF'
Usage:
  bash competition/eval/launch_modal_eval.sh --name <slug> --model <id-or-volume-path> [options]

Options:
  --name <slug>            Output folder slug under halo-sre-runs:/evals/<slug> (required)
  --model <src>            HF model ID or /mnt/halo/checkpoints/... path (required)
  --served-name <name>     Served model label recorded in summary.json (default: --name)
  --gpu <B200:N>           Modal Blackwell GPU spec (default: B200:1, $6.25/hr, 0s image cache hit)
  --splits "<s1 s2>"       Space-separated splits: eval and/or fresh (default: "eval fresh")
  --eval-n <N>             Tickets in eval split (default: 300)
  --fresh-n <N>            Tickets in fresh split (default: 300)
  --repeats <R>            Sampling repeats per split (default: 3)
  --sampling-seed <S>      Base sampling seed (default: 42)
  --reasoning-effort <L>   Reasoning effort (default: low; pass none to omit)
  --max-workers <W>        Concurrent eval episodes (default: 24)
  --volume <name>          Modal Volume name (default: halo-sre-runs)
  --secret <name>          Modal Secret name (default: halo-sre-secrets)
  --timeout-hours <H>      Container timeout in whole hours (default: 4)
  --overwrite              Replace existing /evals/<slug> output on volume if present
  --no-detach              Wait and stream logs in foreground
  --dry-run                Validate and print plan without touching Modal ($0 spent)
  -h, --help               Show this help
EOF
}

ORIG_ARGS=("$@")
while [[ $# -gt 0 ]]; do
  case "$1" in
    --name) EVAL_NAME="${2:?missing value for --name}"; shift 2 ;;
    --model) MODEL_SOURCE="${2:?missing value for --model}"; shift 2 ;;
    --served-name) SERVED_NAME="${2:?missing value for --served-name}"; shift 2 ;;
    --gpu) GPU_SPEC="${2:?missing value for --gpu}"; shift 2 ;;
    --splits) SPLITS="${2:?missing value for --splits}"; shift 2 ;;
    --eval-n) EVAL_N="${2:?missing value for --eval-n}"; shift 2 ;;
    --fresh-n) FRESH_N="${2:?missing value for --fresh-n}"; shift 2 ;;
    --repeats) REPEATS="${2:?missing value for --repeats}"; shift 2 ;;
    --sampling-seed) SAMPLING_SEED="${2:?missing value for --sampling-seed}"; shift 2 ;;
    --reasoning-effort) REASONING_EFFORT="${2:?missing value for --reasoning-effort}"; shift 2 ;;
    --max-workers) MAX_WORKERS="${2:?missing value for --max-workers}"; shift 2 ;;
    --volume) VOLUME="${2:?missing value for --volume}"; shift 2 ;;
    --secret) SECRET_NAME="${2:?missing value for --secret}"; shift 2 ;;
    --timeout-hours) TIMEOUT_H="${2:?missing value for --timeout-hours}"; shift 2 ;;
    --overwrite) OVERWRITE=1; shift ;;
    --no-detach) DETACH=0; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "error: unknown option '$1'" >&2; exit 2 ;;
  esac
done

fail() { echo "error: $*" >&2; exit 1; }
[[ -n "$EVAL_NAME" ]] || { usage >&2; fail "--name is required"; }
[[ -n "$MODEL_SOURCE" ]] || { usage >&2; fail "--model is required"; }
[[ "$EVAL_N" =~ ^[1-9][0-9]*$ ]] || fail "--eval-n must be a positive integer"
[[ "$FRESH_N" =~ ^[1-9][0-9]*$ ]] || fail "--fresh-n must be a positive integer"
[[ "$REPEATS" =~ ^[1-9][0-9]*$ ]] || fail "--repeats must be a positive integer"
[[ "$MAX_WORKERS" =~ ^[1-9][0-9]*$ ]] || fail "--max-workers must be a positive integer"
[[ "$TIMEOUT_H" =~ ^[1-9][0-9]*$ ]] || fail "--timeout-hours must be a positive whole integer, got '$TIMEOUT_H'"

GPU_SPEC_UPPER="$(printf '%s' "$GPU_SPEC" | tr '[:lower:]' '[:upper:]')"
[[ "$GPU_SPEC_UPPER" =~ ^B200:[1-8]$ ]] || fail "--gpu must be B200:<1..8> (matches cached Blackwell image), got '$GPU_SPEC'"
GPU_COUNT="${GPU_SPEC_UPPER#B200:}"

# Validate split names locally (reject unknown or duplicate splits before staging or spending credits).
read -r -a SPLIT_ARR <<< "$SPLITS"
[[ ${#SPLIT_ARR[@]} -ge 1 ]] || fail "--splits must list at least one split (eval and/or fresh)"
SEEN_EVAL=0
SEEN_FRESH=0
TICKETS_PER_REPEAT=0
for sp in "${SPLIT_ARR[@]}"; do
  case "$sp" in
    eval)
      [[ "$SEEN_EVAL" -eq 0 ]] || fail "duplicate split 'eval' in --splits"
      SEEN_EVAL=1
      TICKETS_PER_REPEAT=$((TICKETS_PER_REPEAT + EVAL_N))
      ;;
    fresh)
      [[ "$SEEN_FRESH" -eq 0 ]] || fail "duplicate split 'fresh' in --splits"
      SEEN_FRESH=1
      TICKETS_PER_REPEAT=$((TICKETS_PER_REPEAT + FRESH_N))
      ;;
    *)
      fail "unknown split '$sp' in --splits (expected 'eval' and/or 'fresh')"
      ;;
  esac
done
TOTAL_EPISODES=$((TICKETS_PER_REPEAT * REPEATS))

ENV_FILE="${HALO_ENV_FILE-${REPO_ROOT}/.env}"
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
    bash competition/eval/launch_modal_eval.sh "${ORIG_ARGS[@]}"
fi

cd "$REPO_ROOT"
export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
EVAL_SLUG="$(printf '%s' "$EVAL_NAME" | tr '[:upper:]_' '[:lower:]-' | tr -cd 'a-z0-9-')"
[[ -n "$EVAL_SLUG" ]] || fail "invalid --name '$EVAL_NAME'"
SERVED_LABEL="${SERVED_NAME:-$EVAL_SLUG}"

if [[ -n "$ENV_FILE" && -f "$ENV_FILE" ]]; then
  while IFS='=' read -r raw_key raw_val || [[ -n "${raw_key:-}" ]]; do
    key="${raw_key#"${raw_key%%[![:space:]]*}"}"
    key="${key#export }"
    key="${key#"${key%%[![:space:]]*}"}"
    [[ -z "$key" || "$key" == \#* ]] && continue
    [[ "$key" =~ ^[A-Za-z_][A-Za-z0-9_]*$ ]] || continue
    val="${raw_val%$'\r'}"
    if [[ "$val" == \"*\" && "$val" == *\" && ${#val} -ge 2 ]]; then
      val="${val:1:${#val}-2}"
    elif [[ "$val" == \'*\' && "$val" == *\' && ${#val} -ge 2 ]]; then
      val="${val:1:${#val}-2}"
    fi
    if [[ -z "${!key:-}" ]]; then
      export "${key}=${val}"
    fi
  done < "$ENV_FILE"
fi

if [[ "$DRY_RUN" -eq 0 ]]; then
  [[ -n "${HF_TOKEN:-}" ]] || fail "HF_TOKEN is empty; fill it in .env"
  if [[ -z "${MODAL_TOKEN_ID:-}" || -z "${MODAL_TOKEN_SECRET:-}" ]] && [[ ! -f "${HOME}/.modal.toml" ]]; then
    fail "Modal credentials missing: set MODAL_TOKEN_ID and MODAL_TOKEN_SECRET in .env or configure ~/.modal.toml"
  fi
fi

STAGE_ROOT="$(mktemp -d "${TMPDIR:-/tmp}/halo-modal-eval-stage.XXXXXX")"
trap 'rm -rf "$STAGE_ROOT"' EXIT
STAGE_DIR="${STAGE_ROOT}/repo"
BUNDLE_PATH="${STAGE_ROOT}/code.tar.gz"
python3 -m competition.training.hf_config stage --repo-root "$REPO_ROOT" --out "$STAGE_DIR"
tar -czf "$BUNDLE_PATH" -C "$STAGE_DIR" .

SPLITS_JSON="$(python3 -c 'import json, sys; print(json.dumps(sys.argv[1:]))' "${SPLIT_ARR[@]}")"
HOURLY_USD="$(python3 -c "print(f'{6.25 * ${GPU_COUNT}:.2f}')")"

echo "=== Modal Eval Plan: ${EVAL_SLUG} ==="
echo "GPU spec      : ${GPU_SPEC_UPPER} (~\$${HOURLY_USD}/hr, reuses cached Blackwell training image)"
echo "Model source  : ${MODEL_SOURCE} (served as '${SERVED_LABEL}')"
echo "Splits        : ${SPLITS} (eval=${EVAL_N}, fresh=${FRESH_N}, repeats=${REPEATS} -> ${TOTAL_EPISODES} episodes)"
echo "Parity mode   : judge_eval.sh defaults (no --training_config, full model context)"
echo "Concurrency   : ${MAX_WORKERS} workers against 1 ModalSandbox (16 CPU / 16 GB / 16 slots)"
echo "Timeout       : ${TIMEOUT_H}h"
echo "Output Volume : ${VOLUME}:/evals/${EVAL_SLUG}"
echo "Staged code   : ${BUNDLE_PATH} ($(du -sh "$BUNDLE_PATH" | awk '{print $1}'))"

if [[ "$DRY_RUN" -eq 1 ]]; then
  echo ""
  echo "[dry-run] No job submitted and \$0 spent."
  exit 0
fi

export MODAL_IMAGE_BUILDER_VERSION="${MODAL_IMAGE_BUILDER_VERSION:-2025.06}"
export HALO_MODAL_EVAL_GPU="$GPU_SPEC_UPPER"
export HALO_MODAL_VOLUME="$VOLUME"
export HALO_MODAL_SECRET="$SECRET_NAME"
export HALO_MODAL_EVAL_TIMEOUT_S="$((TIMEOUT_H * 3600))"

MODAL_RUN_FLAGS=()
SPAWN_FLAG="--no-spawn-only"
if [[ "$DETACH" -eq 1 ]]; then
  MODAL_RUN_FLAGS+=(--detach)
  SPAWN_FLAG="--spawn-only"
fi
OVERWRITE_FLAG="--no-overwrite"
if [[ "$OVERWRITE" -eq 1 ]]; then
  OVERWRITE_FLAG="--overwrite"
fi

modal run "${MODAL_RUN_FLAGS[@]}" competition/eval/modal_eval.py \
  --bundle-path "$BUNDLE_PATH" \
  --eval-slug "$EVAL_SLUG" \
  --model-source "$MODEL_SOURCE" \
  --served-name "$SERVED_LABEL" \
  --splits-json "$SPLITS_JSON" \
  --eval-n "$EVAL_N" \
  --fresh-n "$FRESH_N" \
  --repeats "$REPEATS" \
  --sampling-seed "$SAMPLING_SEED" \
  --reasoning-effort "$REASONING_EFFORT" \
  --max-workers "$MAX_WORKERS" \
  --modal-sandbox-app "$MODAL_APP" \
  --modal-sandbox-image "$MODAL_IMAGE" \
  "$OVERWRITE_FLAG" \
  "$SPAWN_FLAG"
