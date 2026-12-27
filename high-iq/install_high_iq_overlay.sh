#!/usr/bin/env bash
# One-command installer for the High-IQ Selective Bpw EXL3 mul1 overlay
# (head 6->8 bpw, MTP drafter 4->6 bpw, shared_experts 5->6 bpw, attn excl. L10..35 wo_b 5->6 bpw)
# on a 2x NVIDIA DGX Spark (MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks).
#
# Preserves layers.10..35.attn.wo_b (drowzeys lambda=3.5 abliteration) 100% untouched by default.
# Works cleanly on top of EITHER the stock 2.9bpw checkpoint OR the *-ablit checkpoint!
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
GRAFTER="$SCRIPT_DIR/graft_high_iq_overlay.py"

BASE="${BASE:-$HOME/models/hf/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw-ablit}"
DST=""
OVERLAY=""
GROUPS="${GROUPS:-all}"
OVERLAY_REPO="${OVERLAY_REPO:-zerozik/DeepSeek-V4.1-Flash-1214-EXL3-mul1-high-iq-overlay}"
OVERLAY_REV="${OVERLAY_REV:-main}"
OVERLAY_FILE="${OVERLAY_FILE:-exl3_high_iq_dense_head_mtp_k6_k8_mul1.safetensors}"
OVERLAY_CACHE="${OVERLAY_CACHE:-$HOME/.cache/dsv41-high-iq-overlay}"
DOCKER_IMAGE="${DOCKER_IMAGE:-}"
WORKER="${WORKER:-}"
WORKER_DST=""
FORCE=0
DRY_RUN=0
CLEAR_PREPARED=0

usage() {
  cat <<'EOF'
Usage: high-iq/install_high_iq_overlay.sh [options]

Options:
  --base DIR           Base EXL3 checkpoint directory (stock or *-ablit)
  --dst DIR            Output grafted directory (default: <base>-high-iq)
  --groups LIST        Comma-separated subset: all (default, +458 MiB/rank),
                       head,mtp (+134 MiB/rank), head,mtp,shared (+218 MiB/rank)
  --overlay FILE       Use a local EXL3 .safetensors overlay instead of downloading from Hugging Face
  --docker-image IMG   Run graft_high_iq_overlay.py inside IMG (auto-detects tensorfold-dsv41:*)
  --worker USER@HOST   Optional worker Spark SSH target to rsync --dst to
  --worker-dst DIR     Destination directory on --worker (default: same path as --dst)
  --clear-prepared     Remove cached ~/.cache/dsv41-tensorfold/prepared-* matching the output model name
  --force              Replace an existing --dst directory
  --dry-run            Validate overlay against base checkpoint without modifying files
  -h, --help           Show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --base) BASE="$2"; shift 2 ;;
    --dst) DST="$2"; shift 2 ;;
    --groups) GROUPS="$2"; shift 2 ;;
    --overlay) OVERLAY="$2"; shift 2 ;;
    --docker-image) DOCKER_IMAGE="$2"; shift 2 ;;
    --worker) WORKER="$2"; shift 2 ;;
    --worker-dst) WORKER_DST="$2"; shift 2 ;;
    --clear-prepared) CLEAR_PREPARED=1; shift ;;
    --force) FORCE=1; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

BASE="${BASE%/}"
DST="${DST:-${BASE}-high-iq}"
DST="${DST%/}"
WORKER_DST="${WORKER_DST:-$DST}"

[[ -f "$BASE/model.safetensors.index.json" ]] || {
  echo "ERROR: Base checkpoint index not found: $BASE/model.safetensors.index.json" >&2
  exit 1
}

if [[ -z "$OVERLAY" ]]; then
  mkdir -p "$OVERLAY_CACHE"
  OVERLAY="$OVERLAY_CACHE/$OVERLAY_FILE"
  if [[ ! -f "$OVERLAY" ]]; then
    echo "[1/3] Downloading High-IQ EXL3 overlay ($OVERLAY_REPO @ $OVERLAY_REV)..."
    if command -v hf >/dev/null 2>&1; then
      hf download "$OVERLAY_REPO" "$OVERLAY_FILE" --revision "$OVERLAY_REV" --local-dir "$OVERLAY_CACHE"
    elif command -v huggingface-cli >/dev/null 2>&1; then
      huggingface-cli download "$OVERLAY_REPO" "$OVERLAY_FILE" --revision "$OVERLAY_REV" --local-dir "$OVERLAY_CACHE"
    else
      echo "ERROR: Neither 'hf' nor 'huggingface-cli' found. Install huggingface_hub or pass --overlay /path/to/file.safetensors" >&2
      exit 1
    fi
  else
    echo "[1/3] Using cached High-IQ EXL3 overlay: $OVERLAY"
  fi
else
  [[ -f "$OVERLAY" ]] || { echo "ERROR: Overlay file not found: $OVERLAY" >&2; exit 1; }
  echo "[1/3] Using local High-IQ EXL3 overlay: $OVERLAY"
fi

GRAFT_ARGS=(--groups "$GROUPS")
[[ "$FORCE" == 1 ]] && GRAFT_ARGS+=(--force)
[[ "$DRY_RUN" == 1 ]] && GRAFT_ARGS+=(--dry-run)

echo "[2/3] Grafting High-IQ EXL3 overlay (groups=$GROUPS; L10..35 wo_b protected) into $DST..."
if [[ -z "$DOCKER_IMAGE" ]] && python3 -c "import torch, safetensors" >/dev/null 2>&1; then
  python3 "$GRAFTER" --src "$BASE" --overlay "$OVERLAY" --dst "$DST" "${GRAFT_ARGS[@]}"
else
  if [[ -z "$DOCKER_IMAGE" ]]; then
    DOCKER_IMAGE=$(docker images --format '{{.Repository}}:{{.Tag}}' 'tensorfold-dsv41' 2>/dev/null | head -n 1 || true)
  fi
  [[ -n "$DOCKER_IMAGE" ]] || {
    echo "ERROR: Host python3 lacks torch/safetensors and no tensorfold-dsv41 Docker image was found. Pass --docker-image IMG." >&2
    exit 1
  }
  echo "      Running inside existing container image: $DOCKER_IMAGE"
  BASE_PARENT=$(dirname "$BASE")
  DST_PARENT=$(dirname "$DST")
  OV_DIR=$(dirname "$(cd "$(dirname "$OVERLAY")" && pwd)/$(basename "$OVERLAY")")
  OV_BASE=$(basename "$OVERLAY")
  BASE_NAME=$(basename "$BASE")
  DST_NAME=$(basename "$DST")
  mkdir -p "$DST_PARENT"
  BASE_PARENT_ABS=$(cd "$BASE_PARENT" && pwd)
  DST_PARENT_ABS=$(cd "$DST_PARENT" && pwd)
  if [[ "$BASE_PARENT_ABS" == "$DST_PARENT_ABS" ]]; then
    docker run --rm --network none \
      -v "$GRAFTER:/tmp/graft_high_iq_overlay.py:ro" \
      -v "$BASE_PARENT_ABS:/mnt/models" \
      -v "$OV_DIR:/mnt/ov:ro" \
      "$DOCKER_IMAGE" \
      python3 /tmp/graft_high_iq_overlay.py \
        --src "/mnt/models/$BASE_NAME" \
        --overlay "/mnt/ov/$OV_BASE" \
        --dst "/mnt/models/$DST_NAME" \
        "${GRAFT_ARGS[@]}"
  else
    docker run --rm --network none \
      -v "$GRAFTER:/tmp/graft_high_iq_overlay.py:ro" \
      -v "$BASE_PARENT_ABS:/mnt/base:ro" \
      -v "$DST_PARENT_ABS:/mnt/dst" \
      -v "$OV_DIR:/mnt/ov:ro" \
      "$DOCKER_IMAGE" \
      python3 /tmp/graft_high_iq_overlay.py \
        --src "/mnt/base/$BASE_NAME" \
        --overlay "/mnt/ov/$OV_BASE" \
        --dst "/mnt/dst/$DST_NAME" \
        "${GRAFT_ARGS[@]}"
  fi
fi

if [[ "$DRY_RUN" == 1 ]]; then
  echo "Dry-run completed cleanly."
  exit 0
fi

if [[ -n "$WORKER" ]]; then
  echo "[3/3] Syncing grafted checkpoint to $WORKER:$WORKER_DST..."
  ssh "$WORKER" "mkdir -p $(printf '%q' "$WORKER_DST")"
  rsync -aH --info=progress2 --delete "$DST/" "$WORKER:$WORKER_DST/"
else
  echo "[3/3] Skipping worker rsync (pass --worker user@ip to sync automatically)."
fi

if [[ "$CLEAR_PREPARED" == 1 ]]; then
  MODEL_BASE=$(basename "$DST")
  echo "Clearing /prepared caches matching *$MODEL_BASE* (base cache untouched)..."
  rm -rf "$HOME/.cache/dsv41-tensorfold/prepared-"*"$MODEL_BASE"* 2>/dev/null || true
  if [[ -n "$WORKER" ]]; then
    ssh "$WORKER" "rm -rf \"\$HOME/.cache/dsv41-tensorfold/prepared-\"*$(printf '%q' "$MODEL_BASE")* 2>/dev/null || true"
  fi
fi

cat <<EOF

Done! Point MODEL_DIR and WORKER_MODEL_DIR in scripts/local.sh to:

  MODEL_DIR=$DST
  WORKER_MODEL_DIR=$WORKER_DST

Base checkpoint weights remain untouched; /prepared will rebuild automatically on first boot.
EOF
