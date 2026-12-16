#!/usr/bin/env bash
# One-command installer for the pre-quantized EXL3 5.0 bpw mul1 drowzeys lambda=3.5
# overlay on a 2x NVIDIA DGX Spark (MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks).
#
# Does NOT require building exllamav3 or downloading a second 199 GiB checkpoint:
# downloads only the 651 MB EXL3 overlay (or uses a local --overlay file), rewrites
# only the 26 L10..35 shards into an isolated *-ablit directory, and hardlinks the rest.
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
GRAFTER="$SCRIPT_DIR/graft_exl3_wo_b.py"

STOCK="${STOCK:-$HOME/models/hf/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw}"
DST=""
OVERLAY=""
OVERLAY_REPO="${OVERLAY_REPO:-zerozik/DeepSeek-V4.1-Flash-1214-EXL3-mul1-wo_b-drowzeys-ablit}"
OVERLAY_REV="${OVERLAY_REV:-0a33e2e95639dbcf6a53883286b0a2954e83579d}"
OVERLAY_FILE="${OVERLAY_FILE:-exl3_wo_b_l10_35_drowzeys.safetensors}"
OVERLAY_CACHE="${OVERLAY_CACHE:-$HOME/.cache/dsv41-ablit-overlay}"
DOCKER_IMAGE="${DOCKER_IMAGE:-}"
WORKER="${WORKER:-}"
WORKER_DST=""
FORCE=0
DRY_RUN=0
CLEAR_PREPARED=0

usage() {
  cat <<'EOF'
Usage: abliteration/install_overlay.sh [options]

Options:
  --stock DIR          Stock EXL3 checkpoint directory (default: ~/models/hf/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw)
  --dst DIR            Output grafted directory (default: <stock>-ablit)
  --overlay FILE       Use a local EXL3 .safetensors overlay instead of downloading from Hugging Face
  --docker-image IMG   Run graft_exl3_wo_b.py inside IMG (auto-detects tensorfold-dsv41:* if host lacks torch/safetensors)
  --worker USER@HOST   Optional worker Spark SSH target to rsync --dst to
  --worker-dst DIR     Destination directory on --worker (default: same path as --dst)
  --clear-prepared     Remove cached ~/.cache/dsv41-tensorfold/prepared-* matching the ablit model name (head + worker)
  --force              Replace an existing --dst directory
  --dry-run            Validate overlay against stock without modifying files
  -h, --help           Show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --stock) STOCK="$2"; shift 2 ;;
    --dst) DST="$2"; shift 2 ;;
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

STOCK="${STOCK%/}"
DST="${DST:-${STOCK}-ablit}"
DST="${DST%/}"
WORKER_DST="${WORKER_DST:-$DST}"

[[ -f "$STOCK/model.safetensors.index.json" ]] || {
  echo "ERROR: Stock checkpoint index not found: $STOCK/model.safetensors.index.json" >&2
  exit 1
}

if [[ -z "$OVERLAY" ]]; then
  mkdir -p "$OVERLAY_CACHE"
  OVERLAY="$OVERLAY_CACHE/$OVERLAY_FILE"
  if [[ ! -f "$OVERLAY" ]]; then
    echo "[1/3] Downloading pre-quantized EXL3 overlay ($OVERLAY_REPO @ ${OVERLAY_REV:0:8})..."
    if command -v hf >/dev/null 2>&1; then
      hf download "$OVERLAY_REPO" "$OVERLAY_FILE" --revision "$OVERLAY_REV" --local-dir "$OVERLAY_CACHE"
    elif command -v huggingface-cli >/dev/null 2>&1; then
      huggingface-cli download "$OVERLAY_REPO" "$OVERLAY_FILE" --revision "$OVERLAY_REV" --local-dir "$OVERLAY_CACHE"
    else
      echo "ERROR: Neither 'hf' nor 'huggingface-cli' found. Install huggingface_hub or pass --overlay /path/to/file.safetensors" >&2
      exit 1
    fi
  else
    echo "[1/3] Using cached EXL3 overlay: $OVERLAY"
  fi
else
  [[ -f "$OVERLAY" ]] || { echo "ERROR: Overlay file not found: $OVERLAY" >&2; exit 1; }
  echo "[1/3] Using local EXL3 overlay: $OVERLAY"
fi

GRAFT_ARGS=()
[[ "$FORCE" == 1 ]] && GRAFT_ARGS+=(--force)
[[ "$DRY_RUN" == 1 ]] && GRAFT_ARGS+=(--dry-run)

echo "[2/3] Grafting 104 EXL3 tensors (26/41 shards) into $DST..."
if [[ -z "$DOCKER_IMAGE" ]] && python3 -c "import torch, safetensors" >/dev/null 2>&1; then
  python3 "$GRAFTER" --src "$STOCK" --overlay "$OVERLAY" --dst "$DST" "${GRAFT_ARGS[@]}"
else
  if [[ -z "$DOCKER_IMAGE" ]]; then
    DOCKER_IMAGE=$(docker images --format '{{.Repository}}:{{.Tag}}' 'tensorfold-dsv41' 2>/dev/null | head -n 1 || true)
  fi
  [[ -n "$DOCKER_IMAGE" ]] || {
    echo "ERROR: Host python3 lacks torch/safetensors and no tensorfold-dsv41 Docker image was found. Pass --docker-image IMG." >&2
    exit 1
  }
  echo "      Running inside existing container image: $DOCKER_IMAGE"
  STOCK_PARENT=$(dirname "$STOCK")
  DST_PARENT=$(dirname "$DST")
  OV_DIR=$(dirname "$(cd "$(dirname "$OVERLAY")" && pwd)/$(basename "$OVERLAY")")
  OV_BASE=$(basename "$OVERLAY")
  STOCK_BASE=$(basename "$STOCK")
  DST_BASE=$(basename "$DST")
  mkdir -p "$DST_PARENT"
  STOCK_PARENT_ABS=$(cd "$STOCK_PARENT" && pwd)
  DST_PARENT_ABS=$(cd "$DST_PARENT" && pwd)
  if [[ "$STOCK_PARENT_ABS" == "$DST_PARENT_ABS" ]]; then
    docker run --rm --network none \
      -v "$GRAFTER:/tmp/graft_exl3_wo_b.py:ro" \
      -v "$STOCK_PARENT_ABS:/mnt/models" \
      -v "$OV_DIR:/mnt/ov:ro" \
      "$DOCKER_IMAGE" \
      python3 /tmp/graft_exl3_wo_b.py \
        --src "/mnt/models/$STOCK_BASE" \
        --overlay "/mnt/ov/$OV_BASE" \
        --dst "/mnt/models/$DST_BASE" \
        "${GRAFT_ARGS[@]}"
  else
    docker run --rm --network none \
      -v "$GRAFTER:/tmp/graft_exl3_wo_b.py:ro" \
      -v "$STOCK_PARENT_ABS:/mnt/stock:ro" \
      -v "$DST_PARENT_ABS:/mnt/dst" \
      -v "$OV_DIR:/mnt/ov:ro" \
      "$DOCKER_IMAGE" \
      python3 /tmp/graft_exl3_wo_b.py \
        --src "/mnt/stock/$STOCK_BASE" \
        --overlay "/mnt/ov/$OV_BASE" \
        --dst "/mnt/dst/$DST_BASE" \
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
  echo "Clearing /prepared caches matching *$MODEL_BASE* (stock cache untouched)..."
  rm -rf "$HOME/.cache/dsv41-tensorfold/prepared-"*"$MODEL_BASE"* 2>/dev/null || true
  if [[ -n "$WORKER" ]]; then
    ssh "$WORKER" "rm -rf \"\$HOME/.cache/dsv41-tensorfold/prepared-\"*$(printf '%q' "$MODEL_BASE")* 2>/dev/null || true"
  fi
fi

cat <<EOF

Done! Add these lines to scripts/local.sh (stock weights remain untouched):

  MODEL_DIR=$DST
  WORKER_MODEL_DIR=$WORKER_DST

Remember to rebuild /prepared on first launch (automatic if the ablit /prepared dir does not exist yet).
EOF
