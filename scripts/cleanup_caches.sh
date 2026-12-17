#!/usr/bin/env bash
# Safe disk & Docker cache cleaner for 2x NVIDIA DGX Spark running TensorFold DeepSeek-V4.1-Flash.
#
# By default runs in --dry-run mode (prints what would be freed without deleting anything).
# Pass --apply to actually delete inactive /prepared/<old-hash> directories, legacy 1017 caches,
# and superseded tensorfold-dsv41:* Docker tags while keeping the active serving build & newest cache untouched.
#
# Usage:
#   ./scripts/cleanup_caches.sh                           # dry-run on this Spark
#   ./scripts/cleanup_caches.sh --worker user@10.10.0.1   # dry-run on head + worker Spark
#   ./scripts/cleanup_caches.sh --worker user@10.10.0.1 --apply

set -euo pipefail

APPLY=0
WORKER_HOST=""
CACHE_ROOT="${CACHE_ROOT:-$HOME/.cache/dsv41-tensorfold}"
CONTAINER_NAME="${CONTAINER_NAME:-dsv41-1017-exl3-tf}"
KEEP_IMAGES=2

usage() {
  cat <<'EOF'
Usage: cleanup_caches.sh [options]

Options:
  --apply                 Execute deletions (default: --dry-run)
  --dry-run               Report reclaimable paths without deleting (default)
  --worker USER@HOST      Also run the same cleanup on the worker Spark over SSH
  --cache-root DIR        Override TensorFold cache root (default: ~/.cache/dsv41-tensorfold)
  --container NAME        Serving container name (default: dsv41-1017-exl3-tf)
  --keep-images N         Number of newest tensorfold-dsv41:* tags to retain (default: 2)
  -h, --help              Show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --apply) APPLY=1; shift ;;
    --dry-run) APPLY=0; shift ;;
    --worker) WORKER_HOST="${2:?--worker requires USER@HOST}"; shift 2 ;;
    --cache-root) CACHE_ROOT="${2:?--cache-root requires DIR}"; shift 2 ;;
    --container) CONTAINER_NAME="${2:?--container requires NAME}"; shift 2 ;;
    --keep-images) KEEP_IMAGES="${2:?--keep-images requires N}"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "[cleanup_caches] ERROR: unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

[[ "$KEEP_IMAGES" =~ ^[0-9]+$ ]] && (( KEEP_IMAGES >= 1 )) || {
  echo "[cleanup_caches] ERROR: --keep-images must be an integer >= 1" >&2
  exit 2
}

clean_local_node() {
  local mode_label="DRY-RUN"
  (( APPLY == 1 )) && mode_label="APPLY"
  echo "=== [$(hostname)] TensorFold Cache Cleanup ($mode_label, cache=$CACHE_ROOT) ==="
  df -h "$CACHE_ROOT" 2>/dev/null || df -h / 2>/dev/null || true

  local helper_img=""
  if command -v docker >/dev/null 2>&1 && docker info >/dev/null 2>&1; then
    helper_img=$(docker images --format '{{.Repository}}:{{.Tag}}' 'tensorfold-dsv41:*' 2>/dev/null | head -n 1 || true)
  fi

  remove_dir() {
    local target="$1"
    local reason="$2"
    [[ -e "$target" ]] || return 0
    local sz
    sz=$(du -sh "$target" 2>/dev/null | awk '{print $1}' || echo "?")
    if (( APPLY == 0 )); then
      echo "  [DRY-RUN] would remove $sz  $target  ($reason)"
    else
      echo "  [REMOVE]  $sz  $target  ($reason)"
      if ! rm -rf "$target" 2>/dev/null; then
        if [[ -n "$helper_img" ]]; then
          docker run --rm --network none -v "$(dirname "$target"):/parent" "$helper_img" rm -rf "/parent/$(basename "$target")"
        else
          echo "  [WARN] permission denied removing $target (re-run with sudo or active docker)" >&2
        fi
      fi
    fi
  }

  # 1. Detect active /prepared/<hash> from running container log (if running), plus always protect the newest hash per prepared-* dir
  local active_hash=""
  if command -v docker >/dev/null 2>&1 && docker ps --format '{{.Names}}' 2>/dev/null | grep -qx "$CONTAINER_NAME"; then
    active_hash=$(docker logs "$CONTAINER_NAME" 2>&1 | sed -n 's|.*prepared /prepared/\([0-9a-f]\{32,64\}\)/rank.*|\1|p' | tail -n 1 || true)
    [[ -n "$active_hash" ]] && echo "  Active container /prepared hash: $active_hash"
  fi

  if [[ -d "$CACHE_ROOT" ]]; then
    local pdir
    for pdir in "$CACHE_ROOT"/prepared-*; do
      [[ -d "$pdir" ]] || continue
      local newest_sub=""
      newest_sub=$(ls -1dt "$pdir"/* 2>/dev/null | head -n 1 || true)
      local sub
      for sub in "$pdir"/*; do
        [[ -d "$sub" ]] || continue
        local base
        base=$(basename "$sub")
        if [[ -n "$active_hash" && "$base" == "$active_hash" ]]; then
          echo "  [KEEP]    active prepared hash $sub"
          continue
        fi
        if [[ -z "$active_hash" && "$sub" == "$newest_sub" ]]; then
          echo "  [KEEP]    newest prepared hash $sub (container not running)"
          continue
        fi
        remove_dir "$sub" "inactive /prepared build"
      done
    done

    # 2. Legacy 1017 caches (engram-1bae0e10, rank-cache-*, spill)
    local legacy
    for legacy in \
      "$CACHE_ROOT/engram-1bae0e10" \
      "$CACHE_ROOT"/rank-cache-* \
      "${CACHE_ROOT}-spill"; do
      [[ -e "$legacy" ]] || continue
      remove_dir "$legacy" "legacy 1017 / pre-prepared cache"
    done
  fi

  # 3. Superseded tensorfold-dsv41:* Docker tags past --keep-images (never touch running container's image)
  if command -v docker >/dev/null 2>&1 && docker info >/dev/null 2>&1; then
    local running_img=""
    running_img=$(docker inspect -f '{{.Config.Image}}' "$CONTAINER_NAME" 2>/dev/null || true)
    local idx=0
    local tag
    while IFS= read -r tag; do
      [[ -n "$tag" && "$tag" != *"<none>"* ]] || continue
      if [[ "$tag" == "$running_img" ]]; then
        echo "  [KEEP]    running image $tag"
        idx=$((idx + 1))
        continue
      fi
      idx=$((idx + 1))
      if (( idx <= KEEP_IMAGES )); then
        echo "  [KEEP]    recent image ($idx/$KEEP_IMAGES) $tag"
      else
        if (( APPLY == 0 )); then
          echo "  [DRY-RUN] would untag old image $tag"
        else
          echo "  [RMI]     untagging old image $tag"
          docker rmi "$tag" 2>/dev/null || true
        fi
      fi
    done < <(docker images --format '{{.Repository}}:{{.Tag}}' 'tensorfold-dsv41:*' 2>/dev/null || true)
    if (( APPLY == 1 )); then
      docker image prune -f >/dev/null 2>&1 || true
    fi
  fi

  if (( APPLY == 1 )); then
    echo "--- Post-cleanup free space on $(hostname) ---"
    df -h "$CACHE_ROOT" 2>/dev/null || df -h / 2>/dev/null || true
  fi
}

clean_local_node

if [[ -n "$WORKER_HOST" ]]; then
  remote_args=("--cache-root" "$CACHE_ROOT" "--container" "$CONTAINER_NAME" "--keep-images" "$KEEP_IMAGES")
  (( APPLY == 1 )) && remote_args+=("--apply") || remote_args+=("--dry-run")
  ssh -o ConnectTimeout=10 "$WORKER_HOST" "bash -s -- ${remote_args[*]}" < "${BASH_SOURCE[0]}"
fi
