#!/usr/bin/env bash
# Reclaim ~2.125 GiB of unified GB10 LPDDR5X RAM reserved by kdump-tools (crashkernel=1G-:2048M)
# on NVIDIA DGX Spark nodes — live at runtime (zero reboot required) and persisted in GRUB.
#
# By default runs in --dry-run mode. Pass --apply to unload kdump, write 0 to
# /sys/kernel/kexec_crash_size (immediately freeing the reserved ~2.125 GiB back into MemTotal /
# MemAvailable), and set crashkernel=1G-:0M in /etc/default/grub.d/kdump-tools.cfg.
#
# Usage:
#   ./scripts/reclaim_kdump_ram.sh                           # dry-run on this Spark
#   ./scripts/reclaim_kdump_ram.sh --worker user@10.10.0.1   # dry-run on head + worker Spark
#   ./scripts/reclaim_kdump_ram.sh --worker user@10.10.0.1 --apply

set -euo pipefail

APPLY=0
WORKER_HOST=""
CRASH_SIZE_PATH="${CRASH_SIZE_PATH:-/sys/kernel/kexec_crash_size}"
KDUMP_GRUB_CFG="${KDUMP_GRUB_CFG:-/etc/default/grub.d/kdump-tools.cfg}"
NO_SUDO="${NO_SUDO:-0}"

usage() {
  cat <<'EOF'
Usage: reclaim_kdump_ram.sh [options]

Options:
  --apply               Reclaim live crashkernel RAM and persist crashkernel=1G-:0M in GRUB
  --dry-run             Inspect crashkernel reservation without changing system state (default)
  --worker USER@HOST    Also run on the worker Spark over SSH
  -h, --help            Show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --apply) APPLY=1; shift ;;
    --dry-run) APPLY=0; shift ;;
    --worker) WORKER_HOST="${2:?--worker requires USER@HOST}"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "[reclaim_kdump_ram] ERROR: unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

run_priv() {
  if (( NO_SUDO == 1 )) || [[ "${EUID:-$(id -u)}" -eq 0 ]]; then
    "$@"
  else
    sudo "$@"
  fi
}

reclaim_local() {
  local mode_label="DRY-RUN"
  (( APPLY == 1 )) && mode_label="APPLY"
  echo "=== [$(hostname)] DGX Spark kdump / crashkernel RAM Check ($mode_label) ==="

  local bytes=0
  if [[ -r "$CRASH_SIZE_PATH" ]]; then
    bytes=$(tr -d '[:space:]' < "$CRASH_SIZE_PATH")
  fi
  [[ "$bytes" =~ ^[0-9]+$ ]] || bytes=0
  local mib=$(( bytes / 1048576 ))
  echo "  kexec_crash_size: ${bytes} bytes (${mib} MiB)"

  local grub_needs_fix=0
  if [[ -f "$KDUMP_GRUB_CFG" ]]; then
    local line
    line=$(grep -E 'crashkernel=' "$KDUMP_GRUB_CFG" || true)
    echo "  $KDUMP_GRUB_CFG: ${line:-<no crashkernel line>}"
    if grep -Eq 'crashkernel=[^" ]*:[1-9][0-9]*M' "$KDUMP_GRUB_CFG"; then
      grub_needs_fix=1
    fi
  fi

  if (( bytes == 0 && grub_needs_fix == 0 )); then
    echo "  [OK] crashkernel reservation is already 0 MiB and GRUB config is clean."
    return 0
  fi

  if (( APPLY == 0 )); then
    (( bytes > 0 )) && echo "  [DRY-RUN] would unload kdump-tools and write 0 to $CRASH_SIZE_PATH (+${mib} MiB live RAM)"
    (( grub_needs_fix == 1 )) && echo "  [DRY-RUN] would set crashkernel=1G-:0M in $KDUMP_GRUB_CFG and run update-grub"
    return 0
  fi

  if (( NO_SUDO == 0 )); then
    command -v kdump-config >/dev/null 2>&1 && run_priv kdump-config unload >/dev/null 2>&1 || true
    command -v systemctl >/dev/null 2>&1 && run_priv systemctl disable --now kdump-tools >/dev/null 2>&1 || true
  fi

  if (( bytes > 0 )) && [[ -e "$CRASH_SIZE_PATH" ]]; then
    echo 0 | run_priv tee "$CRASH_SIZE_PATH" >/dev/null
    local after_bytes
    after_bytes=$(tr -d '[:space:]' < "$CRASH_SIZE_PATH")
    echo "  [RECLAIMED] kexec_crash_size ${bytes} -> ${after_bytes} bytes (+${mib} MiB live unified RAM)"
  fi

  if (( grub_needs_fix == 1 )) && [[ -f "$KDUMP_GRUB_CFG" ]]; then
    run_priv sed -i.bak -E 's/crashkernel=([^" ]*):[1-9][0-9]*M/crashkernel=\1:0M/g' "$KDUMP_GRUB_CFG"
    run_priv rm -f "${KDUMP_GRUB_CFG}.bak"
    echo "  [PERSISTED] updated $KDUMP_GRUB_CFG -> crashkernel=*:0M"
    if (( NO_SUDO == 0 )) && command -v update-grub >/dev/null 2>&1; then
      run_priv update-grub >/dev/null
      echo "  [GRUB] update-grub completed"
    fi
  fi

  command -v free >/dev/null 2>&1 && free -h || true
}

reclaim_local

if [[ -n "$WORKER_HOST" ]]; then
  remote_arg="--dry-run"
  (( APPLY == 1 )) && remote_arg="--apply"
  ssh -o ConnectTimeout=10 "$WORKER_HOST" "bash -s -- $remote_arg" < "${BASH_SOURCE[0]}"
fi
