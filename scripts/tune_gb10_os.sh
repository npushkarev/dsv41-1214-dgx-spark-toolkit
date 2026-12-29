#!/usr/bin/env bash
# apply_gb10_os_tune.sh — Safe, idempotent, zero-reboot OS/UMA/NVMe/ConnectX-7
# tuning script for NVIDIA DGX Spark (GB10) nodes (spark-1 / spark-2).
#
# Usage:
#   apply_gb10_os_tune.sh [--dry-run] [--maintenance-window] [--stage-boot]
#
# Flags:
#   --dry-run, -n         100% read-only audit; prints planned changes without
#                         modifying any files, sysctls, NIC rings, NVMe, or IRQs.
#   --maintenance-window  Flush page cache and cycle swap (drop_caches + swapoff/swapon)
#                         ONLY if docker confirms dsv41-1017-exl3-tf is NOT running
#                         AND MemAvailable > 100 GiB.
#   --stage-boot          Also run update-initramfs -u -k "$(uname -r)" after staging
#                         /etc/modprobe.d/99-coherent-numa.conf (skipped by default
#                         because nvidia.ko is loaded from rootfs, not initramfs).
#   --help, -h            Show this help message.
#
# Safety guarantees:
#   - NEVER reboots the host.
#   - NEVER modifies ConnectX-7 global pause (ethtool -A) or PFC (mlnx_qos).
#   - Idempotent: safe to re-run repeatedly; skips unchanged files/settings.

set -euo pipefail

export PATH="/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:${PATH:-}"

DRY_RUN=0
MAINTENANCE_WINDOW=0
STAGE_BOOT=0

TARGET_SYSCTL_FILE="/etc/sysctl.d/99-zzz-gb10-uma.conf"
TARGET_MODULES_FILE="/etc/modules-load.d/99-gb10-net.conf"
TARGET_UDEV_NVME_FILE="/etc/udev/rules.d/99-gb10-nvme.rules"
TARGET_MODPROBE_NUMA_FILE="/etc/modprobe.d/99-coherent-numa.conf"
TARGET_GRUB_NVME_FILE="/etc/default/grub.d/99-nvme-perf.cfg"
TARGET_IRQ_HELPER="/usr/local/sbin/gb10-irq-pin.sh"
TARGET_IRQ_UNIT="/etc/systemd/system/gb10-irq-pin.service"

CX7_IFACES=(enp1s0f0np0 enP2p1s0f0np0)
# Keep stock 1024 rings on 20-channel x 2-port MTU=9000 ConnectX-7:
# raising to 4096 allocates ~3.1 GiB/node in mlx5 Striding-RQ page_pool while
# TensorFold TP=2 uses user-space RDMA RoCEv2 verbs (bypassing netdev rings).
CX7_TARGET_RING=1024
IRQ_TARGET_CPUS="0-4,10-14"
MAINT_CONTAINER="dsv41-1017-exl3-tf"
MAINT_MIN_MEM_AVAIL_KB=$((100 * 1024 * 1024)) # 100 GiB in KiB = 104857600

usage() {
  cat <<'EOF'
Usage:
  apply_gb10_os_tune.sh [--dry-run] [--maintenance-window] [--stage-boot]

Flags:
  --dry-run, -n         100% read-only audit; prints planned changes without
                        modifying any files, sysctls, NIC rings, NVMe, or IRQs.
  --maintenance-window  Flush page cache and cycle swap (drop_caches + swapoff/swapon)
                        ONLY if docker confirms dsv41-1017-exl3-tf is NOT running
                        AND MemAvailable > 100 GiB.
  --stage-boot          Also run update-initramfs -u -k "$(uname -r)" after staging
                        /etc/modprobe.d/99-coherent-numa.conf (skipped by default
                        because nvidia.ko is loaded from rootfs, not initramfs).
  --help, -h            Show this help message.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run|-n)
      DRY_RUN=1
      shift
      ;;
    --maintenance-window)
      MAINTENANCE_WINDOW=1
      shift
      ;;
    --stage-boot|--update-initramfs)
      STAGE_BOOT=1
      shift
      ;;
    --help|-h)
      usage
      exit 0
      ;;
    *)
      echo "[ERROR] Unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

log_section() {
  printf '\n=== %s ===\n' "$1"
}

log_info() {
  printf '[INFO] %s\n' "$1"
}

log_ok() {
  printf '[OK] %s\n' "$1"
}

log_change() {
  if (( DRY_RUN )); then
    printf '[DRY-RUN] %s\n' "$1"
  else
    printf '[APPLY] %s\n' "$1"
  fi
}

log_warn() {
  printf '[WARN] %s\n' "$1" >&2
}

# Privilege handling:
# - In --dry-run mode, never mutate; use sudo -n only for read-only privileged queries.
# - In live mode, require root or passwordless sudo -n.
SUDO=""
RO_SUDO=""
if (( EUID != 0 )); then
  if command -v sudo >/dev/null 2>&1 && sudo -n true 2>/dev/null; then
    SUDO="sudo -n"
    RO_SUDO="sudo -n"
  elif (( DRY_RUN )); then
    log_warn "Non-root and passwordless sudo unavailable; privileged read-only checks may be limited."
  else
    echo "[ERROR] Root privileges or passwordless sudo (sudo -n) are required to apply changes." >&2
    exit 1
  fi
fi

run_priv() {
  if [[ -n "$SUDO" ]]; then
    $SUDO "$@"
  else
    "$@"
  fi
}

run_ro_priv() {
  if [[ -n "$RO_SUDO" ]]; then
    $RO_SUDO "$@"
  else
    "$@"
  fi
}

# Compare desired content against an existing file without touching disk in --dry-run.
# Returns 0 if file exists with exact content and mode; 1 if creation/update is needed.
file_matches() {
  local path="$1"
  local expected_mode="$2"
  local content="$3"
  local cur_mode

  if [[ ! -f "$path" ]]; then
    return 1
  fi
  if ! printf '%s' "$content" | cmp -s - "$path" 2>/dev/null; then
    return 1
  fi
  cur_mode=$(stat -c '%a' "$path" 2>/dev/null || echo "")
  if [[ "$cur_mode" != "$expected_mode" && "0$cur_mode" != "$expected_mode" ]]; then
    return 1
  fi
  return 0
}

# Atomically write a root-owned file if content or mode differs.
# Sets FILE_CHANGED=1 if changed (or would change in --dry-run), 0 otherwise.
FILE_CHANGED=0
write_file_atomic() {
  local path="$1"
  local mode="$2"
  local content="$3"
  local dir tmp

  FILE_CHANGED=0
  if file_matches "$path" "$mode" "$content"; then
    log_ok "$path already up to date (mode $mode)"
    return 0
  fi

  FILE_CHANGED=1
  if (( DRY_RUN )); then
    if [[ -f "$path" ]]; then
      log_change "Would update $path (mode $mode)"
    else
      log_change "Would create $path (mode $mode)"
    fi
    return 0
  fi

  dir=$(dirname "$path")
  run_priv mkdir -p "$dir"
  tmp=$(run_priv mktemp "${path}.tmp.XXXXXX")
  if ! printf '%s' "$content" | run_priv tee "$tmp" >/dev/null; then
    run_priv rm -f "$tmp"
    echo "[ERROR] Failed writing temp file for $path" >&2
    exit 1
  fi
  run_priv chown root:root "$tmp"
  run_priv chmod "$mode" "$tmp"
  run_priv mv -f "$tmp" "$path"
  log_change "Wrote $path (mode $mode)"
}

# Check whether a kernel module is loaded, built-in, or loadable on the running kernel.
module_available() {
  local mod="$1"
  local krel
  krel=$(uname -r)

  if grep -q "^${mod} " /proc/modules 2>/dev/null; then
    return 0
  fi
  if [[ -r "/lib/modules/${krel}/modules.builtin" ]] && \
     grep -qE "(^|/)${mod}\.ko(\.|$)" "/lib/modules/${krel}/modules.builtin" 2>/dev/null; then
    return 0
  fi
  if command -v modinfo >/dev/null 2>&1 && modinfo "$mod" >/dev/null 2>&1; then
    return 0
  fi
  return 1
}

# Returns 0 if a Linux cpulist string (e.g. "0-19", "18", "0-4,18-19") overlaps CPUs 18..19.
cpulist_overlaps_18_19() {
  local list="${1:-}"
  local part start end
  local IFS=','

  for part in $list; do
    part="${part//[[:space:]]/}"
    [[ -z "$part" ]] && continue
    if [[ "$part" == *-* ]]; then
      start="${part%-*}"
      end="${part#*-}"
    else
      start="$part"
      end="$part"
    fi
    if [[ "$start" =~ ^[0-9]+$ && "$end" =~ ^[0-9]+$ ]]; then
      if (( start <= 19 && end >= 18 )); then
        return 0
      fi
    fi
  done
  return 1
}

# ---------------------------------------------------------------------------
# Phase 1: Sysctl (/etc/sysctl.d/99-zzz-gb10-uma.conf) + BBR/FQ modules
# ---------------------------------------------------------------------------
tune_sysctl() {
  log_section "1. Sysctl UMA/VM/Network Tuning ($TARGET_SYSCTL_FILE)"

  local bbr_ok=0
  local fq_ok=0
  local avail_cc=""
  avail_cc=$(cat /proc/sys/net/ipv4/tcp_available_congestion_control 2>/dev/null || echo "")

  if [[ " $avail_cc " == *" bbr "* ]] || module_available tcp_bbr; then
    bbr_ok=1
  else
    log_warn "tcp_bbr module unavailable on $(uname -r); omitting net.ipv4.tcp_congestion_control=bbr"
  fi

  if module_available sch_fq; then
    fq_ok=1
  else
    log_warn "sch_fq module unavailable on $(uname -r); omitting net.core.default_qdisc=fq"
  fi

  # Ensure tcp_bbr / sch_fq persist across reboots before systemd-sysctl runs
  local mod_content=""
  mod_content+="# GB10 network congestion/qdisc modules (managed by apply_gb10_os_tune.sh)"$'\n'
  if (( fq_ok )); then
    mod_content+="sch_fq"$'\n'
  fi
  if (( bbr_ok )); then
    mod_content+="tcp_bbr"$'\n'
  fi

  if (( fq_ok || bbr_ok )); then
    write_file_atomic "$TARGET_MODULES_FILE" "644" "$mod_content"
  fi

  # Load modules live before sysctl --system so bbr/fq take effect immediately
  if (( fq_ok )) && ! grep -q '^sch_fq ' /proc/modules 2>/dev/null; then
    if (( DRY_RUN )); then
      log_change "Would load kernel module: modprobe sch_fq"
    else
      if run_priv modprobe sch_fq 2>/dev/null; then
        log_change "Loaded kernel module sch_fq"
      else
        log_warn "modprobe sch_fq failed; omitting net.core.default_qdisc=fq"
        fq_ok=0
      fi
    fi
  fi

  if (( bbr_ok )) && [[ " $avail_cc " != *" bbr "* ]]; then
    if (( DRY_RUN )); then
      log_change "Would load kernel module: modprobe tcp_bbr (currently available: ${avail_cc:-unknown})"
    else
      if run_priv modprobe tcp_bbr 2>/dev/null; then
        avail_cc=$(cat /proc/sys/net/ipv4/tcp_available_congestion_control 2>/dev/null || echo "")
        if [[ " $avail_cc " == *" bbr "* ]]; then
          log_change "Loaded kernel module tcp_bbr (available: $avail_cc)"
        else
          log_warn "tcp_bbr loaded but not listed in tcp_available_congestion_control ($avail_cc); omitting bbr"
          bbr_ok=0
        fi
      else
        log_warn "modprobe tcp_bbr failed; omitting net.ipv4.tcp_congestion_control=bbr"
        bbr_ok=0
      fi
    fi
  fi

  local sysctl_content=""
  sysctl_content+="# GB10 OS/UMA/Network tuning (managed by apply_gb10_os_tune.sh)"$'\n'
  sysctl_content+="# Filename 99-zzz-gb10-uma.conf sorts after 99-zz-dsv41-noswap.conf."$'\n'
  sysctl_content+="vm.swappiness = 1"$'\n'
  sysctl_content+="vm.vfs_cache_pressure = 200"$'\n'
  sysctl_content+="vm.min_free_kbytes = 65536"$'\n'
  sysctl_content+="vm.watermark_scale_factor = 10"$'\n'
  sysctl_content+="vm.compaction_proactiveness = 0"$'\n'
  sysctl_content+="vm.dirty_background_ratio = 2"$'\n'
  sysctl_content+="vm.dirty_ratio = 5"$'\n'
  sysctl_content+="net.core.rmem_max = 67108864"$'\n'
  sysctl_content+="net.core.wmem_max = 67108864"$'\n'
  sysctl_content+="net.core.netdev_max_backlog = 250000"$'\n'
  if (( fq_ok )); then
    sysctl_content+="net.core.default_qdisc = fq"$'\n'
  fi
  if (( bbr_ok )); then
    sysctl_content+="net.ipv4.tcp_congestion_control = bbr"$'\n'
  fi

  write_file_atomic "$TARGET_SYSCTL_FILE" "644" "$sysctl_content"
  local sysctl_file_changed=$FILE_CHANGED

  # Check live values vs desired values
  local -a kv_pairs=(
    "vm.swappiness=1"
    "vm.vfs_cache_pressure=200"
    "vm.min_free_kbytes=65536"
    "vm.watermark_scale_factor=10"
    "vm.compaction_proactiveness=0"
    "vm.dirty_background_ratio=2"
    "vm.dirty_ratio=5"
    "net.core.rmem_max=67108864"
    "net.core.wmem_max=67108864"
    "net.core.netdev_max_backlog=250000"
  )
  if (( fq_ok )); then
    kv_pairs+=("net.core.default_qdisc=fq")
  fi
  if (( bbr_ok )); then
    kv_pairs+=("net.ipv4.tcp_congestion_control=bbr")
  fi

  local need_sysctl_apply=0
  local kv key want cur
  for kv in "${kv_pairs[@]}"; do
    key="${kv%%=*}"
    want="${kv#*=}"
    cur=$(sysctl -n "$key" 2>/dev/null || echo "UNAVAILABLE")
    if [[ "$cur" != "$want" ]]; then
      need_sysctl_apply=1
      if (( DRY_RUN )); then
        log_change "sysctl $key: $cur -> $want"
      fi
    fi
  done

  if (( sysctl_file_changed || need_sysctl_apply )); then
    if (( DRY_RUN )); then
      log_change "Would run: sysctl --system"
    else
      log_change "Running: sysctl --system"
      run_priv sysctl --system >/dev/null
      # Verify post-apply live values
      local mismatch=0
      for kv in "${kv_pairs[@]}"; do
        key="${kv%%=*}"
        want="${kv#*=}"
        cur=$(sysctl -n "$key" 2>/dev/null || echo "UNAVAILABLE")
        if [[ "$cur" != "$want" ]]; then
          log_warn "Post-apply sysctl mismatch: $key=$cur (expected $want)"
          mismatch=1
        fi
      done
      if (( mismatch == 0 )); then
        log_ok "All ${#kv_pairs[@]} sysctl parameters verified active"
      fi
    fi
  else
    log_ok "All ${#kv_pairs[@]} live sysctl parameters already match target values"
  fi
}

# ---------------------------------------------------------------------------
# Phase 2: NVMe Latency (Interrupt Coalescing + queue/{rq_affinity,iostats} + udev)
# ---------------------------------------------------------------------------
tune_nvme() {
  log_section "2. NVMe Latency Tuning & udev Persistence"

  local nvme_bin=""
  nvme_bin=$(command -v nvme 2>/dev/null || true)

  # 2a. NVMe interrupt coalescing (Feature 0x08) on /dev/nvme0
  local ctrl="/dev/nvme0"
  local model=""
  if [[ -r /sys/class/nvme/nvme0/model ]]; then
    model=$(tr -s ' ' < /sys/class/nvme/nvme0/model | sed 's/^ //; s/ $//')
  elif [[ -r /sys/block/nvme0n1/device/model ]]; then
    model=$(tr -s ' ' < /sys/block/nvme0n1/device/model | sed 's/^ //; s/ $//')
  fi
  log_info "NVMe0 model: ${model:-unknown}"

  local is_samsung=0
  if [[ "${model^^}" == *SAMSUNG* ]]; then
    is_samsung=1
  fi

  if [[ -e "$ctrl" && -n "$nvme_bin" ]]; then
    local feat_out="" raw_hex="" raw_int=-1 time_str="" thr_str=""
    if feat_out=$(run_ro_priv "$nvme_bin" get-feature "$ctrl" -f 0x08 -H 2>&1); then
      raw_hex=$(printf '%s\n' "$feat_out" | sed -nE 's/.*Current value:[[:space:]]*(0x)?([0-9a-fA-F]+).*/\2/p' | head -n 1)
      time_str=$(printf '%s\n' "$feat_out" | sed -nE 's/.*Aggregation Time[[:space:]]*\(TIME\):[[:space:]]*(.*)/\1/p' | head -n 1)
      thr_str=$(printf '%s\n' "$feat_out" | sed -nE 's/.*Aggregation Threshold[[:space:]]*\(THR\):[[:space:]]*(.*)/\1/p' | head -n 1)
      if [[ -n "$raw_hex" ]]; then
        raw_int=$((16#$raw_hex))
      fi
      log_info "NVMe0 feature 0x08 (Interrupt Coalescing): raw=0x${raw_hex:-unknown}, TIME=${time_str:-na}, THR=${thr_str:-na}"
    else
      log_warn "Could not read $ctrl feature 0x08: $feat_out"
    fi

    if (( raw_int > 0 )); then
      if (( DRY_RUN )); then
        log_change "Would disable NVMe interrupt coalescing: $nvme_bin set-feature $ctrl -f 0x08 -v 0"
      else
        run_priv "$nvme_bin" set-feature "$ctrl" -f 0x08 -v 0
        log_change "Disabled NVMe interrupt coalescing on $ctrl (-f 0x08 -v 0)"
      fi
    elif (( raw_int == 0 )); then
      log_ok "$ctrl interrupt coalescing (feature 0x08) already disabled (0x00000000)"
    elif (( is_samsung )); then
      if (( DRY_RUN )); then
        log_change "Samsung NVMe detected (feature unreadable); would run: $nvme_bin set-feature $ctrl -f 0x08 -v 0"
      else
        run_priv "$nvme_bin" set-feature "$ctrl" -f 0x08 -v 0
        log_change "Applied $nvme_bin set-feature $ctrl -f 0x08 -v 0 (Samsung NVMe)"
      fi
    fi
  elif [[ ! -e "$ctrl" ]]; then
    log_warn "$ctrl not found; skipping NVMe feature 0x08 check"
  else
    log_warn "nvme CLI not found; skipping NVMe feature 0x08 tuning"
  fi

  # 2b. Persistent udev rule (/etc/udev/rules.d/99-gb10-nvme.rules)
  local nvme_udev_bin="${nvme_bin:-/usr/sbin/nvme}"
  local udev_content=""
  udev_content+="# GB10 NVMe low-latency queue & interrupt coalescing rules (managed by apply_gb10_os_tune.sh)"$'\n'
  udev_content+="ACTION==\"add|change\", SUBSYSTEM==\"block\", KERNEL==\"nvme[0-9]*n[0-9]*\", ENV{DEVTYPE}==\"disk\", ATTR{queue/rq_affinity}=\"2\", ATTR{queue/iostats}=\"0\""$'\n'
  udev_content+="ACTION==\"add|change\", SUBSYSTEM==\"nvme\", KERNEL==\"nvme[0-9]*\", ATTR{model}==\"SAMSUNG*\", TEST==\"${nvme_udev_bin}\", RUN+=\"${nvme_udev_bin} set-feature /dev/%k -f 0x08 -v 0\""$'\n'

  write_file_atomic "$TARGET_UDEV_NVME_FILE" "644" "$udev_content"
  if (( FILE_CHANGED )); then
    if (( DRY_RUN )); then
      log_change "Would run: udevadm control --reload-rules"
    else
      run_priv udevadm control --reload-rules
      log_change "Reloaded udev rules"
    fi
  fi

  # 2c. Immediate live write to /sys/block/nvme*n*/queue/{rq_affinity,iostats}
  local found_ns=0 ns_dir ns_name attr want cur
  for ns_dir in /sys/block/nvme*n*; do
    [[ -d "$ns_dir/queue" ]] || continue
    found_ns=1
    ns_name=$(basename "$ns_dir")
    for pair in "rq_affinity=2" "iostats=0"; do
      attr="${pair%%=*}"
      want="${pair#*=}"
      if [[ -r "$ns_dir/queue/$attr" ]]; then
        cur=$(cat "$ns_dir/queue/$attr")
        if [[ "$cur" != "$want" ]]; then
          if (( DRY_RUN )); then
            log_change "Would set /sys/block/${ns_name}/queue/${attr}: ${cur} -> ${want}"
          else
            printf '%s\n' "$want" | run_priv tee "$ns_dir/queue/$attr" >/dev/null
            log_change "Set /sys/block/${ns_name}/queue/${attr}: ${cur} -> ${want}"
          fi
        else
          log_ok "/sys/block/${ns_name}/queue/${attr} already ${want}"
        fi
      fi
    done
  done
  if (( found_ns == 0 )); then
    log_warn "No /sys/block/nvme*n* devices found"
  fi
}

# ---------------------------------------------------------------------------
# Phase 3: Reboot-Persistent Staged Fixes (NEVER reboots!)
# ---------------------------------------------------------------------------
tune_boot_staged() {
  log_section "3. Reboot-Persistent Staged Fixes (Zero-Reboot; Active After Next Reboot)"

  # 3a. NVIDIA CoherentGPUMemoryMode=numa (/etc/modprobe.d/99-coherent-numa.conf)
  local cur_coherent=""
  if [[ -r /proc/driver/nvidia/params ]]; then
    cur_coherent=$(grep -E '^CoherentGPUMemoryMode:' /proc/driver/nvidia/params 2>/dev/null || true)
  fi
  log_info "Current live NVIDIA param: ${cur_coherent:-unavailable}"

  local modprobe_content=""
  modprobe_content+="# GB10 UMA coherent NUMA mode (managed by apply_gb10_os_tune.sh)"$'\n'
  modprobe_content+="# Active after next reboot (nvidia.ko is loaded from rootfs, not initramfs)."$'\n'
  modprobe_content+="options nvidia NVreg_CoherentGPUMemoryMode=numa"$'\n'

  write_file_atomic "$TARGET_MODPROBE_NUMA_FILE" "644" "$modprobe_content"
  local modprobe_changed=$FILE_CHANGED

  if (( STAGE_BOOT )); then
    if command -v update-initramfs >/dev/null 2>&1; then
      local krel
      krel=$(uname -r)
      if (( DRY_RUN )); then
        log_change "Would run (--stage-boot): update-initramfs -u -k ${krel}"
      else
        log_change "Running (--stage-boot): update-initramfs -u -k ${krel}"
        run_priv update-initramfs -u -k "$krel"
      fi
    else
      log_warn "update-initramfs not found; skipping --stage-boot initramfs rebuild"
    fi
  else
    if (( modprobe_changed )); then
      log_info "Skipping update-initramfs (nvidia.ko is loaded from rootfs, not initramfs; pass --stage-boot to rebuild initramfs)."
    else
      log_ok "update-initramfs not needed (pass --stage-boot to force rebuild)"
    fi
  fi

  # 3b. GRUB nvme_core.default_ps_max_latency_us=0 (/etc/default/grub.d/99-nvme-perf.cfg)
  local cur_ps=""
  cur_ps=$(cat /sys/module/nvme_core/parameters/default_ps_max_latency_us 2>/dev/null || echo "unknown")
  log_info "Current live nvme_core.default_ps_max_latency_us=${cur_ps} (0 takes effect after next reboot)"

  local grub_content=""
  grub_content+="# GB10 NVMe disable APST power-state latency (managed by apply_gb10_os_tune.sh)"$'\n'
  grub_content+="# Idempotent guard prevents parameter duplication across update-grub runs."$'\n'
  grub_content+="case \" \${GRUB_CMDLINE_LINUX_DEFAULT:-} \" in"$'\n'
  grub_content+="  *\" nvme_core.default_ps_max_latency_us=0 \"*) ;;"$'\n'
  grub_content+="  *) GRUB_CMDLINE_LINUX_DEFAULT=\"\${GRUB_CMDLINE_LINUX_DEFAULT:+\$GRUB_CMDLINE_LINUX_DEFAULT }nvme_core.default_ps_max_latency_us=0\" ;;"$'\n'
  grub_content+="esac"$'\n'

  write_file_atomic "$TARGET_GRUB_NVME_FILE" "644" "$grub_content"
  local grub_file_changed=$FILE_CHANGED

  local grub_cfg_has_param=0
  if run_ro_priv grep -q 'nvme_core\.default_ps_max_latency_us=0' /boot/grub/grub.cfg 2>/dev/null; then
    grub_cfg_has_param=1
  fi

  if (( grub_file_changed || grub_cfg_has_param == 0 )); then
    if command -v update-grub >/dev/null 2>&1; then
      if (( DRY_RUN )); then
        log_change "Would run: update-grub (grub.cfg currently missing nvme_core.default_ps_max_latency_us=0; grubenv untouched)"
      else
        log_change "Running: update-grub"
        run_priv update-grub
        if run_priv grep -q 'nvme_core\.default_ps_max_latency_us=0' /boot/grub/grub.cfg; then
          log_ok "Verified nvme_core.default_ps_max_latency_us=0 in /boot/grub/grub.cfg"
        else
          log_warn "nvme_core.default_ps_max_latency_us=0 not detected in /boot/grub/grub.cfg after update-grub"
        fi
      fi
    else
      log_warn "update-grub not found; cannot regenerate /boot/grub/grub.cfg"
    fi
  else
    log_ok "/boot/grub/grub.cfg already contains nvme_core.default_ps_max_latency_us=0 (skipping update-grub)"
  fi
}

# ---------------------------------------------------------------------------
# Phase 4: ConnectX-7 Rings (UP 200G only; NO pause/PFC) & mlx5 IRQ Hygiene
# ---------------------------------------------------------------------------
tune_connectx7_and_irqs() {
  log_section "4. ConnectX-7 Ring Sizes (UP 200G Only, Pause/PFC Untouched) & mlx5 IRQ Pinning"

  # 4a. Ring sizes on UP 200G mlx5 interfaces
  if ! command -v ethtool >/dev/null 2>&1; then
    log_warn "ethtool not found; skipping ConnectX-7 ring tuning"
  else
    local iface drv state speed ring_info cur_rx cur_tx max_rx max_tx
    for iface in "${CX7_IFACES[@]}"; do
      if [[ ! -d "/sys/class/net/$iface" ]]; then
        log_info "Interface $iface not present; skipping"
        continue
      fi
      drv=$(basename "$(readlink -f "/sys/class/net/$iface/device/driver" 2>/dev/null || true)" 2>/dev/null || echo "")
      state=$(cat "/sys/class/net/$iface/operstate" 2>/dev/null || echo "unknown")
      speed=$(cat "/sys/class/net/$iface/speed" 2>/dev/null || echo "-1")

      if [[ "$drv" != "mlx5_core" ]]; then
        log_info "Interface $iface driver=$drv (not mlx5_core); skipping"
        continue
      fi
      if [[ "$state" != "up" || "$speed" != "200000" ]]; then
        log_info "Interface $iface state=$state speed=${speed}Mb/s (not UP 200G); skipping"
        continue
      fi

      ring_info=$(ethtool -g "$iface" 2>/dev/null | awk '
        /^Pre-set maximums:/ { section="max"; next }
        /^Current hardware settings:/ { section="cur"; next }
        section=="max" && /^RX:[[:space:]]*[0-9]+/ { max_rx=$2 }
        section=="max" && /^TX:[[:space:]]*[0-9]+/ { max_tx=$2 }
        section=="cur" && /^RX:[[:space:]]*[0-9]+/ { cur_rx=$2 }
        section=="cur" && /^TX:[[:space:]]*[0-9]+/ { cur_tx=$2 }
        END {
          printf "%s %s %s %s\n",
            (cur_rx ? cur_rx : "na"),
            (cur_tx ? cur_tx : "na"),
            (max_rx ? max_rx : "na"),
            (max_tx ? max_tx : "na")
        }
      ')
      read -r cur_rx cur_tx max_rx max_tx <<< "$ring_info"

      if [[ "$cur_rx" == "$CX7_TARGET_RING" && "$cur_tx" == "$CX7_TARGET_RING" ]]; then
        log_ok "$iface (UP 200G) rings already rx=${cur_rx} tx=${cur_tx} (pause/PFC untouched)"
      elif [[ "$max_rx" =~ ^[0-9]+$ && "$max_tx" =~ ^[0-9]+$ ]] && \
           (( CX7_TARGET_RING <= max_rx && CX7_TARGET_RING <= max_tx )); then
        if (( DRY_RUN )); then
          log_change "Would run: ethtool -G $iface rx $CX7_TARGET_RING tx $CX7_TARGET_RING (current rx=${cur_rx} tx=${cur_tx}, max rx=${max_rx} tx=${max_tx}; pause/PFC untouched)"
        else
          run_priv ethtool -G "$iface" rx "$CX7_TARGET_RING" tx "$CX7_TARGET_RING"
          log_change "Set $iface rings: rx ${cur_rx}->${CX7_TARGET_RING}, tx ${cur_tx}->${CX7_TARGET_RING} (pause/PFC untouched)"
        fi
      else
        log_warn "$iface max rings (rx=${max_rx}, tx=${max_tx}) below target ${CX7_TARGET_RING}; skipping"
      fi
    done
  fi

  # 4b. Boot-time systemd helper & unit for mlx5 IRQ pinning
  local helper_content
  helper_content=$(cat <<'EOF_HELPER'
#!/usr/bin/env bash
# gb10-irq-pin.sh — Pin unmanaged mlx5 IRQs away from GB10 P-cores 18-19
# onto E-cores 0-4,10-14. Safely ignores EIO/permission errors on kernel-managed IRQs.
set -euo pipefail

TARGET_CPUS="0-4,10-14"

cpulist_overlaps_18_19() {
  local list="${1:-}"
  local part start end
  local IFS=','

  for part in $list; do
    part="${part//[[:space:]]/}"
    [[ -z "$part" ]] && continue
    if [[ "$part" == *-* ]]; then
      start="${part%-*}"
      end="${part#*-}"
    else
      start="$part"
      end="$part"
    fi
    if [[ "$start" =~ ^[0-9]+$ && "$end" =~ ^[0-9]+$ ]]; then
      if (( start <= 19 && end >= 18 )); then
        return 0
      fi
    fi
  done
  return 1
}

pinned=0
already_ok=0
skipped_managed=0

while read -r irq name; do
  [[ "$irq" =~ ^[0-9]+$ ]] || continue
  aff_file="/proc/irq/${irq}/smp_affinity_list"
  eff_file="/proc/irq/${irq}/effective_affinity_list"
  [[ -r "$aff_file" ]] || continue

  cur_smp=$(cat "$aff_file" 2>/dev/null || true)
  cur_eff=$(cat "$eff_file" 2>/dev/null || true)

  if ! cpulist_overlaps_18_19 "$cur_smp" && ! cpulist_overlaps_18_19 "$cur_eff"; then
    already_ok=$((already_ok + 1))
    continue
  fi

  if { printf '%s\n' "$TARGET_CPUS" > "$aff_file"; } 2>/dev/null; then
    pinned=$((pinned + 1))
  else
    # Kernel-managed MSI-X IRQs return EIO ("Input/output error") on write; skip safely.
    skipped_managed=$((skipped_managed + 1))
  fi
done < <(awk '/mlx5/ { gsub(/:/, "", $1); print $1, $NF }' /proc/interrupts)

echo "gb10-irq-pin: target=${TARGET_CPUS} pinned=${pinned} already_ok=${already_ok} skipped_managed=${skipped_managed}"
EOF_HELPER
)
  # Ensure trailing newline
  helper_content+=$'\n'

  local unit_content
  unit_content=$(cat <<EOF_UNIT
[Unit]
Description=Pin unmanaged mlx5 IRQs away from GB10 P-cores 18-19 to E-cores ${IRQ_TARGET_CPUS}
After=network.target network-online.target

[Service]
Type=oneshot
RemainAfterExit=yes
ExecStart=${TARGET_IRQ_HELPER}
TimeoutStartSec=30s

[Install]
WantedBy=multi-user.target
EOF_UNIT
)
  unit_content+=$'\n'

  write_file_atomic "$TARGET_IRQ_HELPER" "755" "$helper_content"
  write_file_atomic "$TARGET_IRQ_UNIT" "644" "$unit_content"
  local unit_changed=$FILE_CHANGED

  local unit_enabled=0
  if command -v systemctl >/dev/null 2>&1 && systemctl is-enabled gb10-irq-pin.service >/dev/null 2>&1; then
    unit_enabled=1
  fi

  if (( unit_changed || unit_enabled == 0 )); then
    if (( DRY_RUN )); then
      log_change "Would run: systemctl daemon-reload && systemctl enable gb10-irq-pin.service"
    else
      run_priv systemctl daemon-reload
      run_priv systemctl enable gb10-irq-pin.service
      log_change "Enabled gb10-irq-pin.service"
    fi
  else
    log_ok "gb10-irq-pin.service already enabled"
  fi

  # 4c. Live IRQ inspection / pinning (100% read-only in --dry-run)
  local total_mlx5=0 candidates=0 pinned=0 already_ok=0 skipped_managed=0
  local irq name aff_file eff_file cur_smp cur_eff err_msg
  while read -r irq name; do
    [[ "$irq" =~ ^[0-9]+$ ]] || continue
    total_mlx5=$((total_mlx5 + 1))
    aff_file="/proc/irq/${irq}/smp_affinity_list"
    eff_file="/proc/irq/${irq}/effective_affinity_list"
    [[ -r "$aff_file" ]] || continue

    cur_smp=$(cat "$aff_file" 2>/dev/null || true)
    cur_eff=$(cat "$eff_file" 2>/dev/null || true)

    if ! cpulist_overlaps_18_19 "$cur_smp" && ! cpulist_overlaps_18_19 "$cur_eff"; then
      already_ok=$((already_ok + 1))
      continue
    fi

    candidates=$((candidates + 1))
    if (( DRY_RUN )); then
      log_change "Would pin IRQ ${irq} (${name}) smp=${cur_smp} eff=${cur_eff} -> ${IRQ_TARGET_CPUS} (EIO/managed safely ignored)"
    else
      if err_msg=$(printf '%s\n' "$IRQ_TARGET_CPUS" | run_priv tee "$aff_file" 2>&1 >/dev/null); then
        pinned=$((pinned + 1))
      else
        skipped_managed=$((skipped_managed + 1))
        log_info "Skipped kernel-managed/non-writable IRQ ${irq} (${name}): ${err_msg}"
      fi
    fi
  done < <(awk '/mlx5/ { gsub(/:/, "", $1); print $1, $NF }' /proc/interrupts)

  if (( DRY_RUN )); then
    log_info "mlx5 IRQ summary: total=${total_mlx5}, overlapping_18_19=${candidates}, already_off_18_19=${already_ok}"
  else
    log_ok "mlx5 IRQ pinning complete: total=${total_mlx5}, pinned=${pinned}, already_off_18_19=${already_ok}, skipped_managed=${skipped_managed}"
  fi
}

# ---------------------------------------------------------------------------
# Phase 5: Optional --maintenance-window (Strictly Gated Swap Flush)
# ---------------------------------------------------------------------------
run_maintenance_window() {
  log_section "5. Maintenance Window Swap/Cache Flush (Strictly Gated)"

  if (( MAINTENANCE_WINDOW == 0 )); then
    log_info "Not requested (pass --maintenance-window during an idle window to drop caches & cycle swap)."
    return 0
  fi

  local docker_ok=0
  local container_running=1
  local ps_out=""

  if ! command -v docker >/dev/null 2>&1; then
    log_warn "[MAINT-GUARD] docker CLI not found; refusing to run maintenance flush."
    return 0
  fi

  if ps_out=$(docker ps --format '{{.Names}}' 2>/dev/null); then
    docker_ok=1
  elif ps_out=$(run_ro_priv docker ps --format '{{.Names}}' 2>/dev/null); then
    docker_ok=1
  fi

  if (( docker_ok == 0 )); then
    log_warn "[MAINT-GUARD] Unable to query 'docker ps'; refusing to run maintenance flush."
    return 0
  fi

  if printf '%s\n' "$ps_out" | grep -qx "$MAINT_CONTAINER"; then
    container_running=1
  else
    container_running=0
  fi

  local mem_avail_kb=0 swap_total_kb=0 swap_free_kb=0 swap_used_kb=0
  mem_avail_kb=$(awk '/^MemAvailable:/ { print $2 }' /proc/meminfo 2>/dev/null || echo 0)
  swap_total_kb=$(awk '/^SwapTotal:/ { print $2 }' /proc/meminfo 2>/dev/null || echo 0)
  swap_free_kb=$(awk '/^SwapFree:/ { print $2 }' /proc/meminfo 2>/dev/null || echo 0)
  swap_used_kb=$((swap_total_kb - swap_free_kb))

  local mem_avail_gib swap_used_mib
  mem_avail_gib=$(awk -v kb="$mem_avail_kb" 'BEGIN { printf "%.2f", kb / 1048576 }')
  swap_used_mib=$(awk -v kb="$swap_used_kb" 'BEGIN { printf "%.1f", kb / 1024 }')

  log_info "Gate check: ${MAINT_CONTAINER}_running=${container_running} (need 0), MemAvailable=${mem_avail_gib} GiB (need > 100.00 GiB), SwapUsed=${swap_used_mib} MiB"

  if (( container_running != 0 )) || (( mem_avail_kb <= MAINT_MIN_MEM_AVAIL_KB )); then
    log_warn "[MAINT-GUARD] BLOCKED: safety conditions NOT met (require ${MAINT_CONTAINER} stopped AND MemAvailable > 100 GiB). Skipping drop_caches and swapoff/swapon."
    return 0
  fi

  if (( DRY_RUN )); then
    log_change "Would execute maintenance flush: sync && echo 3 > /proc/sys/vm/drop_caches && swapoff -a && swapon -a"
  else
    log_change "Executing maintenance flush: sync && echo 3 > /proc/sys/vm/drop_caches && swapoff -a && swapon -a"
    run_priv sync
    printf '3\n' | run_priv tee /proc/sys/vm/drop_caches >/dev/null
    run_priv swapoff -a
    run_priv swapon -a
    local post_swap_total post_swap_free post_swap_used_mib
    post_swap_total=$(awk '/^SwapTotal:/ { print $2 }' /proc/meminfo 2>/dev/null || echo 0)
    post_swap_free=$(awk '/^SwapFree:/ { print $2 }' /proc/meminfo 2>/dev/null || echo 0)
    post_swap_used_mib=$(awk -v kb="$((post_swap_total - post_swap_free))" 'BEGIN { printf "%.1f", kb / 1024 }')
    log_ok "Maintenance flush complete (SwapUsed now ${post_swap_used_mib} MiB)"
  fi
}

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
main() {
  local mode_label="LIVE-APPLY"
  if (( DRY_RUN )); then
    mode_label="DRY-RUN (100% READ-ONLY)"
  fi
  printf 'GB10 OS/UMA/NVMe/ConnectX-7 Tuning [%s] host=%s kernel=%s\n' \
    "$mode_label" "$(hostname)" "$(uname -r)"

  tune_sysctl
  tune_nvme
  tune_boot_staged
  tune_connectx7_and_irqs
  run_maintenance_window

  printf '\nDone [%s] on %s (zero-reboot; no reboot performed).\n' "$mode_label" "$(hostname)"
}

main "$@"
