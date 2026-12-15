#!/usr/bin/env bash
# Supervised launcher for a 2x DGX Spark DeepSeek-V4.1 TensorFold pair.
# Designed to run under ~/.config/systemd/user/dsv41-tensorfold.service on the head node.
#
# Adds two safeguards in front of `FOREGROUND=1 PREPARE=0 ./start.sh`:
#   1. After reboot, waits up to 10 minutes for Docker on both head and worker before starting,
#      avoiding burning systemd's StartLimitBurst on transient boot races.
#   2. If the container pair is already running (started manually via ./start.sh), adopts it
#      via `docker wait` instead of exiting 0 and triggering ExecStop (./stop.sh) on the live pair.
#
# Exit code mirrors rank 0:
#   - 0 on graceful stop (./stop.sh / docker stop) -> systemd leaves it stopped.
#   - Non-zero (e.g. 137 memguard kill, 75 broken RoCE pair) -> Restart=on-failure recovers both ranks.
set -euo pipefail

RECIPE="${RECIPE:-$HOME/dsv41/recipe}"
NAME="${CONTAINER_NAME:-dsv41-1017-exl3-tf}"
cd "$RECIPE"

running_here() { [[ "$(docker inspect -f '{{.State.Running}}' "$NAME" 2>/dev/null)" == "true" ]]; }

WORKER=$(sed -n 's/^WORKER=//p' scripts/local.sh | tail -n 1)
[[ -n "$WORKER" ]] || { echo "supervise: WORKER is not set in scripts/local.sh" >&2; exit 1; }

for _ in $(seq 120); do
  if docker info >/dev/null 2>&1; then
    running_here && break
    ssh -o BatchMode=yes -o ConnectTimeout=5 "$WORKER" docker info >/dev/null 2>&1 && break
  fi
  sleep 5
done

if running_here; then
  echo "supervise: adopting the running pair $NAME (rank 0 here)"
  code=$(docker wait "$NAME")
  echo "supervise: rank 0 exited with code $code"
  exit "$code"
fi

exec env FOREGROUND=1 PREPARE=0 ./start.sh
