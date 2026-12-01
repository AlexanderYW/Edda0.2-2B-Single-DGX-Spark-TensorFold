#!/usr/bin/env bash
# Stop the Edda v0.2 TensorFold server container and save its logs.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
source ./scripts/config.sh

if ! docker ps -a --format '{{.Names}}' | grep -qx "$CONTAINER_NAME"; then
  log "$CONTAINER_NAME is not running."
  exit 0
fi

mkdir -p "$LOG_DIR"
log_file="$LOG_DIR/$(date +%Y%m%d-%H%M%S).log"
if [[ "$(docker inspect -f '{{.State.Running}}' "$CONTAINER_NAME" 2>/dev/null)" == true ]]; then
  log "Stopping $CONTAINER_NAME..."
  docker stop -t 15 "$CONTAINER_NAME" >/dev/null || true
fi
docker logs "$CONTAINER_NAME" > "$log_file" 2>&1 || true
docker rm -f "$CONTAINER_NAME" >/dev/null || true
log "Stopped $CONTAINER_NAME (logs saved to $log_file)"
