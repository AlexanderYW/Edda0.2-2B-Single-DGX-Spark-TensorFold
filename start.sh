#!/usr/bin/env bash
# Serve Edda v0.2 (Danish Foundation Models ASR) with TensorFold's native Zig/CUDA Whisper engine on one DGX Spark:
# runs scripts/prepare.sh when the image or checkpoint is not ready, launches tensorfold-native serve on port 8891,
# waits until /health answers, and runs a smoke transcription test. Stop it with ./stop.sh.
#
# Usage: ./start.sh [restart] [extra tensorfold-native serve args]
#   ./start.sh                                 # default: large (danish-foundation-models/edda-v0.2-large), 5 beams
#   MODEL_SIZE=turbo ./start.sh restart        # fast 809M 4-layer decoder (danish-foundation-models/edda-v0.2)
#   MODEL_SIZE=duo ./start.sh restart          # 2.35B large+turbo ensemble (danish-foundation-models/edda-v0.2-duo)
#   BEAMS=1 ./start.sh restart                 # greedy decoding (fastest latency)
#   DRY_RUN=1 ./start.sh                       # print the docker command and exit
#
# Settings (environment or ./.env; see scripts/config.sh):
#   model    MODEL_SIZE (large | turbo | duo), MODEL_ID, MODEL_REVISION, SERVED_NAME
#   decode   LANGUAGE (da), BEAMS (5), MAX_BEAMS (8)
#   serving  HOST (0.0.0.0), PORT (8891), CONTAINER_NAME, TENSORFOLD_API_KEY
#   setup    PREPARE (auto | 1 | 0), FOREGROUND=1, WAIT_TIMEOUT, DRY_RUN=1, MEM_CHECK=0
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
source ./scripts/config.sh

usage() { awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"; }
WAIT_TIMEOUT="${WAIT_TIMEOUT:-300}"
MODE=start
case "${1:-}" in
  restart) MODE=restart; shift ;;
  help) usage; exit 0 ;;
esac
for arg in "$@"; do [[ "$arg" == -h || "$arg" == --help ]] && { usage; exit 0; }; done

[[ "$BEAMS" =~ ^[1-9][0-9]*$ && "$BEAMS" -le "$MAX_BEAMS" ]] || die "BEAMS must be 1..MAX_BEAMS ($MAX_BEAMS), not $BEAMS"
[[ "$MAX_BEAMS" =~ ^[1-9][0-9]*$ && "$MAX_BEAMS" -le 16 ]] || die "MAX_BEAMS must be 1..16, not $MAX_BEAMS"
DRY=0; [[ "${DRY_RUN:-0}" == 1 ]] && DRY=1

USER_ARGS=("$@")
API_HOST="$HOST"; [[ "$HOST" == 0.0.0.0 || "$HOST" == "::" ]] && API_HOST=127.0.0.1
[[ "$API_HOST" == *:* ]] && API_HOST="[$API_HOST]"
URL="http://$API_HOST:$PORT"

running() { [[ "$(docker inspect -f '{{.State.Running}}' "$CONTAINER_NAME" 2>/dev/null)" == true ]]; }
served_name() {
  curl -s --max-time 5 "$URL/v1/models" 2>/dev/null |
    python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])' 2>/dev/null
}

B=$'\033[1m'; M=$'\033[1;35m'; G=$'\033[1;32m'; D=$'\033[2m'; R=$'\033[0m'
[[ -t 1 ]] || { B=; M=; G=; D=; R=; }
printf '\n%s  Edda v0.2 (%s) on TensorFold v%s (%s) + %s patches%s\n' \
  "$M" "$MODEL_SIZE" "$TF_RELEASE_VERSION" "${TF_REF:0:7}" "$(compgen -G 'patches/*.patch' | wc -l)" "$R"
printf '%s  %s · %s · lang %s · beams %s (max %s) · port %s%s\n\n' \
  "$D" "$MODEL_ID" "$MODEL_DESC" "$LANGUAGE" "$BEAMS" "$MAX_BEAMS" "$PORT" "$R"

STEPS=5
step() { printf '%s[%s/%s]%s %s%s%s\n' "$M" "$1" "$STEPS" "$R" "$B" "$2" "$R"; }

command -v docker >/dev/null || die "docker is not installed"
mkdir -p "$KERNEL_CACHE" "$STATE_DIR"
exec 8>"$STATE_DIR/start.lock"
flock -n 8 || die "another ./start.sh is already running; wait for it to finish"
(( DRY )) && log "DRY_RUN=1: printing the docker command; nothing is stopped or started"

if (( ! DRY )) && [[ "$MODE" == start ]] && running; then
  log "$CONTAINER_NAME is already running (model: $(served_name || echo "not answering yet"), port $PORT): nothing to do."
  log "Use ./start.sh restart to restart it (or MODEL_SIZE=turbo|duo ./start.sh restart), or ./stop.sh to stop it."
  exit 0
fi

step 1 "Setup: image and $MODEL_SIZE FP16 checkpoint"
if [[ "${PREPARE:-auto}" == 1 || ( "${PREPARE:-auto}" != 0 && "$(prepared_state 2>/dev/null)" != "$(cat "$PREPARED_MARKER" 2>/dev/null)" ) ]]; then
  if (( DRY )); then log "DRY_RUN: scripts/prepare.sh would run now"
  else
    log "Not ready yet: running scripts/prepare.sh"
    ./scripts/prepare.sh
  fi
else
  log "Ready: $IMAGE (patches $(image_hash)) and $MODEL_ID ($MODEL_SIZE)"
fi

why="scripts/prepare.sh did not"; [[ "${PREPARE:-auto}" == 0 ]] && why="PREPARE=0 skipped scripts/prepare.sh, which would"
(( DRY )) && why="DRY_RUN: scripts/prepare.sh would"
missing() { if (( DRY )); then warn "$1"; else die "$1"; fi; }

have_image=1
docker image inspect "$IMAGE" >/dev/null 2>&1 || { have_image=0; missing "image $IMAGE missing: $why build it"; }
if (( have_image )); then
  kernels=$(docker image inspect -f '{{index .Config.Labels "tf.kernels"}}' "$IMAGE" 2>/dev/null || true)
  [[ "$kernels" == embedded ]] || missing "$IMAGE is not an image of this recipe (tf.kernels=${kernels:-?}): scripts/prepare.sh --rebuild"
fi
KCACHE=$(docker image inspect -f '{{index .Config.Labels "tf.patches"}}' "$IMAGE" 2>/dev/null || true)
[[ "$KCACHE" =~ ^[0-9a-f]{12}$ ]] || KCACHE=$(image_hash)

SNAP=$(snapshot_dir || true)
[[ -n "$SNAP" && -f "$SNAP/model.safetensors" ]] || missing "checkpoint $MODEL_ID ($SNAP) is missing: $why download it"
MODEL_ARG=$(snapshot_in_container)

step 2 "Checks: previous server, port, memory"
if (( DRY )); then
  running && log "DRY_RUN: $CONTAINER_NAME is running; a real start would stop it first"
elif [[ "$MODE" == restart ]] && running; then
  ./stop.sh
elif [[ "$MODE" == start ]] && running; then
  log "A server was left running: stopping it, then starting"
  ./stop.sh
fi
if (( ! DRY )) && docker ps -a --format '{{.Names}}' | grep -qx "$CONTAINER_NAME"; then
  log "Removing previous container $CONTAINER_NAME"
  mkdir -p "$LOG_DIR"
  docker logs "$CONTAINER_NAME" > "$LOG_DIR/$(date +%Y%m%d-%H%M%S).log" 2>&1 || true
  docker rm -f "$CONTAINER_NAME" >/dev/null
fi
if ss -ltn "sport = :$PORT" 2>/dev/null | grep -q LISTEN; then
  # shellcheck disable=SC2015
  (( DRY )) && log "DRY_RUN: port $PORT is in use" ||
    die "port $PORT is already in use: $(ss -ltnp "sport = :$PORT" 2>/dev/null | tail -n +2)"
fi
avail_gb=$(awk '/^MemAvailable:/ {print int($2 / 1048576)}' /proc/meminfo)
if (( avail_gb >= MEM_NEED_GIB )); then
  log "Port $PORT free, ${avail_gb} GiB memory available ($MODEL_SIZE needs ~$MEM_NEED_GIB GiB)"
else
  msg="only ${avail_gb} GiB memory available; $MODEL_SIZE needs ~$MEM_NEED_GIB GiB (MemAvailable)"
  if (( DRY )) || [[ "${MEM_CHECK:-1}" == 0 ]]; then warn "$msg"; else die "$msg (MEM_CHECK=0 starts anyway)"; fi
fi

ENV_ARGS=(-e HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}")
while IFS='=' read -r name _; do
  [[ "$name" == TENSORFOLD_API_KEY ]] && continue
  ENV_ARGS+=(-e "$name=${!name}")
done < <(env | grep -E '^(TENSORFOLD|TF)_[A-Z0-9_]+=' || true)
KEY_ARGS=(); [[ -z "${TENSORFOLD_API_KEY:-}" ]] || { export TENSORFOLD_API_KEY; KEY_ARGS=(-e TENSORFOLD_API_KEY); }

step 3 "Launch: container $CONTAINER_NAME"
log "tensorfold-native serve $MODEL_ARG --name $SERVED_NAME --host $HOST --port $PORT ${USER_ARGS[*]}"
here_cmd=(docker run -d --name "$CONTAINER_NAME"
          --gpus all --ipc=host --network host
          --ulimit memlock=-1 --ulimit stack=67108864
          "${ENV_ARGS[@]}" "${KEY_ARGS[@]}"
          -v "$HF_CACHE":/hf:ro
          -v "$KERNEL_CACHE/$KCACHE":/cache
          "$IMAGE"
          tensorfold-native serve "$MODEL_ARG" --name "$SERVED_NAME" --host "$HOST" --port "$PORT"
          "${USER_ARGS[@]}")
if (( DRY )); then
  printf '[dry-run]\n  %s\n' "$(printf '%q ' "${here_cmd[@]}" | sed 's/ $//')"
  exit 0
fi
"${here_cmd[@]}" >/dev/null

if [[ "${FOREGROUND:-0}" == 1 ]]; then
  trap './stop.sh; exit 130' INT TERM
  docker logs -f "$CONTAINER_NAME" || true
  exit "$(docker inspect -f '{{.State.ExitCode}}' "$CONTAINER_NAME" 2>/dev/null || echo 1)"
fi

step 4 "Loading: ~$WEIGHTS_GIB GiB ($MODEL_DESC)"
NOISE='^\s*$|^=+$|^== PyTorch ==|^NVIDIA Release|Copyright|All rights reserved|PyTorch Version|Various files include|NOTE: CUDA Forward|Using CUDA|cuda-compatibility|Container image|^\[tensorfold\] [^ ]+ "GET /(health|v1/models|models|metrics|stats|slots)[ ?]'
docker logs -f "$CONTAINER_NAME" > >(grep --line-buffered -v -E "$NOISE" | sed -u "s/^/  ${D}│${R} /") 2>&1 &
LOGS_PID=$!
trap 'kill $LOGS_PID 2>/dev/null || true' EXIT
fail() {
  kill $LOGS_PID 2>/dev/null || true
  sleep 0.5
  printf '\n%s── last server log lines ──%s\n' "$D" "$R"
  docker logs --tail 40 "$CONTAINER_NAME" 2>&1 | sed 's/^/  │ /'
  die "$1"
}
start=$SECONDS
next_beat=15
until curl -sf --max-time 5 "$URL/health" >/dev/null 2>&1; do
  running || fail "the server exited (code $(docker inspect -f '{{.State.ExitCode}}' "$CONTAINER_NAME")) before it was ready"
  (( SECONDS - start < WAIT_TIMEOUT )) || fail "not ready after ${WAIT_TIMEOUT}s; it is still running: docker logs -f $CONTAINER_NAME"
  a=$(awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo)
  if (( a < MEM_FLOOR_GIB )); then
    docker stop -t 5 "$CONTAINER_NAME" >/dev/null 2>&1 || true
    fail "only $a GiB memory left while loading (MEM_FLOOR_GIB $MEM_FLOOR_GIB): stopped"
  fi
  if (( SECONDS - start >= next_beat )); then
    printf '  %s⋯ %ss elapsed (%s GiB free)%s\n' "$D" "$((SECONDS - start))" "$a" "$R"
    next_beat=$((next_beat + 15))
  fi
  sleep 1
done
kill $LOGS_PID 2>/dev/null || true
sleep 0.3
LOADED_S=$((SECONDS - start))
log "Server answered after ${LOADED_S}s"

step 5 "Smoke test: /v1/audio/transcriptions"
SERVED=$(served_name || echo "$SERVED_NAME")
SMOKE_WAV=$(mktemp /tmp/edda-smoke-XXXXXX.wav)
python3 - "$SMOKE_WAV" <<'PY'
import sys, wave, struct
with wave.open(sys.argv[1], "wb") as w:
    w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000)
    w.writeframes(struct.pack("<" + "h" * 16000, *([0] * 16000)))
PY
if smoke=$(curl -sf --max-time 60 "$URL/v1/audio/transcriptions" \
           ${TENSORFOLD_API_KEY:+-H "Authorization: Bearer $TENSORFOLD_API_KEY"} \
           -F "file=@${SMOKE_WAV};type=audio/wav" \
           -F "model=$SERVED" \
           -F "response_format=verbose_json" |
           python3 -c 'import json,sys; r=json.load(sys.stdin); assert "text" in r and "tensorfold" in r; tf=r["tensorfold"]; print("text=" + repr(r["text"]) + ", enc=%.1fms, dec=%.1fms, beams=%d" % (tf["encode_seconds"]*1000, tf["decode_seconds"]*1000, tf["num_beams"]))' 2>/dev/null); then
  rm -f "$SMOKE_WAV"
  log "OK: $smoke"
else
  rm -f "$SMOKE_WAV"
  fail "the smoke test request failed; the server is still running"
fi

IP=$(hostname -I 2>/dev/null | awk '{print $1}')
[[ "$HOST" == 0.0.0.0 || "$HOST" == "::" ]] || IP="$HOST"
printf '\n%s  ✔ %s (%s) is now LIVE on port %s%s\n\n' "$G" "$SERVED" "$MODEL_SIZE" "$PORT" "$R"
cat <<EOF
    Transcribe  http://${IP:-<spark-address>}:$PORT/v1/audio/transcriptions
    Chat Audio  http://${IP:-<spark-address>}:$PORT/v1/chat/completions   (model: $SERVED)
    Loaded      in ${LOADED_S}s · ${avail_gb} GiB was free
    Model       $MODEL_ID ($MODEL_DESC)
    Decoding    language=$LANGUAGE · beams=$BEAMS (max $MAX_BEAMS)
    Switch size MODEL_SIZE=large|turbo|duo ./start.sh restart
    Logs        docker logs -f $CONTAINER_NAME
    Stop        ./stop.sh

EOF
