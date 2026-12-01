# shellcheck shell=bash disable=SC2034
# Shared settings for start.sh, stop.sh and scripts/prepare.sh.
# Precedence:
#   1. environment variables: `MODEL_SIZE=duo ./start.sh restart`, `BEAMS=1 ./start.sh restart`
#   2. ./.env (KEY=value lines, read, never executed)
if [[ -f .env ]]; then
  while IFS= read -r _line || [[ -n "$_line" ]]; do
    [[ "$_line" =~ ^[[:space:]]*(export[[:space:]]+)?([A-Za-z_][A-Za-z0-9_]*)=(.*)$ ]] || continue
    _key=${BASH_REMATCH[2]}; _value=${BASH_REMATCH[3]}
    if [[ "$_value" =~ ^\"([^\"]*)\"[[:space:]]*(#.*)?$ || "$_value" =~ ^\'([^\']*)\'[[:space:]]*(#.*)?$ ]]; then
      _value=${BASH_REMATCH[1]}
    else
      _value=${_value%%#*}; _value=${_value%"${_value##*[![:space:]]}"}
    fi
    [[ -n "${!_key+set}" ]] || export "$_key=$_value"
  done < .env
fi
unset _line _key _value

# Model variant selector: large (default), turbo (edda-v0.2), or duo (edda-v0.2-duo ensemble).
# Also accepts friendly aliases: edda-v0.2-large -> large, base/edda-v0.2 -> turbo, edda-v0.2-duo -> duo.
MODEL_SIZE="${MODEL_SIZE:-large}"
case "$MODEL_SIZE" in
  large|edda-v0.2-large) MODEL_SIZE=large ;;
  turbo|base|edda-v0.2)  MODEL_SIZE=turbo ;;
  duo|edda-v0.2-duo)     MODEL_SIZE=duo ;;
  *) echo "[edda-tf] ERROR: MODEL_SIZE must be large, turbo, or duo (got '$MODEL_SIZE')" >&2; exit 1 ;;
esac

_custom_model=0
[[ -z "${MODEL_ID:-}" ]] || _custom_model=1
case "$MODEL_SIZE" in
  large)
    : "${MODEL_ID:=danish-foundation-models/edda-v0.2-large}"
    (( _custom_model )) || : "${MODEL_REVISION:=796bf033ce51d03bfe793844fa3412e72997b826}"
    : "${SERVED_NAME:=edda-v0.2-large}"
    CKPT_GIB=4
    WEIGHTS_GIB="${WEIGHTS_GIB:-5}"
    MODEL_DESC="1.54B FP16 Whisper large-v3 (32 enc + 32 dec)"
    ;;
  turbo)
    : "${MODEL_ID:=danish-foundation-models/edda-v0.2}"
    (( _custom_model )) || : "${MODEL_REVISION:=698f8d04b5970f963d31c4079c05a76fa7f4f5bb}"
    : "${SERVED_NAME:=edda-v0.2}"
    CKPT_GIB=2
    WEIGHTS_GIB="${WEIGHTS_GIB:-2}"
    MODEL_DESC="809M FP16 Whisper large-v3-turbo (32 enc + 4 dec)"
    ;;
  duo)
    : "${MODEL_ID:=danish-foundation-models/edda-v0.2-duo}"
    (( _custom_model )) || : "${MODEL_REVISION:=fb0de9b0fd76386b2f475dee12eb65da25994060}"
    : "${SERVED_NAME:=edda-v0.2-duo}"
    CKPT_GIB=5
    WEIGHTS_GIB="${WEIGHTS_GIB:-7}"
    MODEL_DESC="2.35B FP16 ensemble (large 32+32 + turbo 32+4)"
    ;;
esac
MODEL_REVISION="${MODEL_REVISION:-}"
unset _custom_model

# TensorFold native CUDA build settings (v1.3.7 + patches/0001..0002).
TF_REPO="${TF_REPO:-https://github.com/ashhart/TensorFold.git}"
TF_REF="${TF_REF:-b336654937bfbee9035af9459f77c8d6fc8aebf1}"   # v1.3.7
ZIG_VERSION="${ZIG_VERSION:-0.17.0}"
ZIG_SHA256="${ZIG_SHA256:-9e8d11661d4ae3bd57702a3832781e23ad151dde5798e16a5ccd503f65234ff8}"
BASE_IMAGE="${BASE_IMAGE:-nvcr.io/nvidia/pytorch:26.07-py3}"
TF_RELEASE_VERSION=1.3.7
TF_RELEASE_AARCH64_SHA256=9487e83d63cc5c12cf86994dffa72960ecdb2b3060516ac4926603a141f39ce3
TF_TAG="v1.3.7-${TF_REF:0:7}"
IMAGE="${IMAGE:-tensorfold-edda-v02:${TF_TAG}}"

image_hash() {
  ( cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1
    cat patches/*.patch 2>/dev/null
    sed -n "/<<'DOCKERFILE'/,/^DOCKERFILE\$/p" scripts/prepare.sh
    echo "$TF_REPO $TF_REF zig-$ZIG_VERSION $ZIG_SHA256 $BASE_IMAGE grammar-$TF_RELEASE_VERSION-$TF_RELEASE_AARCH64_SHA256"
  ) | sha256sum | cut -c1-12
}

CONTAINER_NAME="${CONTAINER_NAME:-edda-v02-tf}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8891}"

# Decoding defaults passed into the container via TF_WHISPER_* environment variables.
LANGUAGE="${LANGUAGE:-da}"
BEAMS="${BEAMS:-5}"
MAX_BEAMS="${MAX_BEAMS:-8}"
export TF_WHISPER_LANGUAGE="$LANGUAGE"
export TF_WHISPER_BEAMS="$BEAMS"
export TF_WHISPER_MAX_BEAMS="$MAX_BEAMS"
export TENSORFOLD_MEMORY_RESERVE_GIB="${TENSORFOLD_MEMORY_RESERVE_GIB:-8}"
export TENSORFOLD_NO_UPDATE_CHECK="${TENSORFOLD_NO_UPDATE_CHECK:-1}"

MEM_FLOOR_GIB="${MEM_FLOOR_GIB:-$TENSORFOLD_MEMORY_RESERVE_GIB}"
MEM_NEED_GIB="${MEM_NEED_GIB:-$((WEIGHTS_GIB + 2))}"

HF_CACHE="${HF_CACHE:-$HOME/.cache/huggingface}"
KERNEL_CACHE="${KERNEL_CACHE:-$HOME/.cache/tensorfold}"
STATE_DIR="${STATE_DIR:-$HOME/.local/state/edda-v0.2-tensorfold}"
LOG_DIR="$STATE_DIR/logs"
PREPARED_MARKER="$STATE_DIR/prepared-${MODEL_SIZE}"
IMAGE_FREE_GB=8

model_cache_dir() { echo "$HF_CACHE/hub/models--${MODEL_ID//\//--}"; }

snapshot_rev() {
  local dir
  dir=$(model_cache_dir)
  if [[ -n "$MODEL_REVISION" ]]; then
    echo "$MODEL_REVISION"
  elif [[ -f "$dir/refs/main" ]]; then
    tr -d '[:space:]' < "$dir/refs/main"
  fi
}

snapshot_dir() {
  local dir rev
  dir=$(model_cache_dir)
  rev=$(snapshot_rev)
  [[ -n "$rev" ]] && echo "$dir/snapshots/$rev"
}

snapshot_in_container() {
  local rev
  rev=$(snapshot_rev)
  echo "/hf/hub/models--${MODEL_ID//\//--}/snapshots/$rev"
}

prepared_state() {
  local rev
  rev=$(snapshot_rev)
  printf '%s\n' \
    "image=$IMAGE" \
    "patches=$(image_hash)" \
    "model_size=$MODEL_SIZE" \
    "model=$MODEL_ID" \
    "rev=$rev"
}

log()  { printf '[edda-tf] %s\n' "$*"; }
warn() { printf '[edda-tf] WARNING: %s\n' "$*" >&2; }
die()  { printf '[edda-tf] ERROR: %s\n' "$*" >&2; exit 1; }
