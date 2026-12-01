#!/usr/bin/env bash
# Prepare this DGX Spark to serve Edda v0.2 (large, turbo, or duo) with TensorFold's native Zig/CUDA engine:
#   1. preflight: docker, GPU, memory, disk
#   2. image: tensorfold-native built from TensorFold (TF_REF) + patches/*.patch with Zig 0.17.0 on NVIDIA's PyTorch
#      container (with whisper.cu fatbin embedded + libtfgrammar.so from the matching release archive)
#   3. checkpoint: downloads the selected MODEL_SIZE FP16 safetensors into HF_CACHE/hub (no export step needed)
#   4. verify: checks config.json, tokenizer.json, and model.safetensors exist at the pinned snapshot
#
# Usage: scripts/prepare.sh [--rebuild] [--image-only] [--all-sizes]
#   --rebuild     rebuild the Docker image from scratch (--no-cache)
#   --image-only  build the image and exit without downloading model weights
#   --all-sizes   download all three Edda v0.2 checkpoints (large, turbo, duo)
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/.."
source ./scripts/config.sh

REBUILD=0
IMAGE_ONLY=0
ALL_SIZES=0
for arg in "$@"; do
  case "$arg" in
    --rebuild) REBUILD=1 ;;
    --image-only) IMAGE_ONLY=1 ;;
    --all-sizes) ALL_SIZES=1 ;;
    -h|--help) awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"; exit 0 ;;
    *) die "unknown argument: $arg" ;;
  esac
done

mkdir -p "$KERNEL_CACHE" "$STATE_DIR" "$HF_CACHE/hub"
exec 9>"$STATE_DIR/prepare.lock"
flock -n 9 || die "another prepare.sh is already running; wait for it to finish"

log "Preflight checks (MODEL_SIZE=$MODEL_SIZE: $MODEL_ID)"
command -v docker >/dev/null || die "docker is not installed"
docker info >/dev/null 2>&1 || die "cannot talk to the docker daemon (is your user in the docker group?)"
if ! command -v nvidia-smi >/dev/null; then warn "nvidia-smi not found"
elif ! nvidia-smi -L >/dev/null 2>&1; then warn "nvidia-smi failed: is the NVIDIA driver working?"; fi

PATCHES_HASH=$(image_hash)
built_hash=$(docker image inspect -f '{{index .Config.Labels "tf.patches"}}' "$IMAGE" 2>/dev/null || true)
free_gb() { df -BG --output=avail "$1" 2>/dev/null | tail -1 | tr -dc '0-9'; }
DOCKER_ROOT=$(docker info -f '{{.DockerRootDir}}' 2>/dev/null || echo /var/lib/docker)
need_img=0; [[ $REBUILD -eq 0 && "$built_hash" == "$PATCHES_HASH" ]] || need_img=$IMAGE_FREE_GB
need_ckpt=0
if (( ! IMAGE_ONLY )); then
  if (( ALL_SIZES )); then need_ckpt=11; else
    snap=$(snapshot_dir || true)
    [[ -n "$snap" && -f "$snap/model.safetensors" ]] || need_ckpt=$((CKPT_GIB + 1))
  fi
fi
have=$(free_gb "$HF_CACHE")
if (( have < need_ckpt + need_img )); then
  warn "only ${have} GB free under $HF_CACHE (~$((need_ckpt + need_img)) GB estimated)"
fi
log "Disk: ${have} GB free under $HF_CACHE"

if [[ $REBUILD -eq 1 || "$built_hash" != "$PATCHES_HASH" ]]; then
  docker image inspect "$BASE_IMAGE" >/dev/null 2>&1 && [[ $REBUILD -eq 0 ]] || { log "Pulling base image $BASE_IMAGE"; docker pull "$BASE_IMAGE"; }
  log "Building $IMAGE (TensorFold ${TF_REF:0:12}, Zig $ZIG_VERSION, patches $PATCHES_HASH)"
  ctx=$(mktemp -d "$STATE_DIR/build.XXXXXX")
  trap 'rm -rf -- "$ctx"' EXIT
  mkdir -p "$ctx/patches"
  compgen -G 'patches/*.patch' >/dev/null && cp -- patches/*.patch "$ctx/patches/"
  nocache=(); [[ $REBUILD -eq 1 ]] && nocache=(--no-cache)
  # shellcheck disable=SC2086
  docker build ${DOCKER_BUILD_ARGS:-} "${nocache[@]}" -t "$IMAGE" \
    --build-arg BASE_IMAGE="$BASE_IMAGE" \
    --build-arg TF_REPO="$TF_REPO" \
    --build-arg TF_REF="$TF_REF" \
    --build-arg ZIG_VERSION="$ZIG_VERSION" \
    --build-arg ZIG_SHA256="$ZIG_SHA256" \
    --build-arg TF_RELEASE_VERSION="$TF_RELEASE_VERSION" \
    --build-arg TF_RELEASE_AARCH64_SHA256="$TF_RELEASE_AARCH64_SHA256" \
    --build-arg PATCHES_HASH="$PATCHES_HASH" \
    -f - "$ctx" <<'DOCKERFILE'
ARG BASE_IMAGE=nvcr.io/nvidia/pytorch:26.07-py3
FROM ${BASE_IMAGE} AS grammar
ARG TF_RELEASE_VERSION
ARG TF_RELEASE_AARCH64_SHA256
RUN mkdir -p /opt/tfrel && cd /tmp && \
    curl -fsSL -o tf-rel.tar.gz "https://github.com/ashhart/TensorFold/releases/download/v${TF_RELEASE_VERSION}/tensorfold-${TF_RELEASE_VERSION}-linux-aarch64.tar.gz" && \
    echo "${TF_RELEASE_AARCH64_SHA256}  tf-rel.tar.gz" | sha256sum -c - && \
    tar -xzf tf-rel.tar.gz -C /opt/tfrel --strip-components=1 \
      tensorfold-${TF_RELEASE_VERSION}-linux-aarch64/lib/libtfgrammar.so \
      tensorfold-${TF_RELEASE_VERSION}-linux-aarch64/LICENSES/xgrammar-Apache-2.0.txt \
      tensorfold-${TF_RELEASE_VERSION}-linux-aarch64/LICENSES/xgrammar-NOTICE.txt \
      tensorfold-${TF_RELEASE_VERSION}-linux-aarch64/LICENSES/dlpack-Apache-2.0.txt && \
    test -s /opt/tfrel/lib/libtfgrammar.so

FROM ${BASE_IMAGE} AS build
ARG ZIG_VERSION
ARG ZIG_SHA256
RUN curl -fsSL -o /tmp/zig.tar.xz "https://ziglang.org/download/${ZIG_VERSION}/zig-aarch64-linux-${ZIG_VERSION}.tar.xz" && \
    echo "${ZIG_SHA256}  /tmp/zig.tar.xz" | sha256sum -c - && \
    mkdir -p /opt/zig && tar -xJf /tmp/zig.tar.xz -C /opt/zig --strip-components=1 && rm /tmp/zig.tar.xz && \
    /opt/zig/zig version
ARG TF_REPO
ARG TF_REF
RUN git init -q /tensorfold && cd /tensorfold && git remote add origin "${TF_REPO}" && \
    git fetch -q --depth 1 origin "${TF_REF}" && git checkout -q --detach FETCH_HEAD && \
    test "$(git rev-parse HEAD)" = "${TF_REF}"
COPY patches /opt/tf-patches
RUN cd /tensorfold && \
    for p in /opt/tf-patches/*.patch; do [ -e "$p" ] || continue; echo "applying $p"; git apply --check "$p" && git apply "$p" || exit 1; done
RUN cd /tensorfold && /opt/zig/zig build test-whisper-cuda-host && \
    /opt/zig/zig build -Dnvcc=/usr/local/cuda/bin/nvcc -Dnative-fp-decode=true -Doptimize=fast --prefix /opt/tensorfold \
      -j"$(nproc)" fatbins native && \
    test -x /opt/tensorfold/native/bin/tensorfold-native
RUN mkdir -p /opt/tensorfold/share/doc/tensorfold && cd /tensorfold && \
    for f in LICENSE LICENSE.md LICENSES NOTICE THIRD_PARTY_NOTICES.md; do \
      if [ -e "$f" ]; then cp -a "$f" /opt/tensorfold/share/doc/tensorfold/ || exit 1; fi; done

FROM ${BASE_IMAGE}
COPY --from=build /opt/tensorfold /opt/tensorfold
COPY --from=grammar /opt/tfrel/lib/libtfgrammar.so /opt/tensorfold/native/lib/libtfgrammar.so
COPY --from=grammar /opt/tfrel/LICENSES /opt/tensorfold/share/doc/tensorfold/LICENSES-grammar
RUN ln -s /opt/tensorfold/native/bin/tensorfold-native /usr/local/bin/tensorfold-native
ARG PATCHES_HASH
LABEL tf.patches=${PATCHES_HASH} tf.kernels=embedded
ENV HF_HOME=/root/.cache/huggingface CUDA_CACHE_PATH=/cache/nv
WORKDIR /workspace
DOCKERFILE
  rm -rf -- "$ctx"; trap - EXIT
else
  log "Image $IMAGE already built with patches $PATCHES_HASH"
fi

docker run --rm --network none --entrypoint test "$IMAGE" -x /opt/tensorfold/native/bin/tensorfold-native ||
  die "$IMAGE has no tensorfold-native"
log "Image $IMAGE: tensorfold-native with embedded whisper.cu kernels present"
if (( IMAGE_ONLY )); then
  log "--image-only: done"
  exit 0
fi

download_repo() {
  local repo=$1 pin=${2:-}
  local cache_dir="$HF_CACHE/hub/models--${repo//\//--}"
  local snap="$cache_dir/snapshots/${pin:-x}"
  if [[ -n "$pin" && -f "$snap/model.safetensors" && -f "$snap/config.json" && -f "$snap/tokenizer.json" ]]; then
    log "Checkpoint $repo @ ${pin:0:8} already cached in $HF_CACHE/hub"
    return 0
  fi
  log "Downloading $repo${pin:+ @ ${pin:0:8}} into $HF_CACHE/hub"
  if command -v hf >/dev/null; then
    hf download "$repo" ${pin:+--revision "$pin"} --cache-dir "$HF_CACHE/hub" >/dev/null
  else
    docker run --rm --user "$(id -u):$(id -g)" --network host --entrypoint python \
      ${HF_TOKEN:+-e HF_TOKEN} ${HF_HUB_OFFLINE:+-e HF_HUB_OFFLINE} \
      -v "$HF_CACHE":/hf -e HF_HOME=/hf -e HOME=/tmp "$IMAGE" -c \
      'import sys; from huggingface_hub import snapshot_download; snapshot_download(sys.argv[1], revision=sys.argv[2] or None)' \
      "$repo" "$pin"
  fi
  [[ -z "$pin" || -f "$cache_dir/refs/main" ]] || { mkdir -p "$cache_dir/refs"; printf %s "$pin" > "$cache_dir/refs/main"; }
}

if (( ALL_SIZES )); then
  download_repo "danish-foundation-models/edda-v0.2-large" "796bf033ce51d03bfe793844fa3412e72997b826"
  download_repo "danish-foundation-models/edda-v0.2"       "698f8d04b5970f963d31c4079c05a76fa7f4f5bb"
  download_repo "danish-foundation-models/edda-v0.2-duo"   "fb0de9b0fd76386b2f475dee12eb65da25994060"
else
  download_repo "$MODEL_ID" "$MODEL_REVISION"
fi

snap=$(snapshot_dir)
[[ -f "$snap/model.safetensors" && -f "$snap/config.json" && -f "$snap/tokenizer.json" ]] ||
  die "checkpoint verification failed at $snap"
log "Verified FP16 safetensors checkpoint: $snap ($(du -sLh "$snap/model.safetensors" | awk '{print $1}'))"

prepared_state > "$PREPARED_MARKER"
log "Ready to serve $MODEL_ID ($MODEL_SIZE)"
