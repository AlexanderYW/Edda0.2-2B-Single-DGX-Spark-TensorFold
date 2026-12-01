# Patches

Applied in order with `git apply` on TensorFold [v1.3.7](https://github.com/ashhart/TensorFold/releases/tag/v1.3.7)
(`b3366549`) when `scripts/prepare.sh` builds the image. Both apply cleanly to a fresh v1.3.7 checkout
(`git apply --check`), pass `zig fmt --check`, pass `zig build test-whisper-cuda-host`, `test-lane-api-host`, and
`check-native-cuda-host` with Zig 0.17.0, and build `tensorfold-native` with `whisper.cu` embedded in the binary.

Stock TensorFold v1.3.7 has no `whisper` or `edda_duo` family and no `/v1/audio/transcriptions` endpoint (its built-in
audio families, `qwen3_asr` and `nemo_audio`, are decoder-only speech LLMs served over `/v1/chat/completions`). These
two patches add OpenAI-compatible speech-to-text routing and a dedicated native FP16 CUDA engine for Whisper and
Edda-Duo.

## `0001-transcriptions-api-and-routes.patch`

Adds the backend-neutral transcription engine hook and HTTP endpoints:

- **`zig/src/core/transcribe_api.zig`, `engine_api.zig`, `engine_capabilities.zig`**: defines `TranscribeInfo`,
  `TranscribeRequest`, `TranscribeSegment`, `TranscribeResult`, `TranscribeError`, adds `Info.transcription` and
  `Engine.VTable.transcribe`, and publishes the `.transcription` capability flag.
- **`zig/src/server/transcriptions.zig`**:
  - Implements `POST /v1/audio/transcriptions`, `POST /audio/transcriptions`, and `POST /v1/audio/translations`
    (reusing TensorFold's built-in RFC 7578 `multipart.zig` parser for multipart file uploads and also accepting JSON
    with base64 `audio`).
  - Native RIFF/WAVE decoder supporting PCM 8/16/24/32-bit, IEEE float 32/64-bit, `WAVE_FORMAT_EXTENSIBLE`, arbitrary
    channel counts (downmixed to mono), and automatic resampling to 16 kHz via `core.audio.resample`. Non-WAV formats
    (MP3, FLAC, OGG, M4A, WebM) fall back to `ffmpeg` if available on `PATH`.
  - Formats responses as `json`, `text`, `verbose_json` (including `segments`, `duration`, and `tensorfold` encode/decode
    timings), `srt`, and `vtt`.
  - Implements `postChat` so `POST /v1/chat/completions` accepts OpenAI `input_audio` and `audio_url` data URLs (sync
    and `stream: true` SSE), matching TensorFold's `nemo_audio` convention.
- **`zig/src/server/routes.zig`, `auth_scope.zig`, `request_gate.zig`, `status_routes.zig`, `audio.zig`, `openai.zig`**:
  wires routing, API-key scopes, 160 MiB audio body limit, model-kind gating, and `/v1/models` discovery metadata.

## `0002-whisper-and-edda-duo-cuda-family.patch`

Adds the native FP16 CUDA `whisper` and `edda_duo` ASR engine:

- **`zig/kernels/cuda/whisper.cu`**: compiled with TensorFold's `glue` flags (`-O3 --fmad=false --ftz=false --prec-div=true --prec-sqrt=true`):
  - GPU 128-bin Slaney log-mel STFT (`whisper_mel_stft`, `whisper_mel_reduce_max`, `whisper_mel_normalize_f16`), matching
    Hugging Face `WhisperFeatureExtractor` (`n_fft=400`, `hop=160`, periodic Hann window, reflect padding).
  - `im2col` kernels for `conv1` (stride 1, pad 1) and `conv2` (stride 2, pad 1) feeding cuBLASLt FP16 Tensor-Core GEMMs
    with FP32 accumulation (`cublaslt.Linear.initTyped`).
  - FP32-accumulated `LayerNorm`, exact `erff` GELU, and fused bias/residual kernels.
  - Register-tiled bidirectional encoder FlashAttention (`whisper_enc_attn_hd64`, 4 query warps/block, 32-row shared K/V
    tiles) for `head_dim = 64`.
  - 4-warp split-KV decoder causal self-attention (`whisper_dec_self_attn_hd64`) and cross-attention over precomputed
    encoder cross-K/V (`whisper_dec_cross_attn_hd64`).
  - Single-launch multi-layer beam KV cache reorder (`whisper_reorder_kv`) and exact FP32 vocabulary log-softmax
    (`whisper_log_softmax_f32`).
- **`zig/src/families/whisper/`** (`config.zig`, `mel.zig`, `weights.zig`, `kernels.zig`, `engine.zig`, `decode.zig`, `whisper.zig`):
  - Loads Hugging Face FP16 (or BF16/FP32) safetensors directly with zero export step (`""` prefix for `whisper`;
    `"large."` and `"turbo."` prefixes for `edda_duo`).
  - Implements Whisper's `SuppressTokensLogitsProcessor`, `SuppressTokensAtBeginLogitsProcessor`, and
    `WhisperTimeStampLogitsProcessor` (initial timestamp cap, pairing rules, monotonicity, and probability threshold).
  - Supports greedy (`num_beams=1`) and full batched beam search (`num_beams=2..16`, default 5), shared-beam
    log-probability ensembling `(1 - w) * lp_large + w * lp_turbo` for `edda_duo`, `initial_prompt` (last 223 tokens),
    and >30 s chunking (consecutive 30 s windows or timestamp-guided seeking).
- **`zig/src/native/whisper_host.zig`, `whisper_open.zig`, `cuda_open.zig`, `cuda_families.zig`, `cuda_refusal.zig`** and
  **`zig/build/whisper_cuda.zig`, `cuda_kernels.zig`, `cuda_engines.zig`, `cuda.zig`**: registers `"whisper"` and
  `"edda_duo"` on CUDA, checks GPU memory room against TensorFold's memory reserve, and exposes `TF_WHISPER_BEAMS`,
  `TF_WHISPER_MAX_BEAMS`, and `TF_WHISPER_LANGUAGE`.
