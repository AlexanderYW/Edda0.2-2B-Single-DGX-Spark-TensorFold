# Changelog

## [1.0.0](https://github.com/AlexanderYW/Edda0.2-2B-Single-DGX-Spark-TensorFold/releases/tag/v1.0.0) (2026-12-01)

### Features

* Native FP16 CUDA Whisper (`model_type: whisper`) and Edda-Duo (`model_type: edda_duo`) engine for TensorFold v1.3.7 (`b3366549`) via two `git apply` patches in `patches/`:
  * `0001-transcriptions-api-and-routes.patch`: OpenAI-compatible `POST /v1/audio/transcriptions` and `/v1/audio/translations` (`json`, `text`, `verbose_json`, `srt`, `vtt`), native WAV decoding + auto stereo-to-mono and 16 kHz sinc resampling (with `ffmpeg` fallback), audio-bearing `POST /v1/chat/completions` (`input_audio` and `audio_url`, sync + SSE), and `/v1/models` discovery metadata.
  * `0002-whisper-and-edda-duo-cuda-family.patch`: GPU 128-bin Slaney log-mel STFT, `im2col` + cuBLASLt FP16 Tensor-Core `conv1`/`conv2`, register-tiled FlashAttention encoder, precomputed cross-KV cache, 4-warp split-KV decoder self/cross attention, single-launch beam KV reorder, Whisper logits processors (`suppress_tokens`, `begin_suppress_tokens`, `WhisperTimeStampLogitsProcessor`), greedy + 5-beam shared-beam ensembling for `edda_duo`, `initial_prompt`, and >30 s chunking.
* Multi-size recipe support via `MODEL_SIZE`: `large` (default, `edda-v0.2-large`, 1.54B), `turbo` (`edda-v0.2`, 809M), and `duo` (`edda-v0.2-duo`, 2.35B ensemble), loading Hugging Face FP16 safetensors directly without conversion.
* End-to-end verification (`tools/check.py`, `tools/reference.py`) and benchmarking (`tools/bench.py`) verified with exact character-for-character parity against Hugging Face `transformers` FP16 on one NVIDIA DGX Spark (GB10): up to **68.1× RT** (`turbo`), **29.4× RT** (`large`), and **20.7× RT** (`duo`).
* Automatic release workflow via GitHub Actions (`release-please-action@v4`).
