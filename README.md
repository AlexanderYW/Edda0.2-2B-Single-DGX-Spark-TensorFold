<h1 align="center">Edda v0.2 (Large / Turbo / Duo) on one DGX Spark (TensorFold)</h1>

Serve **Edda v0.2** Danish automatic speech recognition models from [Danish Foundation Models](https://huggingface.co/danish-foundation-models)
on a single NVIDIA DGX Spark (GB10) through OpenAI-compatible **`/v1/audio/transcriptions`** and **`/v1/chat/completions`**
(`input_audio` / `audio_url`) endpoints.

Because stock [TensorFold](https://github.com/ashhart/TensorFold) (`v1.3.7`, commit `b3366549`) does not ship a Whisper
family or `/v1/audio/transcriptions` route, this recipe builds `tensorfold-native` with two clean `git apply` patches in
[`patches/`](patches/README.md) adding native FP16 CUDA support for Whisper (`model_type: whisper`) and Edda-Duo
(`model_type: edda_duo`), loading Hugging Face FP16 safetensors directly with **no export or conversion step**.

```bash
./start.sh                            # default: large (edda-v0.2-large), 5 beams, port 8891
MODEL_SIZE=turbo ./start.sh restart   # fast 809M 4-layer decoder (edda-v0.2)
MODEL_SIZE=duo ./start.sh restart     # 2.35B large + turbo shared-beam ensemble (edda-v0.2-duo)
./stop.sh
```

> **Status: built, verified, and benchmarked** on one DGX Spark (GB10, 2026-12-01 on TensorFold v1.3.7 + patches
> `0001`–`0002`). All three variants (`large`, `turbo`, `duo`) pass `tools/check.py` and match Hugging Face `transformers`
> FP16 **character-for-character** on both greedy and 5-beam Danish FLEURS speech, reaching up to **68.1× real-time**
> (`turbo`), **29.4× real-time** (`large`), and **20.7× real-time** (`duo`).

## Model sizes

Select a variant with `MODEL_SIZE` (environment variable or `.env`). The default is **`large`**:

| `MODEL_SIZE` | Hugging Face checkpoint | Architecture | FP16 disk | GPU memory | Danish WER (leaderboard) |
| --- | --- | --- | --- | --- | --- |
| `large` *(default)* | [`danish-foundation-models/edda-v0.2-large`](https://huggingface.co/danish-foundation-models/edda-v0.2-large) (`796bf033`) | 1.54B Whisper large-v3 (32 enc + 32 dec) | 2.9 GiB | 4.31 GiB | 8.65 |
| `turbo` *(alias `base`)* | [`danish-foundation-models/edda-v0.2`](https://huggingface.co/danish-foundation-models/edda-v0.2) (`698f8d04`) | 809M Whisper large-v3-turbo (32 enc + 4 dec) | 1.6 GiB | 1.78 GiB | 8.79 |
| `duo` | [`danish-foundation-models/edda-v0.2-duo`](https://huggingface.co/danish-foundation-models/edda-v0.2-duo) (`fb0de9b0`) | 2.35B shared-beam ensemble (`large` + `turbo`) | 4.4 GiB | 5.98 GiB | **7.94** |

To pre-download all three checkpoints at once:

```bash
./scripts/prepare.sh --all-sizes
```

You can also serve any other Hugging Face Whisper FP16/BF16/FP32 checkpoint (e.g., `openai/whisper-large-v3`) by setting
`MODEL_ID=<repo-id>`.

## API usage

### 1. OpenAI `/v1/audio/transcriptions` (multipart upload)

Supports `response_format` of `json` (default), `text`, `verbose_json`, `srt`, and `vtt`, plus `language`, `prompt`
(Whisper `initial_prompt`, last 223 tokens), `num_beams` (`1` = greedy, `2`–`8` = beam search, default `5`),
`timestamps` / `timestamp_granularities[]=segment`, `task` (`transcribe` | `translate`), and `ensemble_weight` (for `duo`).

WAV files (PCM 8/16/24/32-bit, IEEE float 32/64-bit, any channel count and sample rate) are decoded natively in Zig and
automatically downmixed to mono and sinc-resampled to 16 kHz. Non-WAV files (MP3, FLAC, OGG, M4A, WebM) fall back to
`ffmpeg` when available in the container.

```bash
# Default JSON (5-beam Danish)
curl -s http://127.0.0.1:8891/v1/audio/transcriptions \
  -F "file=@clip.wav" \
  -F "model=edda-v0.2-large"

# Verbose JSON with timing stats + greedy decoding
curl -s http://127.0.0.1:8891/v1/audio/transcriptions \
  -F "file=@clip.wav" \
  -F "model=edda-v0.2-large" \
  -F "num_beams=1" \
  -F "response_format=verbose_json"

# Timestamps / SRT subtitles
curl -s http://127.0.0.1:8891/v1/audio/transcriptions \
  -F "file=@clip.wav" \
  -F "model=edda-v0.2-large" \
  -F "response_format=srt"
```

Works with the official Python OpenAI SDK:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8891/v1", api_key="not-needed")
with open("clip.wav", "rb") as f:
    res = client.audio.transcriptions.create(model="edda-v0.2-large", file=f, language="da")
print(res.text)
```

### 2. `/v1/chat/completions` (`input_audio` / `audio_url`)

Matches TensorFold's `nemo_audio` convention (supports both OpenAI `input_audio` and `audio_url` data URLs, synchronous
or `stream: true` SSE):

```bash
B64=$(base64 -w0 clip.wav)
curl -s http://127.0.0.1:8891/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d "{
    \"model\": \"edda-v0.2-large\",
    \"messages\": [{\"role\": \"user\", \"content\": [
      {\"type\": \"input_audio\", \"input_audio\": {\"data\": \"$B64\", \"format\": \"wav\"}}
    ]}]
  }"
```

## Why the patches

Stock TensorFold v1.3.7 has no `whisper` or `edda_duo` family and no `/v1/audio/transcriptions` route. The two patches in
[`patches/`](patches/README.md) add:

- **`0001-transcriptions-api-and-routes.patch`**: `Transcribe` engine API hook, `POST /v1/audio/transcriptions` (and
  `/v1/audio/translations`) using TensorFold's RFC 7578 multipart parser, native multi-format WAV decoding + 16 kHz
  resampling (with `ffmpeg` fallback), `json`/`text`/`verbose_json`/`srt`/`vtt` output, audio-bearing
  `POST /v1/chat/completions`, and `/v1/models` capability discovery.
- **`0002-whisper-and-edda-duo-cuda-family.patch`**: native FP16 CUDA Whisper and Edda-Duo engine (`whisper.cu` GPU
  128-bin Slaney log-mel STFT, `im2col` + cuBLASLt FP16 Tensor-Core `conv1`/`conv2`, register-tiled FlashAttention
  encoder, precomputed encoder cross-KV cache, 4-warp split-KV decoder self/cross attention, single-launch beam KV
  reorder, exact FP32 log-softmax, Whisper `suppress`/`begin_suppress`/`timestamp` logits processors, shared-beam
  log-probability ensembling for `edda_duo`, and >30 s chunking).

See [`patches/README.md`](patches/README.md) for implementation details.

## Verification

All three variants were verified on 2026-12-01 against Hugging Face `transformers` FP16 on a 12.84 s Danish FLEURS clip:

```bash
# Run full suite (endpoints, formats, 48 kHz stereo resample, >30s chunking, chat audio, HF parity)
python3 tools/check.py --wav work/sample-da-pcm16.wav --reference work/reference-large.json
```

Results across all three variants:

- **`large` (`edda-v0.2-large`)**: all checks pass; **exact match** to HF FP16 on greedy and 5-beam.
- **`turbo` (`edda-v0.2`)**: all checks pass; **exact match** to HF FP16 on greedy and 5-beam (including punctuation).
- **`duo` (`edda-v0.2-duo`)**: all checks pass; **exact match** to HF FP16 on greedy and 5-beam shared ensemble decoding.

Note: Edda v0.2 was fine-tuned without timestamps (`return_timestamps: false`). `verbose_json` therefore keeps Edda's
native `notimestamps` decoding by default (emitting chunk-level segments without dropping leading words), while passing
`timestamps=true`, `timestamp_granularities[]=segment`, `srt`, or `vtt` explicitly enables Whisper timestamp token
decoding and timestamp-guided >30 s seeking.

## Performance

Measured on one NVIDIA DGX Spark (GB10) on 2026-12-01 using `python3 tools/bench.py` (median of 3 runs, FP16):

| Variant | Clip | Greedy (`num_beams=1`) | 5-Beam (`num_beams=5`, default) | Encode / chunk | Load time | GPU memory |
| --- | --- | --- | --- | --- | --- | --- |
| **`turbo`** (`edda-v0.2`) | 12.8 s | 436.7 ms (**29.4× RT**) | 430.5 ms (**29.8× RT**) | 315 ms | 1.3 s | 1.78 GiB |
| | 30.0 s | 440.2 ms (**68.1× RT**) | 538.6 ms (**55.7× RT**) | 315 ms | | |
| | 60.0 s | 1.07 s (**56.2× RT**) | 1.16 s (**51.6× RT**) | 630 ms | | |
| **`large`** (`edda-v0.2-large`, default) | 12.8 s | 980.8 ms (**13.1× RT**) | 975.8 ms (**13.2× RT**) | 320 ms | 2.5 s | 4.31 GiB |
| | 30.0 s | 1.02 s (**29.4× RT**) | 1.62 s (**18.5× RT**) | 321 ms | | |
| | 60.0 s | 2.51 s (**23.9× RT**) | 3.68 s (**16.3× RT**) | 641 ms | | |
| **`duo`** (`edda-v0.2-duo`) | 12.8 s | 1.40 s (**9.2× RT**) | 1.40 s (**9.2× RT**) | 637 ms | 2.0 s | 5.98 GiB |
| | 30.0 s | 1.45 s (**20.7× RT**) | 2.15 s (**14.0× RT**) | 637 ms | | |
| | 60.0 s | 4.12 s (**14.6× RT**) | 4.86 s (**12.3× RT**) | 1.28 s | | |

## Settings

Configured in [`scripts/config.sh`](scripts/config.sh); environment variables override `./.env` (see [`.env.example`](.env.example)):

| Setting | Default | Description |
| --- | --- | --- |
| `MODEL_SIZE` | `large` | `large` (`edda-v0.2-large`), `turbo` (`edda-v0.2`), or `duo` (`edda-v0.2-duo`) |
| `PORT`, `HOST` | `8891`, `0.0.0.0` | HTTP server bind port and address |
| `SERVED_NAME` | per variant | Model id exposed in `/v1/models` (`edda-v0.2-large` / `edda-v0.2` / `edda-v0.2-duo`) |
| `LANGUAGE` | `da` | Default Whisper language (`TF_WHISPER_LANGUAGE`); overridable per request |
| `BEAMS` | `5` | Default beam width (`TF_WHISPER_BEAMS`, `1` = greedy, `5` = leaderboard default) |
| `MAX_BEAMS` | `8` | Maximum beam width allocated in KV cache (`TF_WHISPER_MAX_BEAMS`, `1`–`16`) |
| `TENSORFOLD_API_KEY` | unset | Optional bearer token for API auth |
| `TENSORFOLD_MEMORY_RESERVE_GIB` | `8` | Memory left free for the OS / other containers |

## Credits and licenses

- **Edda v0.2** (`edda-v0.2`, `edda-v0.2-large`, `edda-v0.2-duo`): [Danish Foundation Models](https://huggingface.co/danish-foundation-models) and the Alexandra Institute, Apache-2.0.
- **TensorFold**: by ashhart, under its own license (copied into `/opt/tensorfold/share/doc/tensorfold` in the image).
- The patches in `patches/` modify TensorFold source and carry its license.
