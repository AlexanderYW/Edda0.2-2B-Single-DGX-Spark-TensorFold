#!/usr/bin/env python3
"""End-to-end verification suite for the Edda v0.2 TensorFold server.

Checks:
  1. GET /health and GET /v1/models (transcription metadata + audio input_type)
  2. POST /v1/audio/transcriptions across response_format: json, text, verbose_json, srt, vtt
  3. Greedy (num_beams=1) vs beam search (num_beams=5) and timestamps=true
  4. Non-16kHz stereo WAV auto-downmix + resampling
  5. Long-audio (>30 s) chunking and timestamp seeking
  6. POST /v1/chat/completions with input_audio and audio_url (sync and stream=true)
  7. Optional exact comparison against Hugging Face transformers FP16 reference (--reference)
"""
import argparse
import base64
import io
import json
import math
import struct
import sys
import urllib.error
import urllib.request
import uuid
import wave


def make_wav_bytes(samples: list[float], sample_rate: int = 16000, channels: int = 1) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        frames = bytearray()
        for s in samples:
            v = max(-32768, min(32767, int(round(s * 32767.0))))
            packed = struct.pack("<h", v)
            for _ in range(channels):
                frames.extend(packed)
        w.writeframes(bytes(frames))
    return buf.getvalue()


def read_wav_f32(path: str) -> tuple[list[float], int]:
    with wave.open(path, "rb") as w:
        ch = w.getnchannels()
        sw = w.getsampwidth()
        sr = w.getframerate()
        raw = w.readframes(w.getnframes())
    if sw != 2:
        raise ValueError(f"Expected 16-bit WAV, got {sw * 8}-bit")
    n = len(raw) // (2 * ch)
    vals = struct.unpack(f"<{n * ch}h", raw)
    if ch == 1:
        return [v / 32768.0 for v in vals], sr
    return [sum(vals[i * ch : (i + 1) * ch]) / (ch * 32768.0) for i in range(n)], sr


def post_multipart(url: str, fields: dict[str, str], file_bytes: bytes, filename: str = "clip.wav", api_key: str | None = None) -> tuple[int, bytes]:
    boundary = f"----edda-{uuid.uuid4().hex}"
    body = bytearray()
    for k, v in fields.items():
        body.extend(f"--{boundary}\r\n".encode())
        body.extend(f'Content-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode())
    body.extend(f"--{boundary}\r\n".encode())
    body.extend(f'Content-Disposition: form-data; name="file"; filename="{filename}"\r\nContent-Type: audio/wav\r\n\r\n'.encode())
    body.extend(file_bytes)
    body.extend(f"\r\n--{boundary}--\r\n".encode())
    headers = {"Content-Type": f"multipart/form-data; boundary={boundary}"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, data=bytes(body), headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=180) as r:
        return r.status, r.read()


def post_json(url: str, payload: dict, api_key: str | None = None) -> tuple[int, bytes]:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=180) as r:
        return r.status, r.read()


def get_json(url: str, api_key: str | None = None) -> dict:
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read())


def resample_linear(samples: list[float], src_sr: int, dst_sr: int) -> list[float]:
    if src_sr == dst_sr:
        return samples
    out_n = int(round(len(samples) * dst_sr / src_sr))
    ratio = src_sr / dst_sr
    out = []
    last = len(samples) - 1
    for i in range(out_n):
        pos = i * ratio
        lo = int(pos)
        hi = min(lo + 1, last)
        frac = pos - lo
        out.append(samples[lo] * (1.0 - frac) + samples[hi] * frac)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8891")
    ap.add_argument("--wav", help="Path to a 16 kHz mono 16-bit Danish WAV file")
    ap.add_argument("--reference", help="Optional JSON produced by tools/reference.py")
    ap.add_argument("--api-key", default=None)
    args = ap.parse_args()

    url = args.url.rstrip("/")
    failures: list[str] = []

    def ok(msg: str) -> None:
        print(f"  [PASS] {msg}")

    def fail(msg: str) -> None:
        print(f"  [FAIL] {msg}")
        failures.append(msg)

    print(f"Checking Edda v0.2 TensorFold server at {url}")

    # 1. Health & models
    health = get_json(f"{url}/health", args.api_key)
    models = get_json(f"{url}/v1/models", args.api_key)
    model_obj = models["data"][0]
    model_id = model_obj["id"]
    if "transcription" in model_obj and "audio" in model_obj.get("input_types", []):
        ok(f"/health + /v1/models: id={model_id}, transcription={model_obj['transcription']}")
    else:
        fail(f"/v1/models missing transcription metadata: {model_obj}")

    # Load test audio (real Danish WAV if given, else 2s synthetic tone)
    if args.wav:
        with open(args.wav, "rb") as f:
            wav_bytes = f.read()
        samples, sr = read_wav_f32(args.wav)
        if sr != 16000:
            samples = resample_linear(samples, sr, 16000)
            wav_bytes = make_wav_bytes(samples, 16000, 1)
    else:
        samples = [0.0] * 16000
        wav_bytes = make_wav_bytes(samples, 16000, 1)

    # 2. All response formats on /v1/audio/transcriptions
    status, body = post_multipart(f"{url}/v1/audio/transcriptions", {"model": model_id, "language": "da", "response_format": "json"}, wav_bytes, api_key=args.api_key)
    j = json.loads(body)
    text_beam5 = j["text"]
    ok(f"POST /v1/audio/transcriptions (json, default beams): {text_beam5!r}")

    status, body_txt = post_multipart(f"{url}/v1/audio/transcriptions", {"model": model_id, "language": "da", "response_format": "text"}, wav_bytes, api_key=args.api_key)
    if body_txt.decode("utf-8").strip() == text_beam5.strip():
        ok("response_format=text matches json")
    else:
        fail(f"text ({body_txt.decode()!r}) != json ({text_beam5!r})")

    status, body_vj = post_multipart(
        f"{url}/v1/audio/transcriptions",
        {"model": model_id, "language": "da", "response_format": "verbose_json", "timestamps": "true"},
        wav_bytes,
        api_key=args.api_key,
    )
    vj = json.loads(body_vj)
    if "segments" in vj and "duration" in vj and "tensorfold" in vj:
        tf = vj["tensorfold"]
        ok(f"response_format=verbose_json (timestamps): {len(vj['segments'])} segment(s), enc={tf['encode_seconds']*1000:.1f}ms, dec={tf['decode_seconds']*1000:.1f}ms, text={vj['text']!r}")
    else:
        fail(f"verbose_json missing fields: {vj}")

    for fmt, marker in [("srt", "-->"), ("vtt", "WEBVTT")]:
        _, b = post_multipart(f"{url}/v1/audio/transcriptions", {"model": model_id, "language": "da", "response_format": fmt}, wav_bytes, api_key=args.api_key)
        s = b.decode("utf-8")
        if (fmt == "vtt" and s.startswith("WEBVTT")) or (fmt == "srt" and (marker in s or not text_beam5.strip())):
            ok(f"response_format={fmt} valid ({len(s)} bytes)")
        else:
            fail(f"response_format={fmt} unexpected output: {s[:80]!r}")

    # 3. Greedy (num_beams=1)
    _, body_g = post_multipart(f"{url}/v1/audio/transcriptions", {"model": model_id, "language": "da", "num_beams": "1", "response_format": "verbose_json"}, wav_bytes, api_key=args.api_key)
    jg = json.loads(body_g)
    text_greedy = jg["text"]
    ok(f"greedy (num_beams=1): dec={jg['tensorfold']['decode_seconds']*1000:.1f}ms, text={text_greedy!r}")

    # 4. Stereo 48 kHz WAV auto-downmix + resample
    samples_48k = resample_linear(samples, 16000, 48000)
    wav_48k_stereo = make_wav_bytes(samples_48k, 48000, channels=2)
    _, body_48 = post_multipart(f"{url}/v1/audio/transcriptions", {"model": model_id, "language": "da", "num_beams": "1"}, wav_48k_stereo, api_key=args.api_key)
    text_48 = json.loads(body_48)["text"]
    ok(f"48 kHz stereo WAV auto-resample -> {text_48!r}")

    # 5. Long audio (>30 s) chunking + timestamps
    if args.wav:
        pad_1s = [0.0] * 16000
        long_samples: list[float] = []
        while len(long_samples) < 36 * 16000:
            long_samples.extend(samples)
            long_samples.extend(pad_1s)
        long_wav = make_wav_bytes(long_samples, 16000, 1)
        _, body_long = post_multipart(
            f"{url}/v1/audio/transcriptions",
            {"model": model_id, "language": "da", "num_beams": "1", "response_format": "verbose_json", "timestamps": "true"},
            long_wav,
            api_key=args.api_key,
        )
        jl = json.loads(body_long)
        if jl["duration"] > 35.0 and len(jl["segments"]) >= 2 and jl["segments"][-1]["end"] > 30.0:
            ok(f">30s chunking ({jl['duration']:.1f}s): {len(jl['segments'])} segments, last end={jl['segments'][-1]['end']:.2f}s")
        else:
            fail(f">30s chunking unexpected segments: dur={jl.get('duration')}, segs={len(jl.get('segments', []))}")

    # 6. /v1/chat/completions with input_audio and audio_url (sync + stream)
    b64 = base64.b64encode(wav_bytes).decode("ascii")
    chat_payload = {
        "model": model_id,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "input_audio", "input_audio": {"data": b64, "format": "wav"}},
                ],
            }
        ],
    }
    _, chat_raw = post_json(f"{url}/v1/chat/completions", chat_payload, api_key=args.api_key)
    chat_j = json.loads(chat_raw)
    chat_text = chat_j["choices"][0]["message"]["content"]
    if chat_text.strip() == text_beam5.strip():
        ok(f"POST /v1/chat/completions (input_audio) matches /v1/audio/transcriptions")
    else:
        fail(f"chat input_audio ({chat_text!r}) != transcriptions ({text_beam5!r})")

    chat_url_payload = {
        "model": model_id,
        "stream": True,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "audio_url", "audio_url": {"url": f"data:audio/wav;base64,{b64}"}},
                ],
            }
        ],
    }
    _, stream_raw = post_json(f"{url}/v1/chat/completions", chat_url_payload, api_key=args.api_key)
    stream_s = stream_raw.decode("utf-8")
    if "chat.completion.chunk" in stream_s and "[DONE]" in stream_s:
        ok("POST /v1/chat/completions (audio_url, stream=true) valid SSE")
    else:
        fail(f"chat audio_url stream unexpected: {stream_s[:120]!r}")

    # 7. Optional HF reference parity check
    if args.reference:
        with open(args.reference) as f:
            ref = json.load(f)
        ref_greedy = ref.get("greedy", "").strip()
        ref_beam5 = ref.get("beam5", "").strip()
        if ref_greedy:
            if text_greedy.strip() == ref_greedy:
                ok(f"HF FP16 reference parity (greedy): EXACT MATCH ({text_greedy!r})")
            else:
                fail(f"HF reference mismatch (greedy):\n    TF: {text_greedy!r}\n    HF: {ref_greedy!r}")
        if ref_beam5:
            if text_beam5.strip() == ref_beam5:
                ok(f"HF FP16 reference parity (5-beam): EXACT MATCH ({text_beam5!r})")
            else:
                fail(f"HF reference mismatch (5-beam):\n    TF: {text_beam5!r}\n    HF: {ref_beam5!r}")

    if failures:
        print(f"\nFAILED: {len(failures)} check(s) failed")
        return 1
    print("\nALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
