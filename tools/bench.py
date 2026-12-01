#!/usr/bin/env python3
"""Benchmark Edda v0.2 TensorFold transcription latency and real-time factor (xRT)."""
import argparse
import io
import json
import statistics
import struct
import time
import urllib.request
import uuid
import wave


def post_multipart(url: str, fields: dict[str, str], file_bytes: bytes) -> dict:
    boundary = f"----bench-{uuid.uuid4().hex}"
    body = bytearray()
    for k, v in fields.items():
        body.extend(f"--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n".encode())
    body.extend(f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"clip.wav\"\r\nContent-Type: audio/wav\r\n\r\n".encode())
    body.extend(file_bytes)
    body.extend(f"\r\n--{boundary}--\r\n".encode())
    req = urllib.request.Request(
        url,
        data=bytes(body),
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.loads(r.read())


def make_repeated_wav(wav_path: str, target_seconds: float) -> tuple[bytes, float]:
    with wave.open(wav_path, "rb") as w:
        assert w.getframerate() == 16000 and w.getsampwidth() == 2 and w.getnchannels() == 1
        raw = w.readframes(w.getnframes())
    src_samples = len(raw) // 2
    target_samples = int(round(target_seconds * 16000))
    out = bytearray()
    gap = b"\x00\x00" * 4000  # 0.25s pause between repeats
    while len(out) // 2 < target_samples:
        out.extend(raw)
        if len(out) // 2 < target_samples:
            out.extend(gap)
    out = out[: target_samples * 2]
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(bytes(out))
    return buf.getvalue(), target_samples / 16000.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8891")
    ap.add_argument("--wav", required=True, help="Base 16 kHz mono 16-bit Danish WAV file")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    url = args.url.rstrip("/")
    with urllib.request.urlopen(f"{url}/v1/models", timeout=15) as r:
        model_info = json.loads(r.read())["data"][0]
    model_id = model_info["id"]

    with open(args.wav, "rb") as f:
        orig_bytes = f.read()
    with wave.open(args.wav, "rb") as w:
        orig_dur = w.getnframes() / w.getframerate()

    clip_30s, dur_30s = make_repeated_wav(args.wav, 30.0)
    clip_60s, dur_60s = make_repeated_wav(args.wav, 60.0)

    cases = [
        ("short", orig_bytes, orig_dur),
        ("30s", clip_30s, dur_30s),
        ("60s", clip_60s, dur_60s),
    ]

    # Warmup
    post_multipart(f"{url}/v1/audio/transcriptions", {"model": model_id, "language": "da", "num_beams": "1", "response_format": "verbose_json"}, orig_bytes)
    post_multipart(f"{url}/v1/audio/transcriptions", {"model": model_id, "language": "da", "num_beams": "5", "response_format": "verbose_json"}, orig_bytes)

    results = []
    print(f"Benchmarking {model_id} at {url} (median of {args.runs} runs)")
    print(f"{'Clip':<8} {'Audio':>7} {'Beams':>5} {'Wall':>8} {'Encode':>8} {'Decode':>8} {'xRT':>8} {'Tokens':>7}")
    for name, wav_data, dur in cases:
        for beams in (1, 5):
            walls, encs, decs, toks = [], [], [], []
            for _ in range(args.runs):
                t0 = time.perf_counter()
                res = post_multipart(
                    f"{url}/v1/audio/transcriptions",
                    {"model": model_id, "language": "da", "num_beams": str(beams), "response_format": "verbose_json"},
                    wav_data,
                )
                walls.append(time.perf_counter() - t0)
                tf = res["tensorfold"]
                encs.append(tf["encode_seconds"])
                decs.append(tf["decode_seconds"])
                toks.append(sum(len(s["tokens"]) for s in res.get("segments", [])))
            w_med = statistics.median(walls)
            e_med = statistics.median(encs)
            d_med = statistics.median(decs)
            xrt = dur / w_med
            t_med = int(statistics.median(toks))
            print(f"{name:<8} {dur:>6.1f}s {beams:>5d} {w_med*1000:>7.1f}ms {e_med*1000:>7.1f}ms {d_med*1000:>7.1f}ms {xrt:>7.1f}x {t_med:>7d}")
            results.append({
                "clip": name, "audio_seconds": dur, "beams": beams,
                "wall_ms": round(w_med * 1000, 2), "encode_ms": round(e_med * 1000, 2),
                "decode_ms": round(d_med * 1000, 2), "xrt": round(xrt, 2), "tokens": t_med,
            })

    if args.out:
        with open(args.out, "w") as f:
            json.dump({"model": model_id, "info": model_info, "results": results}, f, indent=2)


if __name__ == "__main__":
    main()
