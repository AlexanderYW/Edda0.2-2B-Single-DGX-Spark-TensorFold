#!/usr/bin/env python3
"""Generate Hugging Face transformers FP16 reference transcripts for Edda v0.2 (large, turbo, duo)."""
import argparse
import json
import struct
import wave

import numpy as np
import torch
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, WhisperForConditionalGeneration


def load_wav_16k(path: str) -> np.ndarray:
    with wave.open(path, "rb") as w:
        assert w.getframerate() == 16000, f"Expected 16 kHz WAV, got {w.getframerate()}"
        assert w.getsampwidth() == 2, f"Expected 16-bit PCM WAV"
        ch = w.getnchannels()
        raw = w.readframes(w.getnframes())
    arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if ch > 1:
        arr = arr.reshape(-1, ch).mean(axis=1)
    return arr


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="Local snapshot directory or HF model id")
    ap.add_argument("--wav", required=True, help="Path to 16 kHz mono 16-bit WAV file")
    ap.add_argument("--out", required=True, help="Output JSON path")
    ap.add_argument("--language", default="da")
    args = ap.parse_args()

    audio = load_wav_16k(args.wav)
    with open(f"{args.model}/config.json") as f:
        cfg = json.load(f)
    is_duo = cfg.get("model_type") == "edda_duo"

    proc = AutoProcessor.from_pretrained(args.model)
    if is_duo:
        model = AutoModelForSpeechSeq2Seq.from_pretrained(
            args.model, torch_dtype=torch.float16, trust_remote_code=True
        ).to("cuda").eval()
    else:
        model = WhisperForConditionalGeneration.from_pretrained(
            args.model, torch_dtype=torch.float16
        ).to("cuda").eval()

    feats = proc.feature_extractor(audio, sampling_rate=16000, return_tensors="pt").input_features.to("cuda", torch.float16)

    with torch.no_grad():
        ids_g = model.generate(feats, language=args.language, task="transcribe", num_beams=1)
        ids_b5 = model.generate(feats, language=args.language, task="transcribe", num_beams=5)
        ids_ts = model.generate(feats, language=args.language, task="transcribe", num_beams=1, return_timestamps=True)

    res = {
        "model": args.model,
        "is_duo": is_duo,
        "language": args.language,
        "duration": len(audio) / 16000.0,
        "greedy": proc.tokenizer.batch_decode(ids_g, skip_special_tokens=True)[0].strip(),
        "beam5": proc.tokenizer.batch_decode(ids_b5, skip_special_tokens=True)[0].strip(),
        "greedy_timestamps_text": proc.tokenizer.batch_decode(ids_ts, skip_special_tokens=True)[0].strip(),
        "greedy_ids": ids_g[0].tolist(),
        "beam5_ids": ids_b5[0].tolist(),
    }
    with open(args.out, "w") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    print(json.dumps({k: v for k, v in res.items() if not k.endswith("_ids")}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
