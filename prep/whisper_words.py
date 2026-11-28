"""Transcribe every song with Whisper and keep word timestamps (GPU job: run on the A100).

align.py uses these words as anchors: runs of lyric words that Whisper heard
in order pin the alignment, so lines can't drift (e.g. a sung chorus being
pushed into trailing silence). Whisper handles singing far better than the
MMS speech aligner, but its timestamps are only approximate, so MMS still
does the fine timing between anchors.

Output: work/whisper/<id>.json   [{"text", "start", "end"}, ...]

    python prep/whisper_words.py                   # all songs, skips cached
    python prep/whisper_words.py --ids 026 --force
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
sys.modules.setdefault("torchcodec", None)  # transformers must not decode audio itself

import torch
import torchaudio.functional as AF
import soundfile as sf

from align import find_songs

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "work" / "whisper"
MODEL = "openai/whisper-large-v3"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", nargs="*")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--batch-size", type=int, default=None,
                    help="chunks per batch (default: auto from VRAM: 2 on <=24 GB, 8 on >=40 GB)")
    args = ap.parse_args()

    if not torch.cuda.is_available():
        sys.exit("whisper_words.py needs a CUDA GPU (it runs Whisper large).")

    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1024**3
    batch_size = args.batch_size if args.batch_size is not None else (4 if vram_gb >= 32 else 1)
    print(f"Whisper {args.model} | VRAM={vram_gb:.1f} GB | batch_size={batch_size} | num_beams=1", flush=True)

    from transformers import pipeline
    pipe = pipeline("automatic-speech-recognition", model=args.model,
                    device="cuda", dtype=torch.float16)
    OUT.mkdir(parents=True, exist_ok=True)

    for song in find_songs():
        if args.ids and song["id"] not in args.ids:
            continue
        dst = OUT / f"{song['id']}.json"
        if dst.exists() and not args.force:
            continue
        x, sr = sf.read(song["audio"], dtype="float32", always_2d=True)
        wav = AF.resample(torch.from_numpy(x.mean(1)), sr, 16000).numpy()
        with torch.inference_mode():
            out = pipe({"raw": wav, "sampling_rate": 16000}, chunk_length_s=30,
                       batch_size=batch_size, return_timestamps="word",
                       generate_kwargs={"language": "en", "task": "transcribe", "num_beams": 1})
        words = []
        for c in out["chunks"]:
            s, e = c["timestamp"]
            if s is None:
                continue
            words.append({"text": c["text"].strip(), "start": round(float(s), 3),
                          "end": round(float(e if e is not None else s), 3)})
        dst.write_text(json.dumps(words, indent=0))
        print(f"{song['id']}: {len(words)} words", flush=True)
        del out
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
