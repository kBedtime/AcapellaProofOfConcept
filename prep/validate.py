"""Check the tier output against the source dataset. Run after split.py.

Checks, per tier:
  - clips cover every song end to end, with no gaps or overlaps
  - every lyric line lands in exactly one clip
  - manifest entries point at existing files; lyric text matches the .lyrics.txt
  - excluded clips are not in the manifest
  - every kept clip equals the source audio sample for sample
    (ignoring the 3 ms fades at interior cuts)

Exit code 1 on any problem.

    python prep/validate.py
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
TIERS = ROOT / "data" / "tiers"
ALIGN = ROOT / "work" / "align"
DATASET = ROOT / "dataset"
TOL = 2e-7  # just over one 24-bit step


def main() -> int:
    rows = list(csv.DictReader(open(TIERS / "clips.csv")))
    songs = {json.loads(p.read_text())["id"]: json.loads(p.read_text()) for p in ALIGN.glob("*.json")}
    problems: list[tuple] = []
    sources: dict[str, tuple[np.ndarray, int]] = {}
    worst = 0.0

    for tier in sorted({r["tier"] for r in rows}):
        R = [r for r in rows if r["tier"] == tier]
        manifest = json.loads((TIERS / tier / "dataset.json").read_text())
        ids = {s["id"] for s in manifest["samples"]}

        for sid, song in songs.items():
            rs = sorted((r for r in R if r["song_id"] == sid), key=lambda r: float(r["start"]))
            if abs(float(rs[0]["start"])) > 1e-6 or abs(float(rs[-1]["end"]) - song["duration"]) > 0.01:
                problems.append((tier, sid, "clips don't span the whole song"))
            if any(abs(float(a["end"]) - float(b["start"])) > 1e-6 for a, b in zip(rs, rs[1:])):
                problems.append((tier, sid, "gap or overlap between clips"))
            if sum(int(r["lines"]) for r in rs) != len(song["lines"]):
                problems.append((tier, sid, "lyric lines lost or duplicated"))

            if sid not in sources:
                x, sr = sf.read(DATASET / song["audio"], dtype="float32", always_2d=True)
                sources[sid] = (np.repeat(x, 2, axis=1) if x.shape[1] == 1 else x, sr)
            src, sr = sources[sid]
            n = int(0.003 * sr) + 1
            for r in rs:
                if r["excluded"]:
                    if r["clip"] in ids:
                        problems.append((tier, r["clip"], "excluded clip is in manifest"))
                    continue
                y, sr2 = sf.read(TIERS / tier / r["file"], dtype="float32", always_2d=True)
                if sr2 != sr:
                    problems.append((tier, r["clip"], "sample rate changed"))
                    continue
                if len(y) <= 2 * n:
                    continue
                # csv times are rounded to 1 ms, so search the exact sample offset
                a0 = int(round(float(r["start"]) * sr))
                err = min(np.abs(y[n:-n] - src[a + n:a + len(y) - n]).max()
                          for a in range(max(0, a0 - 30), a0 + 31) if a + len(y) <= len(src))
                worst = max(worst, err)
                if err > TOL:
                    problems.append((tier, r["clip"], f"audio differs from source ({err:.2e})"))

        for s in manifest["samples"]:
            if not (TIERS / tier / s["audio_path"]).exists():
                problems.append((tier, s["id"], "manifest audio missing"))
            elif (TIERS / tier / f"{s['id']}.lyrics.txt").read_text(encoding="utf-8") != s["lyrics"]:
                problems.append((tier, s["id"], "manifest lyrics differ from .lyrics.txt"))

        kept = len(manifest["samples"])
        print(f"{tier:10s} kept={kept:4d}  excluded={sum(bool(r['excluded']) for r in R):3d}  "
              f"cuts_through_line={sum(r['cuts_through_line'] == '1' and not r['excluded'] for r in R):3d}")

    print(f"max sample error vs source: {worst:.2e}")
    for p in problems:
        print("PROBLEM", *p)
    print("OK" if not problems else f"{len(problems)} problems")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
