"""Cut each aligned song into clips for every length tier (curriculum training).

Cuts only fall near lyric-line boundaries, at the quietest 20 ms frame there,
so no line is split. A dynamic program picks the cut set whose clip lengths stay
inside the tier's range and closest to its target, preferring quiet cuts.

Audio is never processed beyond slicing: native sample rate, no gain, mono
duplicated to stereo, 3 ms fade only on interior cut edges (at a near-silent
point) to avoid clicks. 24-bit FLAC, or 32-bit float WAV for songs whose
decoded audio exceeds full scale (integer formats would clip them).
Clips with no lyric line are listed in clips.csv as excluded, not written.

Output, per tier:  data/tiers/<tier>/
    <id>_<kk>__<quality>.flac | .wav
    <id>_<kk>__<quality>.lyrics.txt
    <id>_<kk>__<quality>.json        caption etc. (ACE-Step folder layout)
    dataset.json                     Side-Step manifest (metadata + samples)
plus data/tiers/clips.csv summarizing every clip.

    python prep/split.py
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import shutil
from pathlib import Path

import numpy as np
import soundfile as sf

from lyrics import render_lyrics

ROOT = Path(__file__).resolve().parent.parent
DATASET = ROOT / "dataset"
ALIGN = ROOT / "work" / "align"
OUT = ROOT / "data" / "tiers"

# name: (min_s, max_s, target_s). T5 = whole song, split only past 240 s
# (ACE-Step's trainer truncates longer files).
TIERS = {
    "T1_5-10s":   (5, 10, 7.5),
    "T2_10-20s":  (10, 20, 15),
    "T3_20-35s":  (20, 35, 27),
    "T4_30-60s":  (30, 60, 45),
    "T5_full":    (120, 240, 240),
}

INTENSITY = ROOT / "work" / "intensity.json"
# Share of lines that carry an "[Aggressive x]" tag. Below 1 so the tag stays
# optional: untagged lines teach the model to choose on its own.
AGGR_TAG_PROB = 0.5

BASE_CAPTION = "a cappella, solo male rap vocal, no instruments, no beat"
QUALITY_CAPTION = {
    "clean": "clean studio recording",
    "flawed": "artifacted, vocal separation artifacts",
}

# Per-song notes copied into clips.csv / manifests as song_flag. The lyrics are
# verified correct, so alignment problems are never a reason to flag a song.
FLAGGED: dict[str, str] = {}

FRAME = 0.02  # 20 ms energy frames
CUT_WEIGHT = 0.5  # how much a loud cut point costs vs. a length miss


def energy_db(x: np.ndarray, sr: int) -> np.ndarray:
    hop = int(sr * FRAME)
    n = len(x) // hop
    rms = np.sqrt((x[: n * hop].reshape(n, hop) ** 2).mean(1) + 1e-12)
    return 20 * np.log10(rms)


def cut_candidates(lines: list[dict], db: np.ndarray) -> list[tuple[float, float]]:
    """(time, loudness_penalty 0..1) for the quietest frame near each line boundary."""
    floor, peak = np.percentile(db, 5), np.percentile(db, 95)
    cands = []
    for a, b in zip(lines, lines[1:]):
        lo = min(a["end"], b["start"]) - 0.1
        hi = max(a["end"], b["start"]) + 0.1
        # never reach past the middle of either neighbouring line
        lo = max(lo, (a["start"] + a["end"]) / 2)
        hi = min(hi, (b["start"] + b["end"]) / 2)
        i0, i1 = int(lo / FRAME), max(int(lo / FRAME) + 1, int(hi / FRAME))
        seg = db[i0:i1]
        if len(seg) == 0:
            continue
        k = int(np.argmin(seg))
        t = (i0 + k + 0.5) * FRAME
        pen = float(np.clip((seg[k] - floor) / max(peak - floor, 1e-6), 0, 1))
        cands.append((t, pen))
    return cands


def quiet_candidates(lines, db, inside_lines: bool) -> list[tuple[float, float]]:
    """Extra cut points: the quietest frame in every 0.5 s window. Outside lyric
    lines (silences, untranscribed parts) normally; inside lines only as a last
    resort, with +1 penalty so they're used only when nothing else fits."""
    floor, peak = np.percentile(db, 5), np.percentile(db, 95)
    covered = np.zeros(len(db), bool)
    for l in lines:
        covered[int((l["start"] + 0.1) / FRAME): int((l["end"] - 0.1) / FRAME)] = True
    win = int(0.5 / FRAME)
    out = []
    for i0 in range(0, len(db), win):
        idx = np.arange(i0, min(i0 + win, len(db)))
        idx = idx[covered[idx] == inside_lines]
        if len(idx) == 0:
            continue
        k = idx[np.argmin(db[idx])]
        pen = float(np.clip((db[k] - floor) / max(peak - floor, 1e-6), 0, 1))
        out.append(((k + 0.5) * FRAME, pen + (1.0 if inside_lines else 0.0)))
    return out


def plan_cuts(duration: float, cands, lo: float, hi: float, target: float):
    """DP over candidate cuts -> list of (start, end), every clip in [lo, hi].
    A song too short to split into two >= lo clips stays whole even if > hi."""
    if duration <= hi or duration < 2 * lo:
        return [(0.0, duration)]
    pts = [(0.0, 0.0)] + sorted(c for c in cands if 0 < c[0] < duration) + [(duration, 0.0)]
    best = [math.inf] * len(pts)
    prev = [-1] * len(pts)
    best[0] = 0.0
    for j in range(1, len(pts)):
        tj, pj = pts[j]
        for i in range(j - 1, -1, -1):
            L = tj - pts[i][0]
            if L > hi:
                break
            if L < lo or best[i] == math.inf:
                continue
            c = best[i] + ((L - target) / target) ** 2 + CUT_WEIGHT * pj
            if c < best[j]:
                best[j], prev[j] = c, i
    if best[-1] == math.inf:
        raise RuntimeError("no valid segmentation")
    segs, j = [], len(pts) - 1
    while j > 0:
        segs.append((pts[prev[j]][0], pts[j][0]))
        j = prev[j]
    return segs[::-1]


def write_clip(path_stem: Path, audio: np.ndarray, sr: int, fade_in: bool, fade_out: bool,
               float_out: bool) -> str:
    """Write a clip losslessly. Songs whose decoded audio exceeds full scale go
    to 32-bit float WAV (integer formats would hard-clip those peaks); the rest
    to 24-bit FLAC. Returns the file name written."""
    clip = audio.copy()
    n = int(0.003 * sr)
    ramp = np.linspace(0, 1, n, dtype=np.float32)[:, None]
    if fade_in and len(clip) > n:
        clip[:n] *= ramp
    if fade_out and len(clip) > n:
        clip[-n:] *= ramp[::-1]
    if float_out:
        path = path_stem.with_suffix(".wav")
        sf.write(path, clip, sr, subtype="FLOAT", format="WAV")
    else:
        path = path_stem.with_suffix(".flac")
        sf.write(path, clip, sr, subtype="PCM_24", format="FLAC")
    return path.name


def main():
    if OUT.exists():
        shutil.rmtree(OUT)
    summary = []
    songs = [json.loads(p.read_text()) for p in sorted(ALIGN.glob("*.json"))]
    intensity = json.loads(INTENSITY.read_text()) if INTENSITY.exists() else {}
    if not intensity:
        print("note: work/intensity.json missing, so no [Aggressive x] tags (run prep/intensity.py)")

    def clip_tags(name: str, sid: str, clip_lines: list[dict]) -> dict[int, float]:
        """Deterministic ~AGGR_TAG_PROB subset of the clip's scored lines."""
        out = {}
        for l in clip_lines:
            sc = intensity.get(sid, {}).get(str(l["idx"]))
            h = int(hashlib.md5(f"{name}:{l['idx']}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
            if sc is not None and h < AGGR_TAG_PROB:
                out[l["idx"]] = sc
        return out
    assert len(songs) == 41, f"expected 41 aligned songs, found {len(songs)}"

    audio_cache = {}
    for tier, (lo, hi, target) in TIERS.items():
        tdir = OUT / tier
        tdir.mkdir(parents=True)
        samples = []
        for song in songs:
            sid, q = song["id"], song["quality"]
            if sid not in audio_cache:
                x, sr = sf.read(DATASET / song["audio"], dtype="float32", always_2d=True)
                if x.shape[1] == 1:
                    x = np.repeat(x, 2, axis=1)
                audio_cache[sid] = (x, sr, energy_db(x.mean(1), sr), bool(np.abs(x).max() > 1.0))
            x, sr, db, over_full_scale = audio_cache[sid]
            duration = len(x) / sr
            lines = song["lines"]
            base = cut_candidates(lines, db) + quiet_candidates(lines, db, inside_lines=False)
            try:
                segs = plan_cuts(duration, base, lo, hi, target)
            except RuntimeError:
                segs = plan_cuts(duration, base + quiet_candidates(lines, db, True), lo, hi, target)
            def cuts_line(t: float) -> bool:
                return 0 < t < duration and any(l["start"] + 0.1 < t < l["end"] - 0.1 for l in lines)

            for k, (a, b) in enumerate(segs, 1):
                clip_lines = [l for l in lines if a <= (l["start"] + l["end"]) / 2 < b]
                name = f"{sid}_{k:02d}__{q}"
                scores = [l["score"] for l in clip_lines if l.get("score") is not None]
                row = {
                    "tier": tier, "clip": name, "song_id": sid, "quality": q,
                    "start": round(a, 3), "end": round(b, 3), "duration": round(b - a, 3),
                    "lines": len(clip_lines),
                    "line_idx": f"{clip_lines[0]['idx']}-{clip_lines[-1]['idx']}" if clip_lines else "",
                    "align_score": round(float(np.mean(scores)), 3) if scores else "",
                    "cuts_through_line": int(cuts_line(a) or cuts_line(b)),
                    "song_flag": FLAGGED.get(sid, ""),
                    "file": "", "excluded": "",
                }
                summary.append(row)
                if not clip_lines:
                    # silence or untranscribed sound: no lyrics to train on
                    row["excluded"] = "no lyric line in clip"
                    continue
                lyrics = render_lyrics(clip_lines, clip_tags(name, sid, clip_lines))
                caption = f"{BASE_CAPTION}, {QUALITY_CAPTION[q]}"
                fname = write_clip(tdir / name, x[int(a * sr): int(b * sr)], sr,
                                   fade_in=a > 0, fade_out=b < duration, float_out=over_full_scale)
                row["file"] = fname
                (tdir / f"{name}.lyrics.txt").write_text(lyrics, encoding="utf-8")
                (tdir / f"{name}.json").write_text(json.dumps(
                    {"caption": caption, "language": "en"}, indent=1))
                samples.append({
                    "id": name, "audio_path": f"./{fname}", "caption": caption,
                    "genre": "hip hop", "lyrics": lyrics, "language": "en",
                    "duration": round(b - a, 3), "is_instrumental": False,
                    "quality": q, "song_id": sid,
                    "cuts_through_line": row["cuts_through_line"],
                    "song_flag": row["song_flag"],
                })
        (tdir / "dataset.json").write_text(json.dumps({
            "metadata": {"name": f"acapella_{tier}", "num_samples": len(samples),
                         "all_instrumental": False},
            "samples": samples,
        }, indent=1))
        durs = [s["duration"] for s in samples]
        print(f"{tier:10s} clips={len(samples):4d}  min={min(durs):5.1f}s  "
              f"median={np.median(durs):5.1f}s  max={max(durs):6.1f}s  total={sum(durs)/60:5.1f} min")

    with open(OUT / "clips.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summary[0]))
        w.writeheader(); w.writerows(summary)


if __name__ == "__main__":
    main()
