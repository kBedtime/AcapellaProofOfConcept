"""Score every aligned lyric line for aggressiveness, from -1 (calmest) to +1.

There's no ground truth, so the score is a fixed recipe over what changes
when a rapper goes harder, measured on that line's sung frames only:

  loudness     RMS level, relative to the song's median (mastering differs
               per song, so only the within-song part counts)
  brightness   spectral centroid       \\  shouting pushes energy upward;
  edge         energy share 2-8 kHz    /  half absolute, half within-song
  pitch        median F0 (semitones)   -  voices rise when pushed; half/half
  rate         vowel groups per second -  faster, denser delivery

Each feature is z-scored over all lines in the dataset, combined with
WEIGHTS, then ranked: the score is the line's percentile mapped to [-1, 1]
and rounded to 0.1. Ranking makes the scale even (0.0 = median line) and
robust to outliers.

The model learns the tag through the ordinary diffusion loss: the label was
measured from the same audio it learns to reproduce. Check it registered by
generating one line at different values and re-scoring the outputs with
score_audio() (infer/generate.py --aggr-check does this).

Output: work/intensity.json  {"<id>": {"<line idx>": score, ...}, "_features": ...}

    python prep/intensity.py                  # score the dataset's lines
    python prep/intensity.py --score <dir>    # check generated takes (see below)

--score reads <dir>/manifest.csv from infer/generate.py --aggr, measures each
take with the same features (whole take, no song-relative part), z-scores them
within the set, and reports whether measured aggressiveness rises with the
requested value (Spearman rank correlation, per seed and overall).
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
DATASET = ROOT / "dataset"
ALIGN = ROOT / "work" / "align"
OUT = ROOT / "work" / "intensity.json"

WEIGHTS = {"loudness": 0.35, "brightness": 0.15, "edge": 0.15, "pitch": 0.2, "rate": 0.15}
HOP_S, WIN = 0.01, 2048
SILENCE_DB = 35.0


def frame_features(x: np.ndarray, sr: int) -> dict[str, np.ndarray]:
    """Per-10 ms frame: level (dB), centroid (log Hz), 2-8 kHz share, F0 (semitones)."""
    import librosa
    hop = int(sr * HOP_S)
    S = np.abs(librosa.stft(x, n_fft=WIN, hop_length=hop, center=True)) ** 2
    freqs = librosa.fft_frequencies(sr=sr, n_fft=WIN)
    total = S[(freqs >= 80) & (freqs <= 8000)].sum(0) + 1e-12
    edge = S[(freqs >= 2000) & (freqs <= 8000)].sum(0) / total
    centroid = (freqs[:, None] * S).sum(0) / (S.sum(0) + 1e-12)
    level = 10 * np.log10(S.sum(0) / WIN + 1e-12)
    f0 = librosa.yin(x, fmin=70, fmax=900, sr=sr, frame_length=WIN, hop_length=hop)
    n = min(S.shape[1], len(f0))
    return {"level": level[:n], "centroid": np.log(centroid[:n] + 1.0), "edge": edge[:n],
            "f0": 12 * np.log2(f0[:n] / 55.0)}


def vowel_groups(text: str) -> int:
    t = re.sub(r"\*[^*]+\*|\[[^\]]*\]", " ", text.lower())
    return max(1, len(re.findall(r"[aeiouy]+", t)))


def line_features(song: dict) -> list[dict]:
    x, sr = sf.read(DATASET / song["audio"], dtype="float32", always_2d=True)
    ff = frame_features(x.mean(1), sr)
    voiced = ff["level"] > np.percentile(ff["level"], 95) - SILENCE_DB
    song_med = {k: float(np.median(v[voiced])) for k, v in ff.items()}
    rows = []
    for l in song["lines"]:
        a, b = int(l["start"] / HOP_S), int(l["end"] / HOP_S)
        m = np.zeros(len(voiced), bool); m[a:b] = True; m &= voiced
        dur = max(l["end"] - l["start"], 0.2)
        if m.sum() < 5 or l.get("interpolated"):
            rows.append(None)
            continue
        med = {k: float(np.median(v[m])) for k, v in ff.items()}
        rows.append({
            "loudness_rel": med["level"] - song_med["level"],
            "brightness_abs": med["centroid"], "brightness_rel": med["centroid"] - song_med["centroid"],
            "edge_abs": med["edge"], "edge_rel": med["edge"] - song_med["edge"],
            "pitch_abs": med["f0"], "pitch_rel": med["f0"] - song_med["f0"],
            "rate": vowel_groups(l["text"]) / dur,
        })
    return rows


def combine(feats: list[dict]) -> np.ndarray:
    keys = feats[0].keys()
    M = {k: np.array([f[k] for f in feats]) for k in keys}
    z = {k: (v - v.mean()) / (v.std() + 1e-9) for k, v in M.items()}
    comp = (WEIGHTS["loudness"] * z["loudness_rel"]
            + WEIGHTS["brightness"] * 0.5 * (z["brightness_abs"] + z["brightness_rel"])
            + WEIGHTS["edge"] * 0.5 * (z["edge_abs"] + z["edge_rel"])
            + WEIGHTS["pitch"] * 0.5 * (z["pitch_abs"] + z["pitch_rel"])
            + WEIGHTS["rate"] * z["rate"])
    ranks = comp.argsort().argsort() / max(1, len(comp) - 1)
    return np.round(2 * ranks - 1, 1) + 0.0  # +0.0 turns -0.0 into 0.0


def score_takes(folder: Path) -> None:
    import csv
    rows = [r for r in csv.DictReader(open(folder / "manifest.csv")) if r.get("aggr", "") != ""]
    if not rows:
        sys.exit("no rows with an aggr value in manifest.csv (generate with --aggr)")
    feats = []
    for r in rows:
        x, sr = sf.read(folder / r["file"], dtype="float32", always_2d=True)
        ff = frame_features(x.mean(1), sr)
        v = ff["level"] > np.percentile(ff["level"], 95) - SILENCE_DB
        feats.append({k: float(np.median(ff[k][v])) for k in ("level", "centroid", "edge", "f0")})
    M = {k: np.array([f[k] for f in feats]) for k in feats[0]}
    z = {k: (a - a.mean()) / (a.std() + 1e-9) for k, a in M.items()}
    w = WEIGHTS["loudness"] + WEIGHTS["brightness"] + WEIGHTS["edge"] + WEIGHTS["pitch"]
    measured = (WEIGHTS["loudness"] * z["level"] + WEIGHTS["brightness"] * z["centroid"]
                + WEIGHTS["edge"] * z["edge"] + WEIGHTS["pitch"] * z["f0"]) / w
    req = np.array([float(r["aggr"]) for r in rows])

    def spearman(a, b):
        ra, rb = a.argsort().argsort(), b.argsort().argsort()
        return float(np.corrcoef(ra, rb)[0, 1]) if len(a) > 2 else float("nan")

    print(f"{'file':55s} requested  measured")
    for r, m in sorted(zip(rows, measured), key=lambda t: (t[0]["seed"], float(t[0]["aggr"]))):
        print(f"{r['file'][:55]:55s} {float(r['aggr']):+.1f}     {m:+.2f}")
    for seed in sorted({r["seed"] for r in rows}):
        idx = [i for i, r in enumerate(rows) if r["seed"] == seed]
        print(f"seed {seed}: spearman={spearman(req[idx], measured[idx]):+.2f}")
    rho = spearman(req, measured)
    print(f"overall spearman={rho:+.2f}  (near +1: the tag registers; near 0: it doesn't)")


def main():
    if len(sys.argv) > 2 and sys.argv[1] == "--score":
        return score_takes(Path(sys.argv[2]))
    songs = [json.loads(p.read_text()) for p in sorted(ALIGN.glob("*.json"))]
    per_song = {s["id"]: line_features(s) for s in songs}
    flat = [(sid, i, f) for sid, rows in per_song.items() for i, f in enumerate(rows) if f]
    scores = combine([f for _, _, f in flat])
    out: dict = {sid: {} for sid in per_song}
    for (sid, i, f), sc in zip(flat, scores):
        out[sid][str(i)] = float(sc)
    out["_features"] = {f"{sid}:{i}": {k: round(v, 4) for k, v in f.items()} for sid, i, f in flat}
    OUT.write_text(json.dumps(out, indent=0))
    # for spot-checking by ear: open the song, jump to start, listen
    with open(OUT.with_name("intensity_review.csv"), "w", newline="") as fh:
        import csv
        w = csv.writer(fh)
        w.writerow(["score", "song_id", "line_idx", "start", "end", "text"])
        sl = {(s["id"], l["idx"]): l for s in songs for l in s["lines"]}
        for k in np.argsort(scores):
            sid, i, _ = flat[k]; l = sl[(sid, i)]
            w.writerow([f"{scores[k]:+.1f}", sid, i, l["start"], l["end"], l["text"]])
    unscored = sum(r is None for rows in per_song.values() for r in rows)
    print(f"scored {len(flat)} lines, {unscored} unscored (too little sung audio / interpolated)")
    order = np.argsort(scores)
    lines = {(s["id"], l["idx"]): l["text"] for s in songs for l in s["lines"]}
    print("calmest:");  [print(f"  {scores[k]:+.1f} {flat[k][0]}:{flat[k][1]}  {lines[(flat[k][0], flat[k][1])][:70]}") for k in order[:6]]
    print("most aggressive:"); [print(f"  {scores[k]:+.1f} {flat[k][0]}:{flat[k][1]}  {lines[(flat[k][0], flat[k][1])][:70]}") for k in order[-6:]]


if __name__ == "__main__":
    main()
