"""Forced-align each song's lyrics to its audio (word + line timings).

Two models, each doing what it's good at:

1. Whisper (prep/whisper_words.py, run first, GPU) transcribes the song.
   Its words are matched to the known lyrics; every run of >= MIN_RUN lyric
   words heard in order becomes an anchor (lyric word index -> time). Whisper
   copes with singing, so anchors stop lines drifting, e.g. a sung chorus
   being parked in trailing silence.
2. MMS_FA (torchaudio's wav2vec2 CTC aligner) does the precise timing, run
   separately on each stretch between consecutive anchors, so no word can
   leave its stretch.

MMS constraints, all stretches:
  - no wildcard token: MMS's "*" matches any audio for free, so it would let
    words be squeezed together while the wildcard takes real singing;
  - letters are banned in silent frames (more than SILENCE_DB below the
    song's 95th-percentile loudness), so words can't land in silence;
  - blank is penalized by BLANK_PENALTY in voiced frames, so words spread
    over sung audio instead of bunching.

Songs without a Whisper file are aligned in one piece (MMS only); the output
records which mode was used. The lyrics are verified correct, so a bad
alignment is always an aligner problem.

Output: work/align/<id>.json  (cached; --force to redo)

    python prep/align.py                 # all songs
    python prep/align.py --ids 001 017   # some songs
"""
from __future__ import annotations

import argparse
import difflib
import json
import re
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio
import torchaudio.functional as AF

from lyrics import align_words, parse_lyrics

ROOT = Path(__file__).resolve().parent.parent
DATASET = ROOT / "dataset"
OUT = ROOT / "work" / "align"
EMIT = ROOT / "work" / "emissions"
WHISPER = ROOT / "work" / "whisper"

SILENCE_DB = 35.0
BLANK_PENALTY = 1.0
MIN_RUN = 3            # lyric words Whisper must hear in a row to make an anchor
ANCHOR_MARGIN = 0.25   # s; stretch boundary sits this far before the anchor word
FRAME_S = 0.02         # wav2vec2 frame hop at 16 kHz

AUDIO_RE = re.compile(r"^(\d{3})__(clean|flawed)\.(mp3|wav|flac)$")


def find_songs() -> list[dict]:
    songs = []
    for p in sorted(DATASET.iterdir()):
        m = AUDIO_RE.match(p.name)
        if m:
            lyr = DATASET / f"{m.group(1)}.txt"
            assert lyr.exists(), f"missing lyrics for {p.name}"
            songs.append({"id": m.group(1), "quality": m.group(2), "audio": p, "lyrics": lyr})
    return songs


def load_16k_mono(path: Path) -> tuple[torch.Tensor, float]:
    data, sr = sf.read(path, dtype="float32", always_2d=True)
    wav = torch.from_numpy(data.mean(axis=1))
    duration = len(wav) / sr
    return AF.resample(wav, sr, 16000), duration


@torch.inference_mode()
def emissions(model, wav: torch.Tensor, device: str, win_s=30.0, pad_s=1.0) -> torch.Tensor:
    """Chunked emission so long songs don't blow up attention memory.
    Each window gets pad_s of context on both sides; only the centre is kept."""
    sr = 16000
    win, pad = int(win_s * sr), int(pad_s * sr)
    hop_samples = 320
    parts = []
    for start in range(0, len(wav), win):
        a, b = max(0, start - pad), min(len(wav), start + win + pad)
        em, _ = model(wav[a:b].unsqueeze(0).to(device))
        em = torch.log_softmax(em, dim=-1)[0].cpu()
        skip_l = (start - a) // hop_samples
        keep = min(win, len(wav) - start) // hop_samples
        parts.append(em[skip_l: skip_l + keep])
    return torch.cat(parts)


def frame_voiced(wav: torch.Tensor, n_frames: int) -> np.ndarray:
    """Voiced/silent per wav2vec2 frame (20 ms hop, 25 ms window at 16 kHz)."""
    x = wav.numpy()
    db = np.array([20 * np.log10(np.sqrt(np.mean(x[i * 320: i * 320 + 400] ** 2)) + 1e-9)
                   for i in range(n_frames)])
    return db > np.percentile(db, 95) - SILENCE_DB


# ---------------------------------------------------------------- anchors

def whisper_anchors(lyric_words: list[str], whisper: list[dict], charset: set[str]) -> list[dict]:
    """Match Whisper's words to the lyric words. Returns one anchor per matched
    run: {"word": first lyric word index, "time": its start, "end_word": index
    after the run, "end_time": end of the run's last word, "run": length}, in
    increasing order of both index and time."""
    heard, starts, ends = [], [], []
    for w in whisper:
        for tok in align_words(w["text"], charset):
            heard.append(tok); starts.append(w["start"]); ends.append(w["end"])
    sm = difflib.SequenceMatcher(None, lyric_words, heard, autojunk=False)
    anchors = []
    for blk in sm.get_matching_blocks():
        if blk.size >= MIN_RUN:
            anchors.append({"word": blk.a, "time": starts[blk.b], "run": blk.size,
                            "end_word": blk.a + blk.size,
                            "end_time": max(ends[blk.b + blk.size - 1], starts[blk.b + blk.size - 1])})
    # keep strictly increasing in time (Whisper chunk seams can misorder)
    clean = []
    for a in anchors:
        if not clean or a["time"] > clean[-1]["time"]:
            clean.append(a)
    return clean


# ---------------------------------------------------------------- MMS

def mms_align(em_c: torch.Tensor, tokens: list[int]):
    ali, _ = AF.forced_align(em_c.unsqueeze(0), torch.tensor([tokens], dtype=torch.int32), blank=0)
    return ali[0]


def stretches(anchors: list[dict], n_words: int, n_frames: int, word_chars: list[int]):
    """(first_word, end_word, first_frame, end_frame) per stretch. Each matched
    run is its own stretch, confined to Whisper's window for it (+- margin);
    unmatched words fill the stretches between runs. Boundaries that leave a
    stretch too few frames for its letters are dropped."""
    bounds = [(0, 0)]
    for a in anchors:
        for w, t in ((a["word"], a["time"] - ANCHOR_MARGIN), (a["end_word"], a["end_time"] + ANCHOR_MARGIN)):
            f = min(n_frames - 1, int(max(0.0, t) / FRAME_S))
            if 0 < w < n_words and w > bounds[-1][0] and f > bounds[-1][1]:
                bounds.append((w, f))
    bounds.append((n_words, n_frames))

    def chars(i, j):
        return sum(word_chars[i:j])

    ok = True
    while ok:  # merge until every stretch has room (CTC needs >= 1 frame per letter, plus repeats)
        ok = False
        for k in range(len(bounds) - 1):
            (w0, f0), (w1, f1) = bounds[k], bounds[k + 1]
            if (f1 - f0) < 2 * chars(w0, w1) + 2 and 0 < k + 1 < len(bounds) - 1:
                del bounds[k + 1]
                ok = True
                break
    return [(bounds[k][0], bounds[k + 1][0], bounds[k][1], bounds[k + 1][1]) for k in range(len(bounds) - 1)]


def alignment_quality(lines: list[dict], voiced: np.ndarray, spf: float) -> dict:
    in_line = np.zeros(len(voiced), bool)
    silent_lines = 0
    for l in lines:
        a, b = int(l["start"] / spf), max(int(l["start"] / spf) + 1, int(l["end"] / spf))
        in_line[a:b] = True
        if not l.get("interpolated") and voiced[a:b].mean() < 0.5:
            silent_lines += 1
    return {
        "voiced_in_lines": round(float(voiced[in_line].mean()), 3),     # line time that is sung
        "lines_cover_voice": round(float(in_line[voiced].mean()), 3),   # sung time inside lines
        "silent_lines": silent_lines,                                    # lines mostly in silence
    }


def align_song(song: dict, model, dictionary: dict, device: str,
               blank_penalty: float = BLANK_PENALTY, use_whisper: bool = True) -> dict:
    charset = {c for c in dictionary if len(c) == 1}
    lines = parse_lyrics(song["lyrics"].read_text(encoding="utf-8", errors="replace"), charset)
    wav, duration = load_16k_mono(song["audio"])
    cache = EMIT / f"{song['id']}.pt"
    if cache.exists():
        em = torch.load(cache)
    else:
        em = emissions(model, wav, device)
        EMIT.mkdir(parents=True, exist_ok=True)
        torch.save(em, cache)
    spf = (len(wav) / 16000) / em.shape[0]
    voiced = frame_voiced(wav, em.shape[0])

    words, owner = [], []
    for ln in lines:
        for w in ln.words:
            words.append(w); owner.append(ln.idx)
    word_chars = [len(w) for w in words]

    wfile = WHISPER / f"{song['id']}.json"
    anchors = []
    if use_whisper and wfile.exists():
        anchors = whisper_anchors(words, json.loads(wfile.read_text()), charset)

    v = torch.from_numpy(voiced)
    em_c = em.clone()
    em_c[~v, 1:] -= 30.0
    em_c[v, 0] -= blank_penalty

    word_info = []
    segs = stretches(anchors, len(words), em.shape[0], word_chars)
    for w0, w1, f0, f1 in segs:
        if w1 <= w0:
            continue
        toks = [dictionary[c] for w in words[w0:w1] for c in w]
        ali = mms_align(em_c[f0:f1], toks)
        scores = em[f0:f1].gather(1, ali.long().unsqueeze(1)).squeeze(1).exp()
        spans = AF.merge_tokens(ali, scores)
        assert len(spans) == len(toks), (song["id"], len(spans), len(toks))
        i = 0
        for k in range(w0, w1):
            ss = spans[i:i + word_chars[k]]; i += word_chars[k]
            word_info.append({
                "line": owner[k], "word": words[k],
                "start": round((f0 + ss[0].start) * spf, 3),
                "end": round((f0 + ss[-1].end) * spf, 3),
                "score": round(float(np.mean([s.score for s in ss])), 3),
            })

    # how far MMS landed from Whisper on the anchor words (sanity check)
    starts = [w["start"] for w in word_info]
    drift = [abs(starts[a["word"]] - a["time"]) for a in anchors if a["word"] < len(starts)]

    out_lines = []
    for ln in lines:
        ws = [w for w in word_info if w["line"] == ln.idx]
        out_lines.append({
            "idx": ln.idx, "text": ln.text, "section": ln.section,
            "start": ws[0]["start"] if ws else None,
            "end": ws[-1]["end"] if ws else None,
            "score": round(float(np.mean([w["score"] for w in ws])), 3) if ws else None,
        })
    interpolate_missing(out_lines, duration)
    matched = sum(a["run"] for a in anchors)
    return {"id": song["id"], "quality": song["quality"], "audio": song["audio"].name,
            "duration": round(duration, 3),
            "alignment": {
                "mode": "whisper+mms" if anchors else "mms",
                "anchors": len(anchors), "stretches": len(segs),
                "words_heard_by_whisper": round(matched / max(1, len(words)), 3),
                "anchor_drift_median_s": round(float(np.median(drift)), 3) if drift else None,
                "blank_penalty": blank_penalty, "silence_db": SILENCE_DB,
                **alignment_quality(out_lines, voiced, spf)},
            "lines": out_lines, "words": word_info}


def interpolate_missing(lines: list[dict], duration: float) -> None:
    """Lines with no alignable words (e.g. only '*snort*') get placed in the gap
    between their neighbours."""
    for k, ln in enumerate(lines):
        if ln["start"] is not None:
            continue
        prev_end = next((lines[j]["end"] for j in range(k - 1, -1, -1) if lines[j]["end"] is not None), 0.0)
        next_start = next((lines[j]["start"] for j in range(k + 1, len(lines)) if lines[j]["start"] is not None), duration)
        ln["start"], ln["end"], ln["interpolated"] = prev_end, max(prev_end, next_start), True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", nargs="*")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--blank-penalty", type=float, default=BLANK_PENALTY)
    ap.add_argument("--no-whisper", action="store_true", help="MMS only, ignore work/whisper")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    bundle = torchaudio.pipelines.MMS_FA
    model = None  # loaded only if an emission isn't cached
    dictionary = bundle.get_dict(star=None)
    OUT.mkdir(parents=True, exist_ok=True)

    songs = [s for s in find_songs() if not args.ids or s["id"] in args.ids]
    missing_w = [s["id"] for s in songs if not (WHISPER / f"{s['id']}.json").exists()]
    if missing_w and not args.no_whisper:
        print(f"WARNING: no Whisper words for {len(missing_w)} songs ({' '.join(missing_w[:8])}...): "
              f"those use MMS only. Run prep/whisper_words.py first on the GPU.")

    for song in songs:
        dst = OUT / f"{song['id']}.json"
        if dst.exists() and not args.force:
            continue
        if model is None and not (EMIT / f"{song['id']}.pt").exists():
            model = bundle.get_model(with_star=False).to(device).eval()
        res = align_song(song, model, dictionary, device, args.blank_penalty, not args.no_whisper)
        dst.write_text(json.dumps(res, indent=1))
        q = res["alignment"]
        print(f"{song['id']} {song['quality']:6s} {res['duration']:6.1f}s {q['mode']:11s} "
              f"anchors={q['anchors']:3d} heard={q['words_heard_by_whisper']:.2f} "
              f"drift={q['anchor_drift_median_s']}  voiced_in_lines={q['voiced_in_lines']:.2f}  "
              f"lines_cover_voice={q['lines_cover_voice']:.2f}  silent_lines={q['silent_lines']}")


if __name__ == "__main__":
    main()
