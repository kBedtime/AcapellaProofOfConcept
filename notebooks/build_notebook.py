"""Builds notebooks/acapella_a100.ipynb from the cell list below."""
import json
import sys
from pathlib import Path

cells = []


def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(keepends=True)})


def code(s):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": s.strip("\n").splitlines(keepends=True)})


md("""
# Acapella DiT + 5Hz LM adapters: full pipeline on Colab GPU (L4 / A100)

Runs everything that's too heavy for the Mac: Whisper-anchored alignment, aggressiveness scoring, splitting into length tiers, ACE-Step 1.5 setup, curriculum training of **both** the DiT adapter (LoKr + DoRA on attention + MLP/FFN for vocal timbre & clean studio fidelity) and the **5Hz LM adapter** (LoRA + DoRA on attention + MLP/FFN for cadence, flow, phrasing & `[Aggressive x]` dynamics), and generation.

**Before you start**
1. Open this notebook directly in Colab from GitHub (**File → Open notebook → GitHub → `kBedtime/AcapellaProofOfConcept` → `notebooks/acapella_a100.ipynb`**).
2. Runtime → Change runtime type → **L4 GPU** (24 GB, bf16 — great value and always available) or **A100 GPU**.
3. Pack your dataset on your Mac once (`COPYFILE_DISABLE=1 tar -cf dataset.tar dataset`), then run the cells top to bottom: **Section 1a** clones the repo automatically, and **Section 1b** lets you upload `dataset.tar` (cached on Drive so reconnects skip re-uploading).

**Credits:** a connected GPU runtime uses compute units every hour it's connected, even while idle. Disconnect the runtime (Runtime → Disconnect and delete runtime) whenever you're not running a cell. Rough A100 times are noted in each heading (expect ~2–3× longer on an L4, at a fraction of the compute units/hr).
""")

md("## 0. Settings")
code(r'''
PROJECT_REPO  = "https://github.com/kBedtime/AcapellaProofOfConcept.git"
DATASET_TAR   = ""                                               # optional: path to dataset.tar on Drive; blank = upload in 1b
RUN           = "/content/drive/MyDrive/acapella_run"            # checkpoints, logs, outputs (persist on Drive)
ACE_REPO      = "https://github.com/ace-step/ACE-Step-1.5"       # or your fork's URL
ACE_DIR       = "/content/ACE-Step-1.5"
WORK          = "/content/acapella"                              # local repo clone
TENSORS       = "/content/tensors"                               # preprocessed DiT tiers (local disk)
LM_CODES      = "/content/lm_codes"                              # extracted 5Hz audio codes (local disk)
LM_MODEL      = "acestep-5Hz-lm-1.7B"                            # or "acestep-5Hz-lm-4B" / "acestep-5Hz-lm-0.6B"

import os
os.environ.update(PROJECT_REPO=PROJECT_REPO, DATASET_TAR=DATASET_TAR,
                  RUN=RUN, ACE_REPO=ACE_REPO, ACE_DIR=ACE_DIR,
                  WORK=WORK, TENSORS=TENSORS, LM_CODES=LM_CODES, LM_MODEL=LM_MODEL)
''')

md("""
## 1. GPU, Drive, clone repo, and upload dataset (1–2 min)

**1a. Check GPU (L4 / A100 / H100), mount Drive, clone repo, and restore caches.**
""")
code(r'''
!nvidia-smi --query-gpu=name,memory.total --format=csv
import getpass, os, subprocess, torch
from pathlib import Path

assert torch.cuda.is_available(), "No CUDA GPU detected — switch Runtime to L4 or A100 GPU."
gpu_name = torch.cuda.get_device_name(0)
vram_gb = torch.cuda.get_device_properties(0).total_memory / 1024**3
bf16_ok = torch.cuda.is_bf16_supported()
print(f"GPU: {gpu_name} | VRAM: {vram_gb:.1f} GB | bf16: {bf16_ok}")
assert vram_gb >= 15.0, f"Need at least ~16 GB VRAM (L4 24GB or A100 recommended), got {vram_gb:.1f} GB"
if not bf16_ok:
    print("WARNING: this GPU lacks native bf16 (e.g. T4); switch precision to fp16 in curriculum configs or use L4/A100.")

from google.colab import drive
drive.mount("/content/drive")

def get_github_token() -> str:
    try:
        from google.colab import userdata
        tok = userdata.get("GITHUB_TOKEN")
        if tok:
            return tok.strip()
    except Exception:
        pass
    return getpass.getpass("GitHub token (needed to clone private repo): ").strip()

def authed_url(url: str, token: str) -> str:
    return url.replace("https://", f"https://x-access-token:{token}@", 1)

work = Path(WORK)
env_no_prompt = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}
if (work / ".git").exists():
    r = subprocess.run(["git", "-C", str(work), "pull", "--ff-only"], env=env_no_prompt)
    if r.returncode != 0:
        tok = get_github_token()
        subprocess.run(["git", "-C", str(work), "pull", "--ff-only", authed_url(PROJECT_REPO, tok), "main"], check=True)
else:
    work.parent.mkdir(parents=True, exist_ok=True)
    r = subprocess.run(["git", "clone", PROJECT_REPO, str(work)], env=env_no_prompt)
    if r.returncode != 0:
        tok = get_github_token()
        subprocess.run(["git", "clone", authed_url(PROJECT_REPO, tok), str(work)], check=True)
        # Strip token from .git/config so it is never stored on disk
        subprocess.run(["git", "-C", str(work), "remote", "set-url", "origin", PROJECT_REPO], check=True)

# Restore cached prep results (Whisper words, alignments, emissions, 5Hz LM codes) from Drive
for d in ("whisper", "align", "emissions"):
    src = Path(RUN) / "cache" / d
    dst = work / "work" / d
    dst.mkdir(parents=True, exist_ok=True)
    if src.is_dir():
        subprocess.run(["rsync", "-a", f"{src}/", f"{dst}/"], check=True)
Path(LM_CODES).mkdir(parents=True, exist_ok=True)
if (Path(RUN) / "cache" / "lm_codes").is_dir():
    subprocess.run(["rsync", "-a", f"{RUN}/cache/lm_codes/", f"{LM_CODES}/"], check=True)
(work / "dataset").mkdir(parents=True, exist_ok=True)
print("Repo ready at", work, "| contents:", sorted(p.name for p in work.iterdir() if not p.name.startswith(".")))
''')

md("""
**1b. Upload dataset `.tar`** (supports `.tar`, `.tar.gz`, `.tgz`, `.tar.bz2`, `.tar.xz`).

- Skips automatically if `$WORK/dataset` already has your songs, or extracts from `DATASET_TAR` / `$RUN/cache/dataset.tar*` on Drive if cached from an earlier session.
- Otherwise opens a file upload button so you can upload your `dataset.tar` directly.
- Handles both `dataset/001__clean.mp3` and flat `001__clean.mp3` layouts, skips macOS `._*` junk files, and caches the tar to Drive (`CACHE_TAR_ON_DRIVE = True`) so reconnects don't require re-uploading.
""")
code(r'''
import glob, os, shutil, tarfile
from pathlib import Path

CACHE_TAR_ON_DRIVE = True  # save uploaded tar to $RUN/cache/ so reconnects skip re-uploading
FORCE_UPLOAD = False       # set True to replace an existing dataset

ds_dir = Path(WORK) / "dataset"
ds_dir.mkdir(parents=True, exist_ok=True)
cache_dir = Path(RUN) / "cache"
cache_dir.mkdir(parents=True, exist_ok=True)

def list_songs(d: Path):
    return sorted(p for p in d.iterdir()
                  if p.is_file() and "__" in p.stem and not p.name.startswith("._")
                  and p.suffix.lower() in (".mp3", ".wav", ".flac", ".m4a", ".ogg"))

def extract_dataset_tar(tar_path: Path, dst: Path):
    # Clean previous audio/txt files before extracting
    for old in dst.iterdir():
        if old.is_file():
            old.unlink()
    extracted = 0
    with tarfile.open(tar_path, "r:*") as tf:
        for m in tf.getmembers():
            if not m.isfile():
                continue
            parts = [p for p in Path(m.name).parts if p not in ("", ".", "..")]
            if not parts or any(p == "__MACOSX" or p.startswith("._") for p in parts):
                continue
            # Flatten leading folder (e.g. dataset/001__clean.mp3 -> 001__clean.mp3)
            out_name = parts[-1]
            if out_name.startswith("."):
                continue
            with tf.extractfile(m) as src, open(dst / out_name, "wb") as out:
                shutil.copyfileobj(src, out)
            extracted += 1
    print(f"Extracted {extracted} files from {tar_path.name} -> {dst}")

existing = list_songs(ds_dir)
if existing and not FORCE_UPLOAD:
    print(f"dataset/ already ready ({len(existing)} songs); set FORCE_UPLOAD = True to re-upload.")
else:
    tar_src = Path(DATASET_TAR) if DATASET_TAR and Path(DATASET_TAR).is_file() else None
    if tar_src is None and not FORCE_UPLOAD:
        cached = sorted(p for p in cache_dir.glob("dataset.tar*") if p.is_file()) + sorted(
            p for p in cache_dir.glob("*.tgz") if p.is_file()
        )
        if cached:
            tar_src = cached[0]
            print(f"Found cached dataset archive on Drive: {tar_src}")

    if tar_src is None:
        from google.colab import files
        print("Select your dataset.tar (or .tar.gz / .tgz) to upload...")
        uploaded = files.upload()
        assert uploaded, "No file uploaded."
        fname = next(iter(uploaded.keys()))
        tar_src = Path(fname).resolve()
        if CACHE_TAR_ON_DRIVE:
            cached_dst = cache_dir / (fname if fname.startswith("dataset.") else f"dataset{''.join(tar_src.suffixes) or '.tar'}")
            shutil.copy2(tar_src, cached_dst)
            print(f"Cached archive on Drive: {cached_dst}")

    extract_dataset_tar(tar_src, ds_dir)
    if tar_src.parent == Path("/content") and tar_src.exists():
        tar_src.unlink()  # free local disk after extraction

songs = list_songs(ds_dir)
txts = sorted(p for p in ds_dir.glob("*.txt") if not p.name.startswith("._"))
missing_txt = [s.name for s in songs if not (ds_dir / f"{s.stem.split('__')[0]}.txt").exists()]
print(f"Ready: {len(songs)} audio files, {len(txts)} lyric .txt files in {ds_dir}")
assert songs, f"No audio files (*__*.*) found in {ds_dir}!"
assert not missing_txt, f"Missing matching .txt lyrics for: {missing_txt[:10]}"
''')

md("""
## 2. Prep: align, score, split (about 20–30 min the first time)

Uses Colab's own Python (torch, torchaudio, transformers, librosa are preinstalled).
""")
code(r'''
import torch, torchaudio, transformers, librosa, soundfile
import torchaudio.functional as F
print("torch", torch.__version__, "| torchaudio", torchaudio.__version__, "| transformers", transformers.__version__)
assert hasattr(F, "forced_align") and hasattr(torchaudio.pipelines, "MMS_FA"), (
    "this torchaudio has no forced_align/MMS_FA; install one that does, e.g. "
    "!pip install 'torchaudio==2.8.*' 'torch==2.8.*' and restart the runtime")
''')

md("**2a. Whisper words** (GPU, ~10–15 min for 72 min of audio, cached afterwards)")
code(r'''
%%bash
cd "$WORK" && python prep/whisper_words.py && rsync -a work/whisper/ "$RUN/cache/whisper/"
''')

md("""
**2b. Align.** Whisper anchors plus MMS fine timing, about 3 min.

Every row should say `whisper+mms`. Check the songs listed at the end. Healthy values: `voiced_in_lines` and `lines_cover_voice` around 0.85 or higher, `silent_lines` 0–2, and `drift` (MMS vs. Whisper on anchor words) under about 0.3 s.
""")
code(r'''
%%bash
set -e
cd "$WORK" && python prep/align.py --force
rsync -a work/align/ "$RUN/cache/align/" && rsync -a work/emissions/ "$RUN/cache/emissions/"
''')
code(r'''
import json, glob
rows = [json.load(open(p)) for p in sorted(glob.glob(f"{WORK}/work/align/*.json"))]
bad = [(r["id"], r["alignment"]) for r in rows
       if r["alignment"]["mode"] != "whisper+mms" or r["alignment"]["lines_cover_voice"] < 0.85
       or r["alignment"]["voiced_in_lines"] < 0.8 or r["alignment"]["silent_lines"] > 2]
print(f"{len(rows)} songs aligned, {len(bad)} to check:")
for sid, a in bad:
    print(sid, {k: a[k] for k in ("mode", "anchors", "words_heard_by_whisper", "anchor_drift_median_s",
                                   "voiced_in_lines", "lines_cover_voice", "silent_lines")})
''')

md("**2c. Aggressiveness scores** per line, about 1 min. `intensity_review.csv` on Drive lists every line with its time range, so you can spot-check by ear.")
code(r'''
%%bash
cd "$WORK" && python prep/intensity.py && cp work/intensity.json work/intensity_review.csv "$RUN/"
''')

md("**2d. Split into the five tiers and validate**, about 2 min. Must end with `OK`.")
code(r'''
%%bash
cd "$WORK" && python prep/split.py && python prep/validate.py && cp data/tiers/clips.csv "$RUN/clips.csv"
''')
code(r'''
print(open(f"{WORK}/data/tiers/T4_30-60s/" + sorted(p for p in os.listdir(f"{WORK}/data/tiers/T4_30-60s") if p.endswith(".lyrics.txt"))[3]).read())
''')

md("## 3. ACE-Step 1.5 setup (about 10–15 min, every new runtime)")
code(r'''
%%bash
set -e
[ -d "$ACE_DIR" ] || git clone "$ACE_REPO" "$ACE_DIR"
pip -q install uv
cd "$ACE_DIR" && uv sync
uv pip install lycoris-lora   # LoKr training and loading need it
uv run python -c "import lycoris, peft, torch; print('lycoris+peft ok, cuda', torch.cuda.is_available())"
''')
code(r'''
%%bash
set -e
cd "$ACE_DIR"
uv run acestep-download                          # main bundle: turbo DiT, VAE, text encoder, 1.7B LM
uv run acestep-download --model acestep-v15-base # the DiT we train on
[ -d "checkpoints/$LM_MODEL" ] || uv run acestep-download --model "$LM_MODEL"
ls checkpoints
''')

md("""
## 4. Baseline: the base model with no adapters (about 5 min)

First check that generation works, then listen, so you have something to compare against later.
""")
code(r'''
LYRICS_TEST = """[Verse]
I ain't pissed, just a nigga sneak dissed me
Make this pussy nigga fuckin' history
Get murked, Martin Luther with a Ruger
That'll blow right through you, motherfucker, real shit
"""
open(f"{WORK}/test_lyrics.txt", "w").write(LYRICS_TEST)

from IPython.display import Audio, display
import csv
def listen(folder, limit=12):
    rows = list(csv.DictReader(open(f"{folder}/manifest.csv")))
    for r in rows[:limit]:
        print(r["file"]); display(Audio(f"{folder}/{r['file']}"))
''')
code(r'''
%%bash
cd "$ACE_DIR" && uv run python "$WORK/infer/generate.py" --lyrics "$WORK/test_lyrics.txt" \
  --duration 30 --seeds 11 --out "$RUN/gen/baseline_smoke"
''')
code(r'''listen(f"{RUN}/gen/baseline_smoke")''')

md("Optional, about 25 min: a sampler sweep on the base model (24 settings, 1 seed). The best setting here is a starting point for the adapter.")
code(r'''
%%bash
cd "$ACE_DIR" && uv run python "$WORK/infer/generate.py" --lyrics "$WORK/test_lyrics.txt" \
  --duration 30 --seeds 11 --sweep --out "$RUN/gen/baseline_sweep"
''')

md("""
## 5. DiT Training (vocal timbre & clean fidelity)

**5a. DiT smoke test** (about 10 min): stage 1 for one epoch, into `RUN/smoke`. It confirms that:
- Side-Step accepts the short clips (5–10 s);
- checkpoints are named `checkpoints/epoch_N...`, which the runner relies on to resume;
- the float WAV clips load.

Read the log for errors, the loss and the time per epoch. Use that time to estimate the full run before starting it.
""")
code(r'''
%%bash
cd "$WORK" && python train/run_curriculum.py --ace-dir "$ACE_DIR" --tiers data/tiers --tensors "$TENSORS" --output "$RUN" --smoke
ls -R "$RUN/smoke/checkpoints" | head -20
''')

md("""
**5b. Full DiT curriculum.** Five stages (T1 5 epochs, T2 10, T3 20, T4 50, T5 30; edit `train/curriculum.json`). Each stage resumes from the last checkpoint, and each stage's adapter is copied to `RUN/stages/<stage>`.

If the runtime disconnects, re-run sections 1, 2d and 3 and then this cell. It skips finished stages and resumes the current one. Expect several hours; use the smoke test's epoch time to estimate. Keep the browser tab open, or Colab may disconnect an idle-looking session.
""")
code(r'''
%%bash
cd "$WORK" && python train/run_curriculum.py --ace-dir "$ACE_DIR" --tiers data/tiers --tensors "$TENSORS" --output "$RUN"
''')
code(r'''
%load_ext tensorboard
%tensorboard --logdir {RUN}/runs
''')

md("""
## 6. 5Hz LM Training (cadence, flow, phrasing & `[Aggressive x]`)

Trains a PEFT LoRA + DoRA adapter on ACE-Step's 5Hz semantic LM (`LM_MODEL`, default `acestep-5Hz-lm-1.7B`) using the exact same five length tiers. Loss is computed only on the `<|audio_code_N|>` tokens and EOS (with 15% CFG dropout matching ACE-Step's `"NO USER INPUT"` format), while `embed_tokens` and `lm_head` stay frozen.

**6a. Extract 5Hz audio codes** (~1–2 min on A100; reuses DiT preprocessed `.pt` latents when present, cached on Drive in `RUN/cache/lm_codes/`).
""")
code(r'''
%%bash
set -e
cd "$ACE_DIR" && uv run python "$WORK/train/extract_codes.py" \
  --tiers "$WORK/data/tiers" --tensors "$TENSORS" --out "$LM_CODES"
rsync -a "$LM_CODES/" "$RUN/cache/lm_codes/"
''')

md("""
**6b. LM smoke test** (~3 min): 1 epoch of stage 1 (`T1_5-10s`) into `RUN/lm/smoke`.
Confirms tokenizer load (~60–90 s once), peak VRAM, loss/perplexity/accuracy, epoch speed, and checkpoint saving.
""")
code(r'''
%%bash
cd "$ACE_DIR" && uv run python "$WORK/train/train_lm.py" \
  --lm-model "$LM_MODEL" --codes-dir "$LM_CODES" --output "$RUN/lm" --smoke
ls -R "$RUN/lm/smoke/checkpoints" | head -20
''')

md("""
**6c. Full LM curriculum** (~15–30 min on A100 for 1.7B). Five stages (T1 1 epoch, T2 2, T3 3, T4 5, T5 5; edit `train/lm_curriculum.json`).
Fewer epochs than the DiT because autoregressive next-code prediction memorizes 41 songs much faster than diffusion. Each stage's adapter is copied to `RUN/lm/stages/<stage>/`, and the latest to `RUN/lm/final/`. Resumes automatically after a disconnect (re-run sections 1 and 3, then this cell).
""")
code(r'''
%%bash
cd "$ACE_DIR" && uv run python "$WORK/train/train_lm.py" \
  --lm-model "$LM_MODEL" --codes-dir "$LM_CODES" --output "$RUN/lm"
''')
code(r'''
%tensorboard --logdir {RUN}/lm/runs
''')

md("""
## 7. Listen: compare DiT stages and LM stages

**7a. DiT stages (DiT-only, LM off)** — pick the DiT stage before outputs start copying training songs.
""")
code(r'''
%%bash
cd "$ACE_DIR"
for st in $(ls "$RUN/stages"); do
  uv run python "$WORK/infer/generate.py" --adapter "$RUN/stages/$st" --lyrics "$WORK/test_lyrics.txt" \
    --duration 30 --seeds 11 22 --out "$RUN/gen/dit_stage_$st"
done
''')
code(r'''
for st in sorted(os.listdir(f"{RUN}/stages")):
    print("===== DiT", st); listen(f"{RUN}/gen/dit_stage_{st}", limit=2)
''')

md("""
**7b. LM stages (best DiT + stock LM vs each trained LM stage)** — compare how flow, cadence and delivery evolve across LM stages, and pick the best LM checkpoint before memorization.
""")
code(r'''
BEST_DIT = f"{RUN}/final"   # or e.g. f"{RUN}/stages/s4_T4"
os.environ["BEST_DIT"] = BEST_DIT
''')
code(r'''
%%bash
set -e
cd "$ACE_DIR"
# Stock 5Hz LM + trained DiT (reference)
uv run python "$WORK/infer/generate.py" --adapter "$BEST_DIT" --thinking --lm-model "$LM_MODEL" \
  --lyrics "$WORK/test_lyrics.txt" --duration 30 --seeds 11 22 --out "$RUN/gen/lm_stage_stock"
# Each trained LM stage + trained DiT
for st in $(ls "$RUN/lm/stages"); do
  uv run python "$WORK/infer/generate.py" --adapter "$BEST_DIT" --lm-model "$LM_MODEL" \
    --lm-adapter "$RUN/lm/stages/$st" --lyrics "$WORK/test_lyrics.txt" \
    --duration 30 --seeds 11 22 --out "$RUN/gen/lm_stage_$st"
done
''')
code(r'''
print("===== Stock LM + DiT"); listen(f"{RUN}/gen/lm_stage_stock", limit=2)
for st in sorted(os.listdir(f"{RUN}/lm/stages")):
    print("===== LM", st, "+ DiT"); listen(f"{RUN}/gen/lm_stage_{st}", limit=2)
''')

md("""
## 8. Does `[Aggressive x]` register?

The same lines are generated at four values with both the trained DiT and trained LM adapters, then measured with the same meter used for the training labels. An overall Spearman close to +1 means the tag works. Close to 0 means it doesn't, yet. (Remove `--lm-adapter` to test DiT-only.)
""")
code(r'''
%%bash
cd "$ACE_DIR" && uv run python "$WORK/infer/generate.py" \
  --adapter "$RUN/final" --lm-model "$LM_MODEL" --lm-adapter "$RUN/lm/final" \
  --lyrics "$WORK/test_lyrics.txt" --duration 30 --seeds 11 22 33 \
  --aggr -0.8 -0.3 0.3 0.8 --out "$RUN/gen/aggr_check"
cd "$WORK" && python prep/intensity.py --score "$RUN/gen/aggr_check"
''')

md("""
## 9. Generate your own

Lyrics use the same format as the dataset:
- `[Section]` headers on their own line;
- `(adlibs)` in parentheses;
- `*snort*`, `*cough*`, `*laugh*` for sounds;
- optionally `[Aggressive x]` (−1 to 1) at the start of a line. Lines without it let the model decide.

Keep "clean studio recording" in the caption: ACE-Step has no DiT negative prompt, so this is what steers away from separation artifacts. Dial `LM_SCALE` down (e.g. `0.7`) if the LM sticks too closely to training flows, or set `LM_ADAPTER = ""` to test DiT-only (`THINKING = False`) or stock LM (`THINKING = True`).
""")
code(r'''
MY_LYRICS = """[Verse]
[Aggressive 0.6] Write your first line here
Second line, no tag: model decides (yeah)
[Aggressive -0.4] A calmer line *laugh*
"""
DIT_ADAPTER  = f"{RUN}/final"      # or f"{RUN}/stages/s4_T4", or a checkpoints/epoch_* folder
DIT_SCALE    = 1.0
LM_ADAPTER   = f"{RUN}/lm/final"   # or f"{RUN}/lm/stages/s4_T4", or "" for none
LM_SCALE     = 1.0
THINKING     = True                # True uses the 5Hz LM planner; False is DiT-only
LM_CFG_SCALE = 2.0
LM_TEMP      = 0.85
DURATION     = 40

open(f"{WORK}/my_lyrics.txt", "w").write(MY_LYRICS)
os.environ.update(
    DIT_ADAPTER=DIT_ADAPTER, DIT_SCALE=str(DIT_SCALE),
    LM_ADAPTER=LM_ADAPTER, LM_SCALE=str(LM_SCALE),
    THINKING="1" if THINKING else "0",
    LM_CFG_SCALE=str(LM_CFG_SCALE), LM_TEMP=str(LM_TEMP),
    DURATION=str(DURATION),
)
''')
code(r'''
%%bash
cd "$ACE_DIR"
EXTRA=()
[ "$THINKING" = "1" ] && EXTRA+=(--thinking --lm-model "$LM_MODEL" --lm-cfg-scale "$LM_CFG_SCALE" --lm-temperature "$LM_TEMP")
[ -n "$LM_ADAPTER" ]  && EXTRA+=(--lm-adapter "$LM_ADAPTER" --lm-scale "$LM_SCALE")
uv run python "$WORK/infer/generate.py" \
  --adapter "$DIT_ADAPTER" --scale "$DIT_SCALE" "${EXTRA[@]}" \
  --lyrics "$WORK/my_lyrics.txt" --duration "$DURATION" --seeds 1 2 3 4 \
  --guidance 5.0 --out "$RUN/gen/mine_$(date +%H%M%S)"
''')
code(r'''
latest = sorted(d for d in os.listdir(f"{RUN}/gen") if d.startswith("mine_"))[-1]
listen(f"{RUN}/gen/{latest}")
''')

md("When you're done: **Runtime → Disconnect and delete runtime** so it stops using credits. Everything you need is on Drive in `acapella_run/`.")

nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"gpuType": "A100", "provenance": []},
                                   "kernelspec": {"display_name": "Python 3", "name": "python3"},
                                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 0}
out = Path(sys.argv[1])
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(nb, indent=1))
print(f"{len(cells)} cells -> {out}")
