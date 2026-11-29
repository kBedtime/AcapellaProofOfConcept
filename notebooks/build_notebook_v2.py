"""Builds notebooks/acapella_v2.ipynb: streamlined Stage-1 -> Stage-5 high-rank DoRA (DiT + 5Hz LM).

Reuses your existing Google Drive cache (`MyDrive/acapella_run/cache/`: dataset.tar,
whisper, align, emissions, lm_codes) so you don't redo prep, while starting DiT and
5Hz LM fresh in a clean output folder (`MyDrive/acapella_run_v2/`).
"""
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
# Acapella v2: High-Rank DoRA (DiT + 5Hz LM) — Stage 1 → Stage 5 only

Brand-new streamlined run on **L4 (24 GB)** or **A100**:
- **DiT (`train/curriculum_v2.json`):** Plain high-rank PEFT **DoRA** (`r=128`, `alpha=256`, attention + MLP/FFN, ~177M trainable params / ~7.4%, `lr=1.5e-4`) — **Stage 1 (`T1_5-10s`, 5 ep) → Stage 5 (`T5_full`, 60 ep)** (~45–60 min on L4).
- **5Hz LM (`train/lm_curriculum_v2.json`):** High-rank PEFT **DoRA** (`r=64`, `alpha=128`, attention + MLP/FFN, `lr=2e-4`) — **Stage 1 (`T1_5-10s`, 2 ep) → Stage 5 (`T5_full`, 20 ep)** (~12–15 min on L4).
- **Reuses your existing Drive cache** (`MyDrive/acapella_run/cache/`: `dataset.tar`, `whisper/`, `align/`, `emissions/`, `lm_codes/`) — skips Whisper & alignment completely and writes fresh DiT + LM adapters to **`MyDrive/acapella_run_v2/`** (leaves your old `acapella_run/` untouched).
""")

md("## 0. Settings")
code(r'''
PROJECT_REPO = "https://github.com/kBedtime/AcapellaProofOfConcept.git"
CACHE        = "/content/drive/MyDrive/acapella_run/cache"       # reuses existing dataset.tar, whisper, align, emissions, lm_codes
RUN          = "/content/drive/MyDrive/acapella_run_v2"          # brand-new output dir for fresh DiT + LM DoRA
ACE_REPO     = "https://github.com/ace-step/ACE-Step-1.5"
ACE_DIR      = "/content/ACE-Step-1.5"
WORK         = "/content/acapella"
TENSORS      = "/content/tensors"                                # local preprocessed DiT tensors (reused if already on disk)
LM_CODES     = "/content/lm_codes"                               # local 5Hz LM codes (restored from CACHE)
LM_MODEL     = "acestep-5Hz-lm-1.7B"                             # or "acestep-5Hz-lm-4B"

import os
os.environ.update(PROJECT_REPO=PROJECT_REPO, CACHE=CACHE, RUN=RUN, ACE_REPO=ACE_REPO,
                  ACE_DIR=ACE_DIR, WORK=WORK, TENSORS=TENSORS, LM_CODES=LM_CODES, LM_MODEL=LM_MODEL)
''')

md("## 1. GPU, Drive, clone repo, and restore existing Drive caches (1–2 min)")
code(r'''
!nvidia-smi --query-gpu=name,memory.total --format=csv
import os, shutil, subprocess, tarfile, torch
from pathlib import Path

assert torch.cuda.is_available(), "No CUDA GPU detected — switch Runtime to L4 or A100 GPU."
gpu_name = torch.cuda.get_device_name(0)
vram_gb = torch.cuda.get_device_properties(0).total_memory / 1024**3
print(f"GPU: {gpu_name} | VRAM: {vram_gb:.1f} GB | bf16: {torch.cuda.is_bf16_supported()}")
assert vram_gb >= 15.0, f"Need >=16 GB VRAM (L4 or A100), got {vram_gb:.1f} GB"

from google.colab import drive
drive.mount("/content/drive")

work = Path(WORK)
if (work / ".git").exists():
    subprocess.run(["git", "-C", str(work), "pull", "--ff-only"], check=True)
else:
    subprocess.run(["git", "clone", PROJECT_REPO, str(work)], check=True)

cache = Path(CACHE)
assert cache.is_dir(), f"Expected existing cache folder at {cache}!"
Path(RUN).mkdir(parents=True, exist_ok=True)
Path(LM_CODES).mkdir(parents=True, exist_ok=True)

# 1. Restore cached Whisper, alignment, emissions, and 5Hz LM codes from Drive
for d in ("whisper", "align", "emissions"):
    src = cache / d
    dst = work / "work" / d
    dst.mkdir(parents=True, exist_ok=True)
    if src.is_dir():
        subprocess.run(["rsync", "-a", f"{src}/", f"{dst}/"], check=True)
if (cache / "lm_codes").is_dir():
    subprocess.run(["rsync", "-a", f"{cache}/lm_codes/", f"{LM_CODES}/"], check=True)

# 2. Extract dataset/ from cached dataset.tar* on Drive (fallback: upload if missing)
ds_dir = work / "dataset"
ds_dir.mkdir(parents=True, exist_ok=True)
def list_songs(d: Path):
    return sorted(p for p in d.iterdir()
                  if p.is_file() and "__" in p.stem and not p.name.startswith("._")
                  and p.suffix.lower() in (".mp3", ".wav", ".flac", ".m4a", ".ogg"))

if not list_songs(ds_dir):
    tars = sorted(p for p in cache.glob("dataset.tar*") if p.is_file()) + sorted(p for p in cache.glob("*.tgz") if p.is_file())
    if tars:
        tar_src = tars[0]
        print(f"Extracting cached archive from Drive: {tar_src}")
    else:
        from google.colab import files
        print("No cached dataset.tar found in CACHE; upload dataset.tar now...")
        up = files.upload()
        tar_src = Path(next(iter(up.keys()))).resolve()
        shutil.copy2(tar_src, cache / tar_src.name)
    with tarfile.open(tar_src, "r:*") as tf:
        for m in tf.getmembers():
            if not m.isfile():
                continue
            parts = [p for p in Path(m.name).parts if p not in ("", ".", "..")]
            if not parts or any(p == "__MACOSX" or p.startswith("._") for p in parts):
                continue
            out_name = parts[-1]
            if out_name.startswith("."):
                continue
            with tf.extractfile(m) as src_f, open(ds_dir / out_name, "wb") as out_f:
                shutil.copyfileobj(src_f, out_f)

songs = list_songs(ds_dir)
aligns = list((work / "work" / "align").glob("*.json"))
lm_t1 = (Path(LM_CODES) / "T1_5-10s" / ".done").exists()
lm_t5 = (Path(LM_CODES) / "T5_full" / ".done").exists()
print(f"Ready: {len(songs)} songs | {len(aligns)} cached alignments | cached LM codes T1={lm_t1} T5={lm_t5}")
assert len(songs) == 41, f"Expected 41 songs in {ds_dir}, found {len(songs)}"
assert len(aligns) == 41, f"Expected 41 cached alignments in {work}/work/align, found {len(aligns)}"
''')

md("""
## 2. Rebuild local tiers from cached alignments (~2 min, no GPU prep needed)

Uses your cached Whisper+MMS alignments from Drive — runs `intensity.py`, `split.py`, and `validate.py` (must end with `OK`).
""")
code(r'''
%%bash
set -e
cd "$WORK"
python prep/intensity.py
python prep/split.py
python prep/validate.py
cp work/intensity.json work/intensity_review.csv data/tiers/clips.csv "$RUN/"
''')

md("## 3. ACE-Step 1.5 setup (~10 min on a fresh runtime; skips if already installed)")
code(r'''
%%bash
set -e
[ -d "$ACE_DIR" ] || git clone "$ACE_REPO" "$ACE_DIR"
pip -q install uv
cd "$ACE_DIR"
[ -x ".venv/bin/python" ] || uv sync
.venv/bin/python -c "import peft, torch; print('peft', peft.__version__, '| cuda', torch.cuda.is_available())"
[ -d "checkpoints/acestep-5Hz-lm-1.7B" ] || uv run acestep-download
[ -d "checkpoints/acestep-v15-base" ] || uv run acestep-download --model acestep-v15-base
[ -d "checkpoints/$LM_MODEL" ] || uv run acestep-download --model "$LM_MODEL"
ls checkpoints
''')

md("""
## 4. DiT High-Rank DoRA Training: Stage 1 → Stage 5 (~45–60 min on L4)

Config: `train/curriculum_v2.json`
- **Adapter:** PEFT **DoRA** (`r=128`, `alpha=256`, `dropout=0.05`, all 7 attention + MLP/FFN projections, ~177M trainable params / ~7.4%)
- **Stages:** `s1_T1` (5–10 s, 5 epochs) → `s5_T5` (full songs, 60 epochs), `lr=1.5e-4`, `save_every=5`
- **Checkpoints & stages:** Saved to `MyDrive/acapella_run_v2/` (`stages/s1_T1`, `stages/s5_T5`, `checkpoints/epoch_N_*`, `final/`). Safe to re-run after disconnect; PEFT resume loads weights via `set_peft_model_state_dict`.
""")
code(r'''
%%bash
cd "$WORK" && python train/run_curriculum.py \
  --ace-dir "$ACE_DIR" --tiers data/tiers --tensors "$TENSORS" \
  --output "$RUN" --config train/curriculum_v2.json
''')
code(r'''
%load_ext tensorboard
%tensorboard --logdir {RUN}/runs
''')

md("""
## 5. 5Hz LM High-Rank DoRA Training: Stage 1 → Stage 5 (~12–15 min on L4)

Config: `train/lm_curriculum_v2.json`
- **Adapter:** PEFT **DoRA** (`r=64`, `alpha=128`, `dropout=0.05`, all 7 attention + MLP/FFN projections, `embed_tokens`/`lm_head` frozen)
- **Stages:** `s1_T1` (5–10 s, 2 epochs) → `s5_T5` (full songs, 20 epochs), `lr=2e-4` cosine, `gradient_checkpointing=true`
- **Audio codes:** Uses your cached `T1_5-10s` and `T5_full` 5 Hz codes from Drive (only extracts if missing).
""")
code(r'''
%%bash
set -e
# Only runs if T1_5-10s or T5_full codes aren't already cached from your previous run
cd "$ACE_DIR" && .venv/bin/python "$WORK/train/extract_codes.py" \
  --tiers "$WORK/data/tiers" --tensors "$TENSORS" --out "$LM_CODES" \
  --only T1_5-10s T5_full
rsync -a "$LM_CODES/" "$CACHE/lm_codes/"
''')
code(r'''
%%bash
cd "$ACE_DIR" && .venv/bin/python "$WORK/train/train_lm.py" \
  --lm-model "$LM_MODEL" --codes-dir "$LM_CODES" \
  --output "$RUN/lm" --config "$WORK/train/lm_curriculum_v2.json"
''')
code(r'''
%tensorboard --logdir {RUN}/lm/runs
''')

md("""
## 6. Listen & Compare (Base vs DiT DoRA vs DiT DoRA + Trained LM)

Generates the exact same lyrics & seeds across:
1. Base DiT (no adapter, no LM)
2. DiT DoRA `s1_T1` and `s5_T5` (DiT-only)
3. DiT DoRA `s5_T5` + Stock 5Hz LM
4. DiT DoRA `s5_T5` + Trained 5Hz LM (`s1_T1` and `s5_T5`)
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
def listen(folder, limit=4):
    rows = list(csv.DictReader(open(f"{folder}/manifest.csv")))
    for r in rows[:limit]:
        print(r["file"]); display(Audio(f"{folder}/{r['file']}"))
''')
code(r'''
%%bash
set -e
cd "$ACE_DIR"
# 1. Base DiT (reference)
.venv/bin/python "$WORK/infer/generate.py" --lyrics "$WORK/test_lyrics.txt" \
  --duration 30 --seeds 11 22 --out "$RUN/gen/base_dit"
# 2. DiT DoRA stages (DiT-only)
for st in s1_T1 s5_T5; do
  .venv/bin/python "$WORK/infer/generate.py" --adapter "$RUN/stages/$st" \
    --lyrics "$WORK/test_lyrics.txt" --duration 30 --seeds 11 22 --out "$RUN/gen/dit_$st"
done
# 3. DiT DoRA final + Stock LM
.venv/bin/python "$WORK/infer/generate.py" --adapter "$RUN/final" --thinking --lm-model "$LM_MODEL" \
  --lyrics "$WORK/test_lyrics.txt" --duration 30 --seeds 11 22 --out "$RUN/gen/dit_final_lm_stock"
# 4. DiT DoRA final + Trained LM stages
for st in s1_T1 s5_T5; do
  .venv/bin/python "$WORK/infer/generate.py" --adapter "$RUN/final" --lm-model "$LM_MODEL" \
    --lm-adapter "$RUN/lm/stages/$st" --lyrics "$WORK/test_lyrics.txt" \
    --duration 30 --seeds 11 22 --out "$RUN/gen/dit_final_lm_$st"
done
''')
code(r'''
for label, sub in [
    ("Base DiT (no adapters)", "base_dit"),
    ("DiT DoRA s1_T1 (DiT-only)", "dit_s1_T1"),
    ("DiT DoRA s5_T5 (DiT-only)", "dit_s5_T5"),
    ("DiT DoRA final + Stock LM", "dit_final_lm_stock"),
    ("DiT DoRA final + LM DoRA s1_T1", "dit_final_lm_s1_T1"),
    ("DiT DoRA final + LM DoRA s5_T5", "dit_final_lm_s5_T5"),
]:
    print("=====", label)
    listen(f"{RUN}/gen/{sub}", limit=2)
''')

md("""
## 7. Does `[Aggressive x]` register?

Generates the same lines at −0.8, −0.3, +0.3, +0.8 with both trained DoRA adapters and scores the correlation.
""")
code(r'''
%%bash
cd "$ACE_DIR" && .venv/bin/python "$WORK/infer/generate.py" \
  --adapter "$RUN/final" --lm-model "$LM_MODEL" --lm-adapter "$RUN/lm/final" \
  --lyrics "$WORK/test_lyrics.txt" --duration 30 --seeds 11 22 33 \
  --aggr -0.8 -0.3 0.3 0.8 --out "$RUN/gen/aggr_check"
cd "$WORK" && python prep/intensity.py --score "$RUN/gen/aggr_check"
''')

md("## 8. Generate your own")
code(r'''
MY_LYRICS = """[Verse]
[Aggressive 0.6] Write your first line here
Second line, no tag: model decides (yeah)
[Aggressive -0.4] A calmer line *laugh*
"""
DIT_ADAPTER  = f"{RUN}/final"      # or any f"{RUN}/checkpoints/epoch_N_loss_..."
DIT_SCALE    = 1.0
LM_ADAPTER   = f"{RUN}/lm/final"   # or f"{RUN}/lm/stages/s1_T1", or "" for none
LM_SCALE     = 1.0
THINKING     = True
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
.venv/bin/python "$WORK/infer/generate.py" \
  --adapter "$DIT_ADAPTER" --scale "$DIT_SCALE" "${EXTRA[@]}" \
  --lyrics "$WORK/my_lyrics.txt" --duration "$DURATION" --seeds 1 2 3 4 \
  --guidance 5.0 --out "$RUN/gen/mine_$(date +%H%M%S)"
''')
code(r'''
latest = sorted(d for d in os.listdir(f"{RUN}/gen") if d.startswith("mine_"))[-1]
listen(f"{RUN}/gen/{latest}", limit=4)
''')

md("When you're done: **Runtime → Disconnect and delete runtime**. Everything is saved in `MyDrive/acapella_run_v2/`.")

nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"gpuType": "L4", "provenance": []},
                                   "kernelspec": {"display_name": "Python 3", "name": "python3"},
                                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 0}
out = Path(sys.argv[1])
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(nb, indent=1))
print(f"{len(cells)} cells -> {out}")
