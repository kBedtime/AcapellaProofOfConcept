# AGENTS.md

Instructions for coding agents working in this repo. Read README.md for the goal, the pipeline and the training plan.

## Project in one paragraph

Data prep and training scripts for a DiT adapter (LoKr + DoRA on ACE-Step 1.5's base DiT) and a 5Hz LM adapter (PEFT LoRA + DoRA on ACE-Step 1.5's Qwen3 5Hz LM), to generate new acapellas in one voice and flow. Everything runs in Colab on an A100 through `notebooks/acapella_a100.ipynb`:

- `prep/` aligns lyrics to audio (Whisper anchors plus MMS), scores each line's aggressiveness, and cuts five length tiers.
- `train/` runs the DiT length curriculum with ACE-Step's Side-Step trainer (`run_curriculum.py`), extracts 5Hz FSQ audio codes (`extract_codes.py`), and runs the 5Hz LM length curriculum (`train_lm.py`).
- `infer/` generates (DiT-only or DiT + 5Hz LM).

## Hard rules

- **Never modify `dataset/`.** It's the source of truth. Renames or retags happen only when the user asks, and `dataset/mapping.csv` must then be updated in the same step.
- **The lyrics are correct.** Never flag or blame a song's `.txt` for an alignment mismatch. Fix the aligner.
- **Never change the sound of the audio.** No gain, normalization, resampling, dithering, lossy encoding or effects. Clips are slices of the source. The only allowed change is the 3 ms fade at interior cuts.
- **Never write audio that exceeds full scale to an integer format.** It hard-clips. `split.py` writes those songs as 32-bit float WAV. Keep it that way.
- **Heavy compute runs on the A100, never the Mac.** That covers Whisper, training, generation, and any model over about 1 GB. Whisper large on the 16 GB Mac pushed it to 18 GB of swap. On the Mac, only edit code and run light checks: `split.py`, `validate.py`, `intensity.py`, and `align.py` with cached emissions.
- **Don't install packages on the Mac without asking.**
- **Keep pairs together.** Song `NNN` is `dataset/NNN__<clean|flawed>.<ext>` plus `dataset/NNN.txt`. Clip `NNN_KK__<quality>` is one audio file plus a `.lyrics.txt` and a `.json` with the same stem.
- **Don't hand-edit generated output** (`work/`, `data/`). Change the scripts and regenerate.
- **Never commit audio or lyrics.** `.gitignore` covers them. The audio is copyrighted and for personal use only.
- **The notebook is generated.** Edit `notebooks/build_notebook.py`, then run `python3 notebooks/build_notebook.py notebooks/acapella_a100.ipynb`.

## Pipeline order

```bash
python prep/whisper_words.py
python prep/align.py --force
python prep/intensity.py
python prep/split.py
python prep/validate.py
python train/run_curriculum.py --ace-dir ACE --tensors T --output RUN
cd ACE && uv run python .../train/extract_codes.py --tiers .../data/tiers --tensors T --out LM_CODES
cd ACE && uv run python .../train/train_lm.py --codes-dir LM_CODES --output RUN/lm
```

- `whisper_words.py`, `run_curriculum.py`, `extract_codes.py`, and `train_lm.py` need the GPU.
- `validate.py` must print `OK` after any change to prep code or data.
- `train/run_curriculum.py --dry-run`, `train/extract_codes.py --dry-run`, and `train/train_lm.py --dry-run` print plans without loading models. Safe on the Mac.
- `infer/generate.py` runs inside ACE-Step's environment: `cd ACE && uv run python .../infer/generate.py`.

## Conventions

- **Quality tags** are `clean` or `flawed`, and nothing else. They map to the caption suffixes in `split.py` (`QUALITY_CAPTION`).
- **Lyrics:** `[Section]` headers, `(adlibs)` kept as sung text, `*nonverbal*` normalized via `NONVERBAL_CANON`, numbers spelled for alignment via `SPOKEN` (all in `prep/lyrics.py`).
- **Aggressiveness tags:** `[Aggressive x]` inline at the start of a line, with x in −1…1 to one decimal. The format lives in `lyrics.aggr_tag`. `split.py` tags about `AGGR_TAG_PROB` (0.5) of lines, deterministically.
- **Where settings live:** tier ranges in `TIERS` in `split.py`; DiT curriculum stages and trainer flags in `train/curriculum.json`; 5Hz LM stages and PEFT LoRA+DoRA flags in `train/lm_curriculum.json`.
- **ACE-Step facts** (read from its source): there's no DiT negative prompt; DiT adapters load with `add_lora(<dir>)` and need `quantization=None`; the base DiT uses CFG, about 50 steps and shift 1.0; `--resume-from` restores the epoch counter and optimizer; the 5Hz LM (`acestep-5Hz-lm-*`) is a Qwen3 causal LM predicting 5Hz FSQ `<|audio_code_0..63999|>` tokens after `<think>...</think>\n\n`, with CFG dropout formatted as user `"NO USER INPUT"` and `<think>\n\n</think>`, and supports `lm_cfg_scale` / `lm_negative_prompt`. Things the README lists as "not yet tested" stay that way until a run confirms them.
- **Alignment confidence** for rap and singing is low in absolute terms. Judge alignment by the `alignment` metrics in `work/align/NNN.json`, not by raw scores.

## Verifying changes

- Any prep change: run `split.py`, then `validate.py`, and report their summary lines.
- Report numbers as the scripts print them. Don't claim a check passed without running it.
