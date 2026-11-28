"""Extract 5Hz semantic audio codes for all length tiers (for LM training).

Runs inside ACE-Step's environment on the A100:
    cd /content/ACE-Step-1.5 && uv run python /content/acapella/train/extract_codes.py \\
        --tiers /content/acapella/data/tiers \\
        --tensors /content/tensors \\
        --out /content/lm_codes

For each clip in each tier's ``dataset.json``:
  1. Loads 25 Hz VAE ``target_latents`` from ``<tensors>/<tier>/<clip>.pt`` if
     Side-Step preprocessing already ran (fast path: skips VAE), otherwise
     encodes the clip audio in-memory with ACE-Step's VAE (never modifying
     audio files on disk).
  2. Runs frozen ``acestep-v15-base`` ``model.tokenize()`` (matching
     ``AudioCodesMixin.convert_src_audio_to_codes``) to produce 5 Hz FSQ
     indices in ``[0, 63999]``.
  3. Writes ``<out>/<tier>/codes.jsonl`` and a ``.done`` marker so re-runs
     skip finished tiers.

Safe on the Mac with ``--dry-run`` (checks manifests only, loads no models).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

os.environ["MPLBACKEND"] = "Agg"  # Colab exports matplotlib_inline which isn't in ACE-Step's uv venv

MAX_AUDIO_CODE = 63999
MAX_DURATION_S = 240.0
POOL_WINDOW = 5  # 25 Hz latents -> 5 Hz semantic codes


def discover_tiers(tiers_dir: Path, only: list[str] | None) -> list[Path]:
    tiers = sorted(p for p in tiers_dir.iterdir() if p.is_dir() and (p / "dataset.json").exists())
    if only:
        wanted = set(only)
        tiers = [p for p in tiers if p.name in wanted]
        missing = wanted - {p.name for p in tiers}
        if missing:
            sys.exit(f"requested tier(s) not found in {tiers_dir}: {sorted(missing)}")
    if not tiers:
        sys.exit(f"no tier folders with dataset.json found in {tiers_dir}")
    return tiers


def resolve_audio_path(tier_dir: Path, sample: dict) -> Path:
    raw = sample.get("audio_path") or sample.get("filename") or ""
    p = Path(raw)
    return p if p.is_absolute() else (tier_dir / p).resolve()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ace-dir", type=Path, default=Path.cwd(), help="ACE-Step-1.5 repo path")
    ap.add_argument("--checkpoint-dir", type=Path, help="ACE-Step checkpoints (default <ace-dir>/checkpoints)")
    ap.add_argument("--model-variant", default="base", help="DiT variant providing the FSQ tokenizer (default: base)")
    ap.add_argument("--tiers", type=Path, required=True, help="data/tiers directory")
    ap.add_argument("--tensors", type=Path, help="optional Side-Step preprocessed tensors dir (reuses target_latents)")
    ap.add_argument("--out", type=Path, required=True, help="output dir for <tier>/codes.jsonl")
    ap.add_argument("--only", nargs="*", help="optional subset of tier names")
    ap.add_argument("--precision", default="bf16", choices=["bf16", "fp16", "fp32", "auto"])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--force", action="store_true", help="re-extract even if .done exists")
    ap.add_argument("--dry-run", action="store_true", help="validate manifests without loading models")
    args = ap.parse_args()

    tier_dirs = discover_tiers(args.tiers.resolve(), args.only)
    out_root = args.out.resolve()

    if args.dry_run:
        total = 0
        for td in tier_dirs:
            ds = json.loads((td / "dataset.json").read_text(encoding="utf-8"))
            samples = ds.get("samples", [])
            done = (out_root / td.name / ".done").exists()
            cached = 0
            if args.tensors:
                tdir = args.tensors.resolve() / td.name
                cached = sum(1 for s in samples if (tdir / f"{resolve_audio_path(td, s).stem}.pt").exists())
            print(f"[dry-run] {td.name:12s} clips={len(samples):4d}  cached_pt={cached:4d}  done={done}")
            total += len(samples)
        print(f"[dry-run] total clips across {len(tier_dirs)} tiers: {total}")
        return

    ace_dir = args.ace_dir.resolve()
    ckpt_dir = (args.checkpoint_dir or ace_dir / "checkpoints").resolve()
    sys.path.insert(0, str(ace_dir))

    import torch
    from acestep.training.dataset_builder_modules.preprocess_audio import load_audio_stereo
    from acestep.training_v2.model_loader import (
        _resolve_dtype,
        load_decoder_for_training,
        load_silence_latent,
        load_vae,
        unload_models,
    )
    from acestep.training_v2.preprocess_vae import TARGET_SR, tiled_vae_encode

    pending = [td for td in tier_dirs if args.force or not (out_root / td.name / ".done").exists()]
    if not pending:
        print("all requested tiers already extracted (use --force to redo)")
        return

    dtype = _resolve_dtype(args.precision)
    device = args.device

    # Check if any sample across pending tiers lacks a cached Side-Step .pt tensor.
    need_vae = False
    for td in pending:
        ds = json.loads((td / "dataset.json").read_text(encoding="utf-8"))
        for s in ds["samples"]:
            af = resolve_audio_path(td, s)
            pt = (args.tensors.resolve() / td.name / f"{af.stem}.pt") if args.tensors else None
            if pt is None or not pt.exists():
                need_vae = True
                break
        if need_vae:
            break

    vae = None
    if need_vae:
        print("Loading VAE (for clips without cached Side-Step .pt latents)...", flush=True)
        vae = load_vae(str(ckpt_dir), device, args.precision)

    print(f"Loading DiT ({args.model_variant}) FSQ tokenizer and silence_latent...", flush=True)
    model = load_decoder_for_training(str(ckpt_dir), args.model_variant, device, args.precision)
    model.eval()
    silence_latent = load_silence_latent(str(ckpt_dir), device, args.precision, variant=args.model_variant)
    if silence_latent.dim() == 2:
        silence_latent = silence_latent.unsqueeze(0)
    model_device = next(model.parameters()).device
    model_dtype = next(model.parameters()).dtype
    silence_latent = silence_latent.to(device=model_device, dtype=model_dtype)

    try:
        for td in pending:
            ds = json.loads((td / "dataset.json").read_text(encoding="utf-8"))
            samples = ds["samples"]
            tier_out = out_root / td.name
            tier_out.mkdir(parents=True, exist_ok=True)
            jsonl_path = tier_out / "codes.jsonl"
            tmp_path = tier_out / "codes.jsonl.tmp"

            reused = 0
            encoded = 0
            records = []
            with torch.inference_mode():
                for i, s in enumerate(samples, 1):
                    af = resolve_audio_path(td, s)
                    pt = (args.tensors.resolve() / td.name / f"{af.stem}.pt") if args.tensors else None
                    if pt is not None and pt.exists():
                        data = torch.load(str(pt), map_location="cpu", weights_only=True)
                        latents = data["target_latents"]  # [T, 64]
                        reused += 1
                    else:
                        audio, _sr = load_audio_stereo(str(af), TARGET_SR, MAX_DURATION_S)
                        audio = audio.unsqueeze(0).to(device=device, dtype=vae.dtype)
                        latents = tiled_vae_encode(vae, audio, dtype).squeeze(0).cpu()
                        del audio
                        encoded += 1

                    if latents.dim() == 2:
                        hidden = latents.unsqueeze(0).to(device=model_device, dtype=model_dtype)
                    else:
                        hidden = latents.to(device=model_device, dtype=model_dtype)
                    t_lat = hidden.shape[1]
                    attn_mask = torch.ones((1, t_lat), dtype=torch.bool, device=model_device)
                    _, indices, _ = model.tokenize(hidden, silence_latent, attn_mask)
                    codes = [int(c) for c in indices.flatten().cpu().tolist()]

                    expected = math.ceil(t_lat / POOL_WINDOW)
                    if len(codes) != expected:
                        sys.exit(
                            f"{td.name}/{s['id']}: expected {expected} codes from {t_lat} latents, got {len(codes)}"
                        )
                    if any(c < 0 or c > MAX_AUDIO_CODE for c in codes):
                        bad = [c for c in codes if c < 0 or c > MAX_AUDIO_CODE][:5]
                        sys.exit(f"{td.name}/{s['id']}: out-of-range audio codes {bad}")

                    records.append({
                        "id": s["id"],
                        "song_id": s.get("song_id", ""),
                        "quality": s.get("quality", ""),
                        "duration": float(s["duration"]),
                        "caption": s["caption"],
                        "lyrics": s["lyrics"],
                        "language": s.get("language", "en"),
                        "num_latents": int(t_lat),
                        "codes": codes,
                    })
                    if i % 50 == 0 or i == len(samples):
                        print(f"  {td.name}: {i}/{len(samples)} (reused={reused}, vae={encoded})", flush=True)

            with open(tmp_path, "w", encoding="utf-8") as fh:
                for rec in records:
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            tmp_path.replace(jsonl_path)
            (tier_out / ".done").write_text(str(len(records)), encoding="utf-8")
            avg_codes = sum(len(r["codes"]) for r in records) / max(len(records), 1)
            print(f"{td.name:12s} extracted={len(records):4d}  avg_codes={avg_codes:6.1f} -> {jsonl_path}", flush=True)
    finally:
        unload_models(model, silence_latent, *([vae] if vae is not None else []))


if __name__ == "__main__":
    main()
