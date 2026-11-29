"""Generate acapellas with ACE-Step 1.5 (+ optional DiT & 5Hz LM adapters). A100.

Run inside ACE-Step's environment, from the ACE-Step repo:
    cd /content/ACE-Step-1.5 && uv run python /content/acapella/infer/generate.py ...

Modes
  single   one lyric file, a few seeds
      --lyrics song.txt --duration 40 --seeds 1 2 3
  sweep    grid over DiT sampler settings on fixed seeds (baseline, or to tune an adapter)
      --sweep --lyrics song.txt
  aggr     the same lines at several "[Aggressive x]" values, to check the tag registers
      --aggr -0.8 -0.3 0.3 0.8 --lyrics song.txt
      then score the outputs:  python prep/intensity.py --score <out>

5Hz LM modes
  - Omit ``--thinking`` and ``--lm-adapter``: DiT-only (fast baseline, LM planner off).
  - ``--thinking``: enable stock 5Hz LM semantic code generation.
  - ``--lm-adapter <dir>`` (implies ``--thinking``): load our trained PEFT LoRA/DoRA
    adapter on top of the 5Hz LM, merged in RAM for ``pt`` (or merged to a local
    cache dir for ``vllm``), scaled via ``--lm-scale`` (0..1+).

Every run writes <out>/manifest.csv (one row per file, with all settings).

Notes from ACE-Step's source:
  - base model: CFG on (guidance_scale), ~50 steps, shift 1.0. Turbo ignores CFG.
  - DiT adapters need quantization=None; add_lora takes the adapter *directory*
    (<run>/final, <run>/stages/<stage>, or a checkpoints/epoch_* folder).
  - there is no DiT negative prompt: the quality tag steers through CFG
    (caption vs. no caption), so always include "clean studio recording".
  - the 5Hz LM DOES support CFG (lm_cfg_scale, lm_negative_prompt="NO USER INPUT").
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import os
import re
import shutil
import sys
import time
from pathlib import Path

os.environ["MPLBACKEND"] = "Agg"  # Colab exports matplotlib_inline which isn't in ACE-Step's uv venv

CAPTION = "a cappella, solo male rap vocal, no instruments, no beat, clean studio recording"
AGGR_RE = re.compile(r"^\[Aggressive -?\d(?:\.\d)?\]\s*")

SWEEP = {  # base-model grid; edit freely
    "guidance": [3.0, 5.0, 7.0],
    "infer_method": ["ode", "sde"],
    "use_adg": [False, True],
    "cfg_interval_end": [1.0, 0.85],
}


def with_aggr(lyrics: str, value: float | None) -> str:
    """Set (or strip, if value is None) an [Aggressive x] tag on every lyric line."""
    out = []
    for ln in lyrics.splitlines():
        s = ln.strip()
        if not s or (s.startswith("[") and not AGGR_RE.match(s)):
            out.append(ln)
            continue  # blank or section header
        s = AGGR_RE.sub("", s)
        out.append(s if value is None else f"[Aggressive {value + 0.0:.1f}] {s}")
    return "\n".join(out) + "\n"


def apply_peft_adapter_merged(base_model, adapter_dir: Path, scale: float):
    """Merge a PEFT LoRA/DoRA adapter into base_model in RAM, exact for any scale.

    For scale != 1.0, interpolates W = (1 - scale) * W_base + scale * W_merged
    on adapted parameters so DoRA magnitude vectors scale accurately down to 0.0.
    """
    import torch
    from peft import PeftModel

    if scale <= 0.0:
        return base_model

    orig_weights: dict[str, torch.Tensor] = {}
    if abs(scale - 1.0) > 1e-6:
        # Snapshot only 2D linear weights (adapted layers) to CPU RAM before merging.
        for name, param in base_model.named_parameters():
            if param.ndim == 2 and "embed" not in name and "lm_head" not in name:
                orig_weights[name] = param.detach().cpu().clone()

    peft_model = PeftModel.from_pretrained(base_model, str(adapter_dir))
    merged = peft_model.merge_and_unload()

    if orig_weights:
        with torch.no_grad():
            for name, param in merged.named_parameters():
                if name in orig_weights:
                    base_w = orig_weights[name].to(device=param.device, dtype=param.dtype)
                    param.data.mul_(scale).add_(base_w, alpha=1.0 - scale)
        orig_weights.clear()

    return merged


def merge_lm_to_cache(base_path: Path, adapter_dir: Path, scale: float, cache_root: Path) -> Path:
    """Merge base 5Hz LM + PEFT adapter into a local HF directory (needed for vllm)."""
    import torch
    from transformers import AutoModelForCausalLM

    adapter_file = adapter_dir / "adapter_model.safetensors"
    mtime = int(adapter_file.stat().st_mtime) if adapter_file.exists() else 0
    key = hashlib.md5(f"{base_path}:{adapter_dir.resolve()}:{scale:.4f}:{mtime}".encode()).hexdigest()[:10]
    # Keep base model name in dir name so ACE-Step's get_lm_model_size() detects 0.6B/1.7B/4B.
    dst = cache_root / f"{base_path.name}_merged_{key}"
    if (dst / ".merged_ok").exists():
        print(f"Reusing merged LM checkpoint: {dst}")
        return dst

    tmp = dst.with_name(dst.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True, exist_ok=True)
    print(f"Merging 5Hz LM ({base_path.name} + {adapter_dir} @ scale={scale}) -> {dst} ...", flush=True)
    base = AutoModelForCausalLM.from_pretrained(str(base_path), torch_dtype=torch.bfloat16, trust_remote_code=True)
    merged = apply_peft_adapter_merged(base, adapter_dir, scale)
    merged.save_pretrained(str(tmp), safe_serialization=True)
    del merged, base
    # Copy tokenizer & config assets from base model (excluding weight shards).
    for item in base_path.iterdir():
        if item.is_file() and not item.name.endswith((".safetensors", ".bin")) and not (tmp / item.name).exists():
            shutil.copy2(item, tmp / item.name)
    (tmp / ".merged_ok").write_text("ok", encoding="utf-8")
    shutil.rmtree(dst, ignore_errors=True)
    tmp.replace(dst)
    return dst


class Generator:
    def __init__(
        self,
        ace_dir: Path,
        config_path: str,
        adapter: str | None,
        scale: float,
        *,
        thinking: bool = False,
        lm_model: str = "acestep-5Hz-lm-1.7B",
        lm_adapter: str | None = None,
        lm_scale: float = 1.0,
        lm_backend: str = "auto",
        lm_merge_cache: Path | None = None,
    ):
        sys.path.insert(0, str(ace_dir))
        os.chdir(ace_dir)
        from acestep.handler import AceStepHandler
        from acestep.inference import GenerationConfig, GenerationParams, generate_music
        from acestep.llm_inference import LLMHandler

        self.GP, self.GC, self.gen = GenerationParams, GenerationConfig, generate_music
        self.dit = AceStepHandler()
        msg, ok = self.dit.initialize_service(
            project_root=str(ace_dir),
            config_path=config_path,
            device="cuda",
            quantization=None,
        )
        print(msg)
        if not ok:
            sys.exit("ACE-Step failed to initialize (see message above)")

        self.llm = LLMHandler()
        self.llm_ready = False
        self.ace_dir = ace_dir
        self.thinking = bool(thinking or lm_adapter)
        self.lm_model = lm_model
        self.lm_adapter = Path(lm_adapter).resolve() if lm_adapter else None
        self.lm_scale = float(lm_scale)
        self.lm_backend = lm_backend
        self.lm_merge_cache = lm_merge_cache or Path("/tmp/acapella_lm_merged")

        if adapter:
            print(self.dit.add_lora(adapter))
            if abs(scale - 1.0) > 1e-6:
                print(self.dit.set_lora_scale(scale))
            print(self.dit.get_lora_status())

        if self.thinking:
            self.init_lm()

    def init_lm(self):
        ckpt_dir = self.ace_dir / "checkpoints"
        base_lm_path = Path(self.lm_model) if os.path.isabs(self.lm_model) else (ckpt_dir / self.lm_model)
        if not base_lm_path.exists():
            sys.exit(f"5Hz LM checkpoint not found at {base_lm_path}")

        # Default backend: "pt" when using an LM adapter (merges in RAM in ~1s with 0 disk copy),
        # otherwise try vllm then pt.
        if self.lm_backend == "auto":
            backends = ("pt",) if self.lm_adapter else ("vllm", "pt")
        else:
            backends = (self.lm_backend,)

        for backend in backends:
            try:
                model_arg = self.lm_model
                if self.lm_adapter and backend == "vllm":
                    merged_dir = merge_lm_to_cache(base_lm_path, self.lm_adapter, self.lm_scale, self.lm_merge_cache)
                    model_arg = str(merged_dir)

                msg, ok = self.llm.initialize(
                    checkpoint_dir=str(ckpt_dir),
                    lm_model_path=model_arg,
                    backend=backend,
                    device="cuda",
                )
                print(msg)
                if not ok:
                    raise RuntimeError(msg)

                if self.lm_adapter and backend == "pt":
                    print(f"Merging LM adapter {self.lm_adapter} (scale={self.lm_scale}) into PyTorch LM...", flush=True)
                    self.llm.llm = apply_peft_adapter_merged(self.llm.llm, self.lm_adapter, self.lm_scale)
                    self.llm.llm = self.llm.llm.to(device=self.llm.device, dtype=self.llm.dtype).eval()

                self.llm_ready = True
                print(f"LM ready (model={self.lm_model}, adapter={self.lm_adapter or 'none'}, "
                      f"scale={self.lm_scale}, backend={self.llm.llm_backend})")
                return
            except Exception as e:  # noqa: BLE001
                print(f"LM backend {backend} failed: {e}")
        sys.exit("could not initialize the LM")

    def __call__(
        self,
        lyrics: str,
        duration: float,
        seed: int,
        steps: int,
        guidance: float,
        infer_method: str,
        use_adg: bool,
        cfg_interval_end: float,
        out_dir: Path,
        caption: str = CAPTION,
        *,
        lm_cfg_scale: float = 2.0,
        lm_temperature: float = 0.85,
        lm_top_p: float = 0.9,
        lm_negative_prompt: str = "NO USER INPUT",
        use_cot_metas: bool = False,
    ) -> list[Path]:
        params = self.GP(
            caption=caption,
            lyrics=lyrics,
            duration=duration,
            instrumental=False,
            vocal_language="en",
            inference_steps=steps,
            guidance_scale=guidance,
            shift=1.0,
            infer_method=infer_method,
            use_adg=use_adg,
            cfg_interval_start=0.0,
            cfg_interval_end=cfg_interval_end,
            seed=seed,
            thinking=self.thinking,
            lm_cfg_scale=lm_cfg_scale,
            lm_temperature=lm_temperature,
            lm_top_p=lm_top_p,
            lm_negative_prompt=lm_negative_prompt,
            use_cot_metas=use_cot_metas if self.thinking else False,
            use_cot_caption=False,
            use_cot_language=False,
        )
        config = self.GC(batch_size=1, use_random_seed=False, seeds=[seed], audio_format="flac")
        tmp = out_dir / "_tmp"
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True)
        try:
            self.gen(self.dit, self.llm, params, config, save_dir=str(tmp))
        except Exception as e:  # noqa: BLE001
            if self.llm_ready:
                raise
            print(f"generate_music failed without an LM ({e!r}); initializing the LM and retrying")
            self.init_lm()
            self.gen(self.dit, self.llm, params, config, save_dir=str(tmp))
        files = sorted(p for p in tmp.rglob("*") if p.suffix in (".flac", ".wav", ".mp3"))
        return files


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ace-dir", type=Path, default=Path.cwd())
    ap.add_argument("--model", default="acestep-v15-base", help="DiT checkpoint folder name")
    ap.add_argument("--adapter", help="DiT adapter directory; omit for the base model")
    ap.add_argument("--scale", type=float, default=1.0, help="DiT adapter strength 0-1")

    ap.add_argument("--thinking", action="store_true", help="enable 5Hz LM semantic code generation")
    ap.add_argument("--lm-model", default="acestep-5Hz-lm-1.7B", help="5Hz LM folder name or merged checkpoint path")
    ap.add_argument("--lm-adapter", help="trained 5Hz LM PEFT adapter directory (implies --thinking)")
    ap.add_argument("--lm-scale", type=float, default=1.0, help="5Hz LM adapter strength 0-1")
    ap.add_argument("--lm-backend", default="auto", choices=["auto", "pt", "vllm"])
    ap.add_argument("--lm-cfg-scale", type=float, default=2.0, help="5Hz LM CFG scale for audio codes")
    ap.add_argument("--lm-temperature", type=float, default=0.85, help="5Hz LM sampling temperature")
    ap.add_argument("--lm-top-p", type=float, default=0.9, help="5Hz LM nucleus sampling top-p")
    ap.add_argument("--lm-negative-prompt", default="NO USER INPUT", help="5Hz LM negative prompt for CFG")
    ap.add_argument("--use-cot-metas", action="store_true", help="let LM generate BPM/keyscale/timesig CoT")

    ap.add_argument("--lyrics", type=Path, required=True)
    ap.add_argument("--caption", default=CAPTION)
    ap.add_argument("--duration", type=float, default=40)
    ap.add_argument("--seeds", type=int, nargs="+", default=[11, 22, 33])
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--guidance", type=float, default=5.0)
    ap.add_argument("--infer-method", default="ode", choices=["ode", "sde"])
    ap.add_argument("--use-adg", action="store_true")
    ap.add_argument("--cfg-interval-end", type=float, default=1.0)
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--aggr", type=float, nargs="+", help="aggressiveness values to compare")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    thinking = bool(args.thinking or args.lm_adapter)
    lyrics = args.lyrics.read_text(encoding="utf-8")
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    g = Generator(
        args.ace_dir.resolve(),
        args.model,
        args.adapter,
        args.scale,
        thinking=thinking,
        lm_model=args.lm_model,
        lm_adapter=args.lm_adapter,
        lm_scale=args.lm_scale,
        lm_backend=args.lm_backend,
    )

    base = {
        "guidance": args.guidance,
        "infer_method": args.infer_method,
        "use_adg": args.use_adg,
        "cfg_interval_end": args.cfg_interval_end,
    }
    if args.sweep:
        grid = [dict(zip(SWEEP, v)) for v in itertools.product(*SWEEP.values())]
    else:
        grid = [base]
    aggr_values = args.aggr if args.aggr else [None]

    rows, t0 = [], time.time()
    man = args.out / "manifest.csv"
    for setting, aggr, seed in itertools.product(grid, aggr_values, args.seeds):
        lyr = with_aggr(lyrics, aggr) if aggr is not None else lyrics
        name = (
            f"g{setting['guidance']}_{setting['infer_method']}_adg{int(setting['use_adg'])}"
            f"_cie{setting['cfg_interval_end']}"
            + (f"_lm{args.lm_scale:.1f}" if args.lm_adapter else ("_lm0" if thinking else ""))
            + (f"_aggr{aggr:+.1f}" if aggr is not None else "")
            + f"_s{seed}"
        )
        files = g(
            lyr,
            args.duration,
            seed,
            args.steps,
            setting["guidance"],
            setting["infer_method"],
            setting["use_adg"],
            setting["cfg_interval_end"],
            args.out,
            args.caption,
            lm_cfg_scale=args.lm_cfg_scale,
            lm_temperature=args.lm_temperature,
            lm_top_p=args.lm_top_p,
            lm_negative_prompt=args.lm_negative_prompt,
            use_cot_metas=args.use_cot_metas,
        )
        for k, f in enumerate(files):
            dst = args.out / f"{name}{'' if k == 0 else f'_{k}'}{f.suffix}"
            shutil.move(str(f), dst)
            rows.append({
                "file": dst.name,
                "seed": seed,
                "aggr": "" if aggr is None else aggr,
                "adapter": args.adapter or "",
                "scale": args.scale,
                "thinking": int(thinking),
                "lm_model": args.lm_model if thinking else "",
                "lm_adapter": args.lm_adapter or "",
                "lm_scale": args.lm_scale if args.lm_adapter else "",
                "lm_cfg_scale": args.lm_cfg_scale if thinking else "",
                "lm_temperature": args.lm_temperature if thinking else "",
                "steps": args.steps,
                "duration": args.duration,
                **setting,
            })
            print(f"[{time.time() - t0:6.0f}s] {dst.name}", flush=True)
        with open(man, "w", newline="") as fh:  # rewrite each time so a crash keeps what's done
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    shutil.rmtree(args.out / "_tmp", ignore_errors=True)
    print(f"\n{len(rows)} files in {args.out}")


if __name__ == "__main__":
    main()
