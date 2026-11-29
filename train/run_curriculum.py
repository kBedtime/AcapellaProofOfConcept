"""Run the length curriculum with ACE-Step 1.5's Side-Step trainer (L4 / A100).

For each stage in the curriculum JSON (default ``train/curriculum.json``):
  1. preprocess its tier into tensors once (marker file: <tensors>/<tier>/.done)
  2. train, resuming from the latest checkpoint, up to the stage's running
     epoch total
  3. copy the stage's final adapter to <output>/stages/<stage>/ for listening

Also handles two ACE-Step Side-Step quirks transparently via the launcher wrapper:
  - Calls ``acestep.training.path_safety.set_safe_root(<common_ancestor>)`` so
    tensors on local disk and checkpoints on Drive are both accepted.
  - When ``use_dora: true`` is set in the curriculum JSON with ``--adapter-type lora``,
    enables PEFT DoRA (``use_dora=True``) on ``LoraConfig`` and patches Side-Step's
    PEFT resume loader to use ``peft.set_peft_model_state_dict`` (Side-Step's raw
    ``decoder.load_state_dict(..., strict=False)`` silently misses PEFT adapter keys
    because saved safetensors strip the ``.default.`` adapter name segment).

Safe to re-run after a disconnect: finished stages are skipped, and an
unfinished one resumes from its latest checkpoint. Keep --output on Google
Drive so checkpoints survive the runtime.

    python train/run_curriculum.py --ace-dir /content/ACE-Step-1.5 \\
        --tiers data/tiers --tensors /content/tensors \\
        --output /content/drive/MyDrive/acapella_run_v2 \\
        --config train/curriculum_v2.json
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

os.environ["MPLBACKEND"] = "Agg"  # Colab exports matplotlib_inline which isn't in ACE-Step's uv venv

ROOT = Path(__file__).resolve().parent.parent
CKPT_RE = re.compile(r"^epoch_(\d+)")

# Inline launcher executed inside ACE-Step's venv python:
#   argv[1] = safe_root path
#   argv[2] = "1" to enable PEFT DoRA (use_dora=True) on LoraConfig, else "0"
#   argv[3:] = train_fixed CLI args
SIDESTEP_WRAPPER = r"""
import os, sys
safe_root = sys.argv.pop(1)
enable_dora = sys.argv.pop(1) == "1"

from acestep.training.path_safety import set_safe_root
set_safe_root(safe_root)

if enable_dora:
    import peft
    import acestep.training.lora_injection as _li
    _OrigLoraConfig = _li.LoraConfig
    def _DoRALoraConfig(*args, **kwargs):
        kwargs.setdefault("use_dora", True)
        return _OrigLoraConfig(*args, **kwargs)
    _li.LoraConfig = _DoRALoraConfig
    print("[curriculum] Enabled PEFT DoRA (use_dora=True) on DiT LoraConfig", flush=True)

# Fix Side-Step's PEFT resume bug: adapter_model.safetensors strips `.default.` from keys,
# so decoder.load_state_dict(sd, strict=False) silently drops all PEFT weights on resume.
# Patch resume_checkpoint so PEFT checkpoints load via peft.set_peft_model_state_dict().
import acestep.training_v2.trainer_helpers as _th
import acestep.training_v2.trainer_fixed as _tf
_orig_resume = _th.resume_checkpoint

def _fixed_resume_checkpoint(trainer, resume_path, optimizer, scheduler):
    from pathlib import Path
    import torch
    from safetensors.torch import load_file
    from peft import PeftModel, set_peft_model_state_dict
    from acestep.training.lora_checkpoint import load_training_checkpoint
    from acestep.training_v2.ui import TrainingUpdate

    ckpt_dir = Path(resume_path)
    if ckpt_dir.is_file():
        ckpt_dir = ckpt_dir.parent
    if (ckpt_dir / "lokr_weights.safetensors").exists() or trainer.adapter_type == "lokr":
        return (yield from _orig_resume(trainer, resume_path, optimizer, scheduler))

    module = trainer.module
    ckpt_info = load_training_checkpoint(
        str(ckpt_dir), optimizer=optimizer, scheduler=scheduler, device=module.device
    )
    aw_path = None
    if ckpt_info.get("adapter_path"):
        for fname in ("adapter_model.safetensors", "adapter_model.bin"):
            cand = os.path.join(ckpt_info["adapter_path"], fname)
            if os.path.exists(cand):
                aw_path = cand
                break
    if not aw_path:
        yield TrainingUpdate(0, 0.0, f"[WARN] Adapter weights not found in {ckpt_dir}", kind="warn")
        return None

    sd = load_file(aw_path) if aw_path.endswith(".safetensors") else torch.load(
        aw_path, map_location=module.device, weights_only=True
    )
    decoder = module.model.decoder
    while hasattr(decoder, "_forward_module"):
        decoder = decoder._forward_module
    if isinstance(decoder, PeftModel):
        incompat = set_peft_model_state_dict(decoder, sd)
        missing_lora = [k for k in incompat.missing_keys if "lora_" in k]
        if incompat.unexpected_keys or missing_lora:
            raise RuntimeError(f"PEFT resume mismatch: unexpected={incompat.unexpected_keys[:5]}, missing_lora={missing_lora[:5]}")
        print(f"[curriculum] Resumed PEFT adapter ({len(sd)} tensors) via set_peft_model_state_dict from {aw_path}", flush=True)
    else:
        decoder.load_state_dict(sd, strict=False)

    start_epoch = ckpt_info["epoch"]
    g_step = ckpt_info["global_step"]
    parts = [f"[OK] Resumed PEFT from epoch {start_epoch}, step {g_step}"]
    if ckpt_info.get("loaded_optimizer"):
        parts.append("optimizer OK")
    if ckpt_info.get("loaded_scheduler"):
        parts.append("scheduler OK")
    yield TrainingUpdate(0, 0.0, ", ".join(parts), kind="info")
    return (start_epoch, g_step)

_th.resume_checkpoint = _fixed_resume_checkpoint
_tf.resume_checkpoint = _fixed_resume_checkpoint

from acestep.training_v2.cli.train_fixed import main
sys.exit(main())
""".strip()


def flags(d: dict) -> list[str]:
    out = []
    for k, v in d.items():
        if v is True:
            out.append(k)
        elif isinstance(v, list):
            if v:
                out += [k, *(str(x) for x in v)]
        elif v is not False and v is not None:
            out += [k, str(v)]
    return out


def latest_checkpoint(output: Path) -> tuple[int, Path | None]:
    ck = output / "checkpoints"
    best = (0, None)
    if ck.exists():
        for p in ck.iterdir():
            m = CKPT_RE.match(p.name)
            if m and p.is_dir() and (p / "training_state.pt").exists():
                best = max(best, (int(m.group(1)), p), key=lambda t: t[0])
    return best


def run(cmd: list[str], cwd: Path, log: Path, dry: bool, env: dict[str, str] | None = None) -> None:
    printable = [("<wrapper>" if i > 0 and cmd[i - 1] == "-c" else x) for i, x in enumerate(cmd)]
    print(f"\n$ (cd {cwd} && " + " ".join(printable) + ")", flush=True)
    if dry:
        return
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "a") as fh:
        p = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in p.stdout:
            sys.stdout.write(line); fh.write(line)
        if p.wait() != 0:
            sys.exit(f"command failed (exit {p.returncode}); see {log}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ace-dir", required=True, type=Path)
    ap.add_argument("--checkpoint-dir", type=Path, help="ACE-Step model checkpoints (default <ace-dir>/checkpoints)")
    ap.add_argument("--tiers", type=Path, default=ROOT / "data" / "tiers")
    ap.add_argument("--tensors", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--config", type=Path, default=ROOT / "train" / "curriculum.json")
    ap.add_argument("--stages", nargs="*")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    cfg = json.loads(args.config.read_text())
    ace = args.ace_dir.resolve()
    ckpt_dir = (args.checkpoint_dir or ace / "checkpoints").resolve()
    save_every = cfg["save_every"]
    for st in cfg["stages"]:
        assert st["epochs"] % save_every == 0, f"{st['name']}: epochs must be a multiple of save_every"

    stages = cfg["stages"][:1] if args.smoke else cfg["stages"]
    output = ((args.output / "smoke") if args.smoke else args.output).resolve()
    tensors_root = args.tensors.resolve()
    run_cwd = Path(os.path.commonpath([os.path.realpath(ace), os.path.realpath(tensors_root), os.path.realpath(output)]))
    venv_py = ace / ".venv" / "bin" / "python"
    py_cmd = [str(venv_py)] if venv_py.exists() else ["uv", "run", "--project", str(ace), "python"]
    use_dora = "1" if cfg.get("use_dora", False) else "0"
    base = py_cmd + ["-c", SIDESTEP_WRAPPER, str(run_cwd), use_dora, "--yes",
                     "--checkpoint-dir", str(ckpt_dir), "--model-variant", cfg["model_variant"]]
    run_env = {
        **os.environ,
        "MPLBACKEND": "Agg",
        "PYTORCH_CUDA_ALLOC_CONF": os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True"),
        "PYTHONPATH": str(ace) + (os.pathsep + os.environ["PYTHONPATH"] if os.environ.get("PYTHONPATH") else ""),
    }
    total = 0
    for st in stages:
        epochs = 1 if args.smoke else st["epochs"]
        total += epochs
        if args.stages and st["name"] not in args.stages:
            continue
        tier_dir = (args.tiers / st["tier"]).resolve()
        tens = (tensors_root / st["tier"]).resolve()
        log = output / "logs" / f"{st['name']}.log"

        # 1. preprocess once per tier
        if not (tens / ".done").exists():
            run(base + ["--preprocess", "--dataset-json", str(tier_dir / "dataset.json"),
                        "--audio-dir", str(tier_dir), "--tensor-output", str(tens)], run_cwd, log, args.dry_run, run_env)
            if not args.dry_run:
                n = len(list(tens.rglob("*.pt")))
                if n == 0:
                    sys.exit(f"preprocessing wrote no tensors to {tens}; see {log}")
                (tens / ".done").write_text(str(n))
                print(f"preprocessed {st['tier']}: {n} tensor files")

        # 2. train up to this stage's running total
        done_epoch, ck = latest_checkpoint(output)
        if done_epoch >= total:
            print(f"{st['name']}: done (checkpoint at epoch {done_epoch} >= {total}), skipping")
            continue
        cmd = base + ["--dataset-dir", str(tens), "--output-dir", str(output),
                      "--epochs", str(total), "--save-every", str(1 if args.smoke else save_every)]
        cmd += flags(cfg["train_args"])
        if ck is not None:
            cmd += ["--resume-from", str(ck)]
        run(cmd, run_cwd, log, args.dry_run, run_env)
        if args.dry_run:
            continue

        end_epoch, ck = latest_checkpoint(output)
        if end_epoch < total:
            sys.exit(f"{st['name']}: expected a checkpoint at epoch {total}, latest is {end_epoch} "
                     f"({ck}). Check how Side-Step names/saves checkpoints in {log}.")
        # 3. keep this stage's adapter for A/B listening
        final = output / "final"
        if final.exists():
            dst = output / "stages" / st["name"]
            shutil.rmtree(dst, ignore_errors=True)
            shutil.copytree(final, dst)
            print(f"{st['name']}: adapter copied to {dst}")
        (output / "curriculum_state.json").write_text(json.dumps(
            {"last_stage": st["name"], "epoch": end_epoch, "checkpoint": str(ck)}, indent=1))

    print("\ncurriculum finished" if not args.dry_run else "\n(dry run)")


if __name__ == "__main__":
    main()
