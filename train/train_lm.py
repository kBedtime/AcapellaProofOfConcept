"""Fine-tune ACE-Step 1.5's 5Hz LM (Qwen3) with a length curriculum (A100).

Runs inside ACE-Step's environment, from the ACE-Step repo:
    cd /content/ACE-Step-1.5 && uv run python /content/acapella/train/train_lm.py \\
        --codes-dir /content/lm_codes \\
        --output /content/drive/MyDrive/acapella_run/lm

Trains a PEFT LoRA (+ optional DoRA) adapter on the 5Hz semantic LM so it
learns this artist's cadence, flow, phrasing, delivery and ``[Aggressive x]``
dynamics, while the DiT adapter renders their vocal timbre and studio fidelity.

Prompt format matches ``acestep/llm_inference.py`` byte-for-byte:
  - System: ``# Instruction\\nGenerate audio semantic tokens based on the given conditions:\\n\\n``
  - Conditional user: ``# Caption\\n{caption}\\n\\n# Lyric\\n{lyrics}\\n``
  - Conditional CoT: ``<think>\\n{yaml}\\n</think>\\n\\n`` (mix of duration-only
    for ``use_cot_metas=False`` and caption+duration+language for CoT mode)
  - CFG-dropout user (15%): ``NO USER INPUT`` + ``<think>\\n\\n</think>\\n\\n``
  - Target: ``<|audio_code_N|>...<|im_end|>``
  - Cross-entropy loss is computed ONLY on audio code tokens + EOS (prompt and
    CoT prefix are masked with -100), so CoT formatting is never corrupted.

Loads the tokenizer and base LM once per run (saving ~90 s/stage of tokenizer
init), saves atomic resumable checkpoints every epoch, and copies each stage's
adapter to ``<output>/stages/<stage>/`` plus ``<output>/final/``.

Modes:
    --smoke     1 epoch of stage 1 into ``<output>/smoke``
    --dry-run   validate config, show schedule & sample prompts (safe on Mac)
    --stages    run only named stages (e.g. ``--stages s2_T2 s3_T3``)
    --val-songs optional song IDs held out for per-epoch val loss (default none)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import shutil
import sys
import time
from pathlib import Path

os.environ["MPLBACKEND"] = "Agg"  # Colab exports matplotlib_inline which isn't in ACE-Step's uv venv
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_LM_INSTRUCTION = "Generate audio semantic tokens based on the given conditions:"
MAX_AUDIO_CODE = 63999
CKPT_RE = re.compile(r"^epoch_(\d+)$")


def format_cot(metadata: dict) -> str:
    """Match LLMHandler._format_metadata_as_cot (sorted YAML inside <think>)."""
    import yaml

    cot_items = {}
    for key in ("bpm", "caption", "duration", "keyscale", "language", "timesignature"):
        if key in metadata and metadata[key] is not None:
            cot_items[key] = metadata[key]
    cot_yaml = yaml.dump(cot_items, allow_unicode=True, sort_keys=True).strip() if cot_items else ""
    return f"<think>\n{cot_yaml}\n</think>"


def build_prompt_parts(rec: dict, *, drop_cond: bool, full_cot: bool) -> tuple[str, str]:
    """Return (user_content, cot_text) matching LLMHandler.build_formatted_prompt_with_cot."""
    if drop_cond:
        return "NO USER INPUT", "<think>\n\n</think>"
    user_content = f"# Caption\n{rec['caption']}\n\n# Lyric\n{rec['lyrics']}\n"
    dur_int = max(1, int(round(float(rec["duration"]))))
    if full_cot:
        meta = {
            "caption": rec["caption"],
            "duration": dur_int,
            "language": rec.get("language", "en") or "en",
        }
    else:
        meta = {"duration": dur_int}
    return user_content, format_cot(meta)


def render_prefix(tokenizer, user_content: str, cot_text: str) -> str:
    """Exact replica of LLMHandler.build_formatted_prompt_with_cot."""
    formatted = tokenizer.apply_chat_template(
        [
            {"role": "system", "content": f"# Instruction\n{DEFAULT_LM_INSTRUCTION}\n\n"},
            {"role": "user", "content": user_content},
        ],
        tokenize=False,
        add_generation_prompt=True,
    )
    return formatted + cot_text + "\n\n"


def load_tier_records(codes_dir: Path, tier: str) -> list[dict]:
    p = codes_dir / tier / "codes.jsonl"
    if not p.exists():
        sys.exit(f"missing {p}; run train/extract_codes.py first")
    records = []
    with open(p, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    if not records:
        sys.exit(f"{p} is empty")
    return records


def latest_checkpoint(output: Path) -> tuple[int, Path | None]:
    ck = output / "checkpoints"
    best = (0, None)
    if ck.exists():
        for p in ck.iterdir():
            m = CKPT_RE.match(p.name)
            if m and p.is_dir() and (p / "training_state.pt").exists() and (p / "adapter_config.json").exists():
                best = max(best, (int(m.group(1)), p), key=lambda t: t[0])
    return best


def copy_adapter_only(src: Path, dst: Path) -> None:
    """Copy PEFT adapter files (excluding optimizer/training_state.pt)."""
    tmp = dst.with_name(dst.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True, exist_ok=True)
    for item in src.iterdir():
        if item.name == "training_state.pt":
            continue
        if item.is_file():
            shutil.copy2(item, tmp / item.name)
    shutil.rmtree(dst, ignore_errors=True)
    tmp.replace(dst)


def lr_multiplier(step: int, total_steps: int, warmup_steps: int, min_lr_ratio: float) -> float:
    if total_steps <= 1:
        return 1.0
    if warmup_steps > 0 and step < warmup_steps:
        return max(1e-3, (step + 1) / warmup_steps)
    denom = max(1, total_steps - warmup_steps)
    progress = min(1.0, max(0.0, (step - warmup_steps) / denom))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr_ratio + (1.0 - min_lr_ratio) * cosine


def build_code_id_table(tokenizer) -> list[int]:
    """O(1) lookup table: audio code int [0..63999] -> tokenizer token id."""
    tokens = [f"<|audio_code_{i}|>" for i in range(MAX_AUDIO_CODE + 1)]
    ids = tokenizer.convert_tokens_to_ids(tokens)
    unk = tokenizer.unk_token_id
    if len(ids) != MAX_AUDIO_CODE + 1 or any(i is None or i == unk for i in ids):
        sys.exit("LM tokenizer is missing <|audio_code_0..63999|> special tokens")
    if len(set(ids)) != len(ids):
        sys.exit("LM tokenizer has duplicate <|audio_code_N|> token IDs")
    return [int(i) for i in ids]


def encode_sample(
    rec: dict,
    tokenizer,
    code_ids: list[int],
    eos_id: int,
    *,
    drop_cond: bool,
    full_cot: bool,
    max_seq_len: int,
) -> tuple[list[int], list[int], bool]:
    """Build (input_ids, labels, was_truncated) with loss masked on prompt + CoT."""
    user_content, cot_text = build_prompt_parts(rec, drop_cond=drop_cond, full_cot=full_cot)
    prefix = render_prefix(tokenizer, user_content, cot_text)
    prefix_ids = tokenizer.encode(prefix, add_special_tokens=False)
    target_ids = [code_ids[c] for c in rec["codes"]] + [eos_id]
    input_ids = prefix_ids + target_ids
    labels = [-100] * len(prefix_ids) + target_ids
    truncated = False
    if len(input_ids) > max_seq_len:
        input_ids = input_ids[:max_seq_len]
        labels = labels[:max_seq_len]
        truncated = True
    return input_ids, labels, truncated


def dry_run_summary(cfg: dict, args) -> None:
    stages = cfg["stages"][:1] if args.smoke else cfg["stages"]
    if args.stages:
        stages = [st for st in stages if st["name"] in set(args.stages)]
    tcfg = cfg["train"]
    lcfg = cfg["lora"]
    grad_accum = int(tcfg["grad_accum"])
    val_songs = set(args.val_songs or [])

    print(f"[dry-run] LM model: {args.lm_model or cfg['lm_model']}")
    print(f"[dry-run] LoRA: r={lcfg['r']} alpha={lcfg['lora_alpha']} dropout={lcfg['lora_dropout']} "
          f"dora={lcfg['use_dora']} modules={lcfg['target_modules']}")
    print(f"[dry-run] Train: lr={tcfg['lr']} grad_accum={grad_accum} cfg_dropout={tcfg['cfg_dropout']} "
          f"cot_full_prob={tcfg['cot_full_prob']} precision={tcfg['precision']} "
          f"grad_ckpt={tcfg['gradient_checkpointing']}")

    total_epochs = 0
    total_opt_steps = 0
    sample_rec = None
    for st in stages:
        ep = 1 if args.smoke else int(st["epochs"])
        total_epochs += ep
        n_train = n_val = None
        codes_path = args.codes_dir / st["tier"] / "codes.jsonl" if args.codes_dir else None
        tiers_path = (ROOT / "data" / "tiers" / st["tier"] / "dataset.json")
        if codes_path and codes_path.exists():
            recs = load_tier_records(args.codes_dir, st["tier"])
            tr = [r for r in recs if r.get("song_id") not in val_songs]
            va = [r for r in recs if r.get("song_id") in val_songs]
            n_train, n_val = len(tr), len(va)
            sample_rec = sample_rec or tr[0]
        elif tiers_path.exists():
            ds = json.loads(tiers_path.read_text(encoding="utf-8"))
            recs = ds["samples"]
            tr = [r for r in recs if r.get("song_id") not in val_songs]
            va = [r for r in recs if r.get("song_id") in val_songs]
            n_train, n_val = len(tr), len(va)
            sample_rec = sample_rec or tr[0]

        if n_train is not None:
            steps = ep * math.ceil(n_train / grad_accum)
            total_opt_steps += steps
            print(f"[dry-run] {st['name']:8s} tier={st['tier']:10s} epochs={ep:2d} (running={total_epochs:2d}) "
                  f"train={n_train:4d} val={n_val:3d} opt_steps~{steps:4d}")
        else:
            print(f"[dry-run] {st['name']:8s} tier={st['tier']:10s} epochs={ep:2d} (running={total_epochs:2d})")

    if total_opt_steps:
        warmup = int(round(total_opt_steps * float(tcfg["warmup_ratio"])))
        print(f"[dry-run] total_epochs={total_epochs}  total_opt_steps~{total_opt_steps}  warmup_steps~{warmup}")

    if sample_rec:
        print("\n--- sample conditional prompt (duration-only CoT) ---")
        u, c = build_prompt_parts(sample_rec, drop_cond=False, full_cot=False)
        print(f"[SYSTEM]\n# Instruction\n{DEFAULT_LM_INSTRUCTION}\n")
        print(f"[USER]\n{u}[ASSISTANT PREFIX]\n{c}\n")
        print("--- sample conditional prompt (full CoT) ---")
        _, c2 = build_prompt_parts(sample_rec, drop_cond=False, full_cot=True)
        print(f"[ASSISTANT PREFIX]\n{c2}\n")
        print("--- sample CFG-dropout prompt ---")
        u3, c3 = build_prompt_parts(sample_rec, drop_cond=True, full_cot=False)
        print(f"[USER]\n{u3}\n[ASSISTANT PREFIX]\n{c3}\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ace-dir", type=Path, default=Path.cwd(), help="ACE-Step-1.5 repo path")
    ap.add_argument("--checkpoint-dir", type=Path, help="ACE-Step checkpoints (default <ace-dir>/checkpoints)")
    ap.add_argument("--lm-model", help="override lm_model from config (e.g. acestep-5Hz-lm-1.7B or acestep-5Hz-lm-4B)")
    ap.add_argument("--codes-dir", type=Path, required=True, help="directory with <tier>/codes.jsonl from extract_codes.py")
    ap.add_argument("--output", type=Path, required=True, help="output dir (keep on Google Drive)")
    ap.add_argument("--config", type=Path, default=ROOT / "train" / "lm_curriculum.json")
    ap.add_argument("--stages", nargs="*", help="optional subset of stage names")
    ap.add_argument("--val-songs", nargs="*", default=[], help="optional song IDs held out for per-epoch val loss")
    ap.add_argument("--smoke", action="store_true", help="1 epoch of stage 1 into <output>/smoke")
    ap.add_argument("--dry-run", action="store_true", help="validate config and print plan only")
    args = ap.parse_args()

    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    if args.dry_run:
        dry_run_summary(cfg, args)
        return

    ace_dir = args.ace_dir.resolve()
    ckpt_dir = (args.checkpoint_dir or ace_dir / "checkpoints").resolve()
    lm_model_name = args.lm_model or cfg["lm_model"]
    lm_model_path = Path(lm_model_name) if os.path.isabs(lm_model_name) else (ckpt_dir / lm_model_name)
    if not lm_model_path.exists():
        sys.exit(f"5Hz LM checkpoint not found at {lm_model_path}. Download it with:\n"
                 f"  cd {ace_dir} && uv run acestep-download --model {lm_model_name}")

    output = (args.output / "smoke") if args.smoke else args.output
    output = output.resolve()
    (output / "logs").mkdir(parents=True, exist_ok=True)
    (output / "checkpoints").mkdir(parents=True, exist_ok=True)
    (output / "stages").mkdir(parents=True, exist_ok=True)

    log_fh = open(output / "logs" / "train_lm.log", "a", encoding="utf-8", buffering=1)
    metrics_path = output / "logs" / "metrics.jsonl"

    def log(msg: str) -> None:
        print(msg, flush=True)
        log_fh.write(msg + "\n")

    def log_metric(row: dict) -> None:
        with open(metrics_path, "a", encoding="utf-8") as mfh:
            mfh.write(json.dumps(row) + "\n")

    stages = cfg["stages"][:1] if args.smoke else cfg["stages"]
    if args.stages:
        wanted = set(args.stages)
        stages = [st for st in stages if st["name"] in wanted]
        if not stages:
            sys.exit(f"no matching stages in {args.config} for {args.stages}")

    val_songs = set(args.val_songs)
    stage_plan = []
    running_epoch = 0
    grad_accum = int(cfg["train"]["grad_accum"])
    total_opt_steps = 0
    for st in stages:
        ep = 1 if args.smoke else int(st["epochs"])
        recs = load_tier_records(args.codes_dir.resolve(), st["tier"])
        train_recs = [r for r in recs if r.get("song_id") not in val_songs]
        val_recs = [r for r in recs if r.get("song_id") in val_songs]
        if not train_recs:
            sys.exit(f"{st['name']}: no training clips left after holding out {val_songs}")
        start_ep = running_epoch + 1
        end_ep = running_epoch + ep
        running_epoch = end_ep
        total_opt_steps += ep * math.ceil(len(train_recs) / grad_accum)
        stage_plan.append({
            "name": st["name"],
            "tier": st["tier"],
            "epochs": ep,
            "start_epoch": start_ep,
            "end_epoch": end_ep,
            "train": train_recs,
            "val": val_recs,
        })

    done_epoch, resume_ckpt = latest_checkpoint(output)
    if done_epoch >= running_epoch:
        log(f"LM curriculum already finished (checkpoint at epoch {done_epoch} >= {running_epoch}).")
        log_fh.close()
        return

    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    try:
        from torch.utils.tensorboard import SummaryWriter
        tb_writer = SummaryWriter(log_dir=str(output / "runs"))
    except Exception:  # noqa: BLE001
        tb_writer = None

    tcfg = cfg["train"]
    lcfg = cfg["lora"]
    seed = int(tcfg["seed"])
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    precision = tcfg["precision"]
    if precision == "bf16":
        dtype = torch.bfloat16
    elif precision == "fp16":
        dtype = torch.float16
    else:
        dtype = torch.float32
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    t0_tok = time.time()
    log(f"Loading tokenizer from {lm_model_path} (64k audio tokens, ~60-90s once)...")
    tokenizer = AutoTokenizer.from_pretrained(str(lm_model_path), use_fast=True)
    log(f"Tokenizer loaded in {time.time() - t0_tok:.1f}s (vocab={len(tokenizer)}, eos={tokenizer.eos_token!r}:{tokenizer.eos_token_id})")
    code_ids = build_code_id_table(tokenizer)
    eos_id = tokenizer.eos_token_id
    if eos_id is None:
        sys.exit("LM tokenizer has no eos_token_id")

    log(f"Loading base 5Hz LM ({lm_model_path.name}) in {dtype}...")
    base_model = AutoModelForCausalLM.from_pretrained(
        str(lm_model_path),
        torch_dtype=dtype,
        trust_remote_code=True,
    )
    base_model.config.use_cache = False
    if tcfg.get("gradient_checkpointing", True):
        base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        base_model.enable_input_require_grads()

    if resume_ckpt is not None:
        log(f"Resuming PEFT adapter from {resume_ckpt} (epoch {done_epoch})")
        model = PeftModel.from_pretrained(base_model, str(resume_ckpt), is_trainable=True)
    else:
        lora_config = LoraConfig(
            r=int(lcfg["r"]),
            lora_alpha=int(lcfg["lora_alpha"]),
            lora_dropout=float(lcfg["lora_dropout"]),
            target_modules=list(lcfg["target_modules"]),
            bias="none",
            task_type="CAUSAL_LM",
            use_dora=bool(lcfg.get("use_dora", True)),
        )
        model = get_peft_model(base_model, lora_config)

    model.to(device)
    trainable = [p for p in model.parameters() if p.requires_grad]
    n_train_params = sum(p.numel() for p in trainable)
    n_total_params = sum(p.numel() for p in model.parameters())
    log(f"Trainable params: {n_train_params:,} / {n_total_params:,} ({100 * n_train_params / n_total_params:.2f}%)")

    lr = float(tcfg["lr"])
    warmup_steps = int(round(total_opt_steps * float(tcfg["warmup_ratio"])))
    min_lr_ratio = float(tcfg["min_lr_ratio"])
    optimizer = torch.optim.AdamW(
        trainable,
        lr=lr,
        weight_decay=float(tcfg["weight_decay"]),
        betas=(0.9, 0.95),
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda s: lr_multiplier(s, total_opt_steps, warmup_steps, min_lr_ratio),
    )

    global_step = 0
    if resume_ckpt is not None:
        state = torch.load(str(resume_ckpt / "training_state.pt"), map_location="cpu", weights_only=False)
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        global_step = int(state["global_step"])
        if "rng_python" in state:
            random.setstate(state["rng_python"])
        if "rng_torch" in state:
            torch.set_rng_state(state["rng_torch"])
        if torch.cuda.is_available() and state.get("rng_cuda") is not None:
            torch.cuda.set_rng_state_all(state["rng_cuda"])
        log(f"Restored optimizer/scheduler at global_step={global_step}, lr={scheduler.get_last_lr()[0]:.2e}")

    cfg_dropout = float(tcfg["cfg_dropout"])
    cot_full_prob = float(tcfg["cot_full_prob"])
    max_seq_len = int(tcfg["max_seq_len"])
    max_grad_norm = float(tcfg["max_grad_norm"])
    log_every = int(tcfg["log_every"])
    use_autocast = device.type == "cuda" and dtype != torch.float32

    def evaluate_val(val_recs: list[dict]) -> tuple[float, float, float]:
        model.eval()
        total_nll = 0.0
        total_correct = 0
        total_tok = 0
        with torch.inference_mode():
            for rec in val_recs:
                in_ids, lbls, _ = encode_sample(
                    rec, tokenizer, code_ids, eos_id,
                    drop_cond=False, full_cot=False, max_seq_len=max_seq_len,
                )
                x = torch.tensor([in_ids], dtype=torch.long, device=device)
                y = torch.tensor([lbls], dtype=torch.long, device=device)
                with torch.autocast(device_type=device.type, dtype=dtype, enabled=use_autocast):
                    out = model(input_ids=x, labels=y)
                logits = out.logits[:, :-1, :]
                shift_y = y[:, 1:]
                valid = shift_y != -100
                n_v = int(valid.sum().item())
                if n_v > 0:
                    total_nll += float(out.loss.float().item()) * n_v
                    preds = logits.argmax(dim=-1)
                    total_correct += int((preds[valid] == shift_y[valid]).sum().item())
                    total_tok += n_v
        model.train()
        avg_loss = total_nll / max(total_tok, 1)
        ppl = math.exp(min(avg_loss, 20.0))
        acc = total_correct / max(total_tok, 1)
        return avg_loss, ppl, acc

    log(f"Starting LM curriculum: {len(stage_plan)} stage(s), {running_epoch} total epochs, ~{total_opt_steps} opt steps")

    for st in stage_plan:
        if done_epoch >= st["end_epoch"]:
            log(f"{st['name']}: done (checkpoint at epoch {done_epoch} >= {st['end_epoch']}), skipping")
            continue

        log(f"\n=== Stage {st['name']} ({st['tier']}, epochs {st['start_epoch']}..{st['end_epoch']}, "
            f"train={len(st['train'])}, val={len(st['val'])}) ===")

        for epoch in range(st["start_epoch"], st["end_epoch"] + 1):
            if epoch <= done_epoch:
                continue

            model.train()
            order = list(range(len(st["train"])))
            random.shuffle(order)

            ep_t0 = time.time()
            ep_loss_sum = 0.0
            ep_tok_sum = 0
            ep_correct_sum = 0
            ep_truncated = 0

            win_loss_sum = 0.0
            win_tok_sum = 0
            win_correct_sum = 0
            win_t0 = time.time()

            optimizer.zero_grad(set_to_none=True)
            n_samples = len(order)

            for idx_in_ep, sample_i in enumerate(order):
                rec = st["train"][sample_i]
                drop_cond = random.random() < cfg_dropout
                full_cot = (not drop_cond) and (random.random() < cot_full_prob)
                in_ids, lbls, trunc = encode_sample(
                    rec, tokenizer, code_ids, eos_id,
                    drop_cond=drop_cond, full_cot=full_cot, max_seq_len=max_seq_len,
                )
                if trunc:
                    ep_truncated += 1
                if all(v == -100 for v in lbls[1:]):
                    log(f"warning: skipping {rec['id']} (prompt >= max_seq_len={max_seq_len}, no target tokens)")
                    continue

                x = torch.tensor([in_ids], dtype=torch.long, device=device)
                y = torch.tensor([lbls], dtype=torch.long, device=device)

                # Scale by the actual micro-steps in this accumulation window (exact on tail window).
                win_start = (idx_in_ep // grad_accum) * grad_accum
                win_size = min(grad_accum, n_samples - win_start)

                with torch.autocast(device_type=device.type, dtype=dtype, enabled=use_autocast):
                    out = model(input_ids=x, labels=y)
                    loss = out.loss

                (loss / win_size).backward()

                with torch.no_grad():
                    shift_y = y[:, 1:]
                    valid = shift_y != -100
                    n_v = int(valid.sum().item())
                    if n_v > 0:
                        l_val = float(loss.float().item())
                        preds = out.logits[:, :-1, :].argmax(dim=-1)
                        n_ok = int((preds[valid] == shift_y[valid]).sum().item())
                        ep_loss_sum += l_val * n_v
                        ep_tok_sum += n_v
                        ep_correct_sum += n_ok
                        win_loss_sum += l_val * n_v
                        win_tok_sum += n_v
                        win_correct_sum += n_ok

                del x, y, out, loss

                is_step_boundary = ((idx_in_ep + 1) % grad_accum == 0) or (idx_in_ep + 1 == n_samples)
                if is_step_boundary:
                    grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable, max_grad_norm).item())
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                    global_step += 1

                    if global_step % log_every == 0 or idx_in_ep + 1 == n_samples:
                        w_loss = win_loss_sum / max(win_tok_sum, 1)
                        w_ppl = math.exp(min(w_loss, 20.0))
                        w_acc = win_correct_sum / max(win_tok_sum, 1)
                        w_dt = max(time.time() - win_t0, 1e-6)
                        tok_s = win_tok_sum / w_dt
                        cur_lr = scheduler.get_last_lr()[0]
                        vram = (torch.cuda.max_memory_allocated() / 1024**3) if torch.cuda.is_available() else 0.0
                        log(f"[{st['name']} ep {epoch}/{running_epoch} step {global_step}/{total_opt_steps}] "
                            f"loss={w_loss:.4f} ppl={w_ppl:.2f} acc={w_acc:.3f} lr={cur_lr:.2e} "
                            f"gnorm={grad_norm:.2f} tok/s={tok_s:.0f} vram={vram:.1f}G")
                        log_metric({
                            "type": "step", "stage": st["name"], "epoch": epoch, "step": global_step,
                            "loss": round(w_loss, 5), "ppl": round(w_ppl, 3), "acc": round(w_acc, 4),
                            "lr": cur_lr, "grad_norm": round(grad_norm, 4), "tok_s": round(tok_s, 1),
                        })
                        if tb_writer is not None:
                            tb_writer.add_scalar("lm/train_loss", w_loss, global_step)
                            tb_writer.add_scalar("lm/train_ppl", w_ppl, global_step)
                            tb_writer.add_scalar("lm/train_acc", w_acc, global_step)
                            tb_writer.add_scalar("lm/lr", cur_lr, global_step)
                            tb_writer.add_scalar("lm/grad_norm", grad_norm, global_step)
                        win_loss_sum = 0.0
                        win_tok_sum = 0
                        win_correct_sum = 0
                        win_t0 = time.time()

            ep_dt = time.time() - ep_t0
            ep_loss = ep_loss_sum / max(ep_tok_sum, 1)
            ep_ppl = math.exp(min(ep_loss, 20.0))
            ep_acc = ep_correct_sum / max(ep_tok_sum, 1)
            summary = (f"epoch {epoch}/{running_epoch} ({st['name']}) done in {ep_dt:.1f}s | "
                       f"train loss={ep_loss:.4f} ppl={ep_ppl:.2f} acc={ep_acc:.3f}")
            ep_row = {
                "type": "epoch", "stage": st["name"], "epoch": epoch, "step": global_step,
                "train_loss": round(ep_loss, 5), "train_ppl": round(ep_ppl, 3), "train_acc": round(ep_acc, 4),
                "seconds": round(ep_dt, 1), "truncated": ep_truncated,
            }
            if st["val"]:
                v_loss, v_ppl, v_acc = evaluate_val(st["val"])
                summary += f" | val loss={v_loss:.4f} ppl={v_ppl:.2f} acc={v_acc:.3f}"
                ep_row.update(val_loss=round(v_loss, 5), val_ppl=round(v_ppl, 3), val_acc=round(v_acc, 4))
                if tb_writer is not None:
                    tb_writer.add_scalar("lm/val_loss", v_loss, global_step)
                    tb_writer.add_scalar("lm/val_ppl", v_ppl, global_step)
                    tb_writer.add_scalar("lm/val_acc", v_acc, global_step)
            if ep_truncated:
                summary += f" (truncated={ep_truncated})"
            log(summary)
            log_metric(ep_row)

            # Atomic checkpoint save (adapter + optimizer/scheduler/RNG state).
            ckpt_dir = output / "checkpoints" / f"epoch_{epoch}"
            tmp_dir = output / "checkpoints" / f"epoch_{epoch}.tmp"
            shutil.rmtree(tmp_dir, ignore_errors=True)
            tmp_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(str(tmp_dir))
            torch.save(
                {
                    "epoch": epoch,
                    "global_step": global_step,
                    "stage_name": st["name"],
                    "lm_model": lm_model_name,
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "rng_python": random.getstate(),
                    "rng_torch": torch.get_rng_state(),
                    "rng_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                },
                tmp_dir / "training_state.pt",
            )
            shutil.rmtree(ckpt_dir, ignore_errors=True)
            tmp_dir.replace(ckpt_dir)

            # Always keep <output>/final updated with the latest adapter.
            copy_adapter_only(ckpt_dir, output / "final")

            # At stage end, snapshot the adapter for A/B listening.
            if epoch == st["end_epoch"]:
                stage_dst = output / "stages" / st["name"]
                copy_adapter_only(ckpt_dir, stage_dst)
                log(f"{st['name']}: LM adapter copied to {stage_dst}")

            (output / "lm_curriculum_state.json").write_text(
                json.dumps(
                    {
                        "lm_model": lm_model_name,
                        "last_stage": st["name"],
                        "epoch": epoch,
                        "global_step": global_step,
                        "checkpoint": str(ckpt_dir),
                    },
                    indent=1,
                ),
                encoding="utf-8",
            )

    if tb_writer is not None:
        tb_writer.close()
    log("\nLM curriculum finished.")
    log_fh.close()


if __name__ == "__main__":
    main()
