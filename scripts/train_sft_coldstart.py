"""LoRA SFT cold-start warmup on Qwen2.5-7B-Instruct (also evaluates as Baseline B5)."""

from __future__ import annotations

import argparse
import json
import math
import random
from collections import Counter
from pathlib import Path
from typing import Any



def _encode_with_assistant_mask(
    tokenizer: Any,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    max_length: int,
) -> dict[str, torch.Tensor] | None:
    import torch

    text = tokenizer.apply_chat_template(
        messages,
        tools=tools,
        tokenize=False,
        add_generation_prompt=False,
    )
    input_ids = tokenizer.encode(text, add_special_tokens=False)
    if len(input_ids) > max_length:
        return None

    im_start_id = tokenizer.convert_tokens_to_ids("<|im_start|>")
    im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    asst_prefix = tokenizer.encode("assistant\n", add_special_tokens=False)

    labels = [-100] * len(input_ids)
    i = 0
    matched_spans = 0
    prefix_len = len(asst_prefix)
    while i < len(input_ids):
        if (
            input_ids[i] == im_start_id
            and input_ids[i + 1 : i + 1 + prefix_len] == asst_prefix
        ):
            start = i + 1 + prefix_len
            end = start
            while end < len(input_ids) and input_ids[end] != im_end_id:
                end += 1
            if end < len(input_ids):
                end += 1  # Include <|im_end|> so policy learns to stop turn cleanly
            for j in range(start, end):
                labels[j] = input_ids[j]
            matched_spans += 1
            i = end
        else:
            i += 1

    if matched_spans == 0:
        return None

    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "attention_mask": torch.ones(len(input_ids), dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
    }


def normalize_accumulated_gradients(parameters: Any, accum_count: int) -> None:
    """Average this window's per-sample gradients, including a partial tail."""
    if accum_count <= 0:
        raise ValueError("accum_count must be positive")
    for parameter in parameters:
        if parameter.grad is not None:
            parameter.grad.div_(accum_count)


def main() -> None:
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

    parser = argparse.ArgumentParser(description="LoRA SFT cold-start for SciGraph-RL (B5).")
    parser.add_argument("--model-path", type=Path, default=Path("/workspace/.cache/modelscope/qwen2.5-7b-instruct"))
    parser.add_argument("--sft-jsonl", type=Path, default=Path("/workspace/data/processed/sciroute_sft_train.jsonl"))
    parser.add_argument("--output-dir", type=Path, default=Path("/workspace/checkpoints/qwen2.5-7b-sft-merged"))
    parser.add_argument("--log-path", type=Path, default=Path("/workspace/results/sft_train_log.json"))
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--max-length", type=int, default=4096)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    tokenizer = AutoTokenizer.from_pretrained(str(args.model_path), local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    raw_rows = [json.loads(line) for line in args.sft_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    samples: list[dict[str, torch.Tensor]] = []
    skipped_len = 0
    category_total: Counter[str] = Counter()
    category_kept: Counter[str] = Counter()
    for r in raw_rows:
        category = str(r.get("category", "unknown"))
        category_total[category] += 1
        encoded = _encode_with_assistant_mask(tokenizer, r["messages"], r["tools"], max_length=args.max_length)
        if encoded is None:
            skipped_len += 1
        else:
            samples.append(encoded)
            category_kept[category] += 1

    retention = {cat: {"total": n, "kept": category_kept[cat], "retention": category_kept[cat] / n}
                 for cat, n in sorted(category_total.items())}
    print("Category length retention:", json.dumps(retention, ensure_ascii=False))
    if any(stats["retention"] <= 0.98 for stats in retention.values()):
        raise ValueError("SFT category retention must exceed 98%; increase --max-length or shorten trajectories before training")
    if args.grad_accum < 1:
        raise ValueError("--grad-accum must be positive")
    assert len(samples) >= 80, f"Too few encoded SFT samples: {len(samples)}"
    max_seq_len = max(int(s["input_ids"].shape[0]) for s in samples)
    unmasked_preview = [int(x) for x, y in zip(samples[0]["input_ids"].tolist(), samples[0]["labels"].tolist()) if y != -100]
    print(f"Loaded {len(samples)} SFT samples (skipped_overlen={skipped_len}, max_len={max_seq_len})")
    print("Sample[0] unmasked target preview:", tokenizer.decode(unmasked_preview[:160]))

    model = AutoModelForCausalLM.from_pretrained(
        str(args.model_path),
        torch_dtype=torch.bfloat16,
        local_files_only=True,
    )
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()

    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model.to(device)

    total_opt_steps = max(1, math.ceil(len(samples) / args.grad_accum) * args.epochs)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=max(1, total_opt_steps // 10),
        num_training_steps=total_opt_steps,
    )

    step_logs: list[dict[str, Any]] = []
    opt_step = 0
    model.train()
    optimizer.zero_grad()

    for epoch in range(1, args.epochs + 1):
        indices = list(range(len(samples)))
        random.shuffle(indices)
        epoch_losses: list[float] = []
        accum_loss = 0.0
        accum_count = 0

        for pos, idx in enumerate(indices, start=1):
            batch = {k: v.unsqueeze(0).to(device) for k, v in samples[idx].items()}
            outputs = model(**batch)
            outputs.loss.backward()
            raw_loss = float(outputs.loss.detach().cpu())
            epoch_losses.append(raw_loss)
            accum_loss += raw_loss
            accum_count += 1

            if pos % args.grad_accum == 0 or pos == len(indices):
                # Normalize by the actual number of samples in this accumulation
                # window, including the final partial batch, before clipping.
                normalize_accumulated_gradients(model.parameters(), accum_count)
                grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).cpu())
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                opt_step += 1
                avg_batch_loss = accum_loss / max(accum_count, 1)
                step_logs.append(
                    {
                        "opt_step": opt_step,
                        "epoch": epoch,
                        "loss": round(avg_batch_loss, 5),
                        "grad_norm": round(grad_norm, 4),
                        "lr": round(float(scheduler.get_last_lr()[0]), 8),
                    }
                )
                accum_loss = 0.0
                accum_count = 0
                if opt_step % 10 == 0 or pos == len(indices):
                    print(f"Epoch {epoch}/{args.epochs} | opt_step {opt_step}/{total_opt_steps} | loss={avg_batch_loss:.4f} | grad_norm={grad_norm:.3f}")

        print(f"Epoch {epoch} mean loss: {sum(epoch_losses) / len(epoch_losses):.4f}")

    # Merge LoRA weights cleanly back into base weights for vLLM / veRL initialization
    model.eval()
    merged = model.merge_and_unload()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(str(args.output_dir), safe_serialization=True)
    tokenizer.save_pretrained(str(args.output_dir))

    args.log_path.parent.mkdir(parents=True, exist_ok=True)
    args.log_path.write_text(
        json.dumps(
            {
                "num_samples": len(samples),
                "skipped_overlen": skipped_len,
                "category_retention": retention,
                "epochs": args.epochs,
                "lr": args.lr,
                "steps": step_logs,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Saved merged SFT checkpoint -> {args.output_dir}")


if __name__ == "__main__":
    main()
