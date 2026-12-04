"""Merge veRL FSDP LoRA checkpoint onto base HF SFT weights and verify non-zero RL weight delta."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

import torch
from peft import PeftModel
from safetensors import safe_open
from transformers import AutoModelForCausalLM, AutoTokenizer


def _verify_nonzero_diff(base_dir: Path, merged_dir: Path) -> dict[str, float]:
    base_shards = sorted(base_dir.glob("model-*.safetensors"))
    merged_shards = sorted(merged_dir.glob("model-*.safetensors"))
    assert base_shards and merged_shards, f"Missing safetensor shards in {base_dir} or {merged_dir}"

    base_map: dict[str, Path] = {}
    for sp in base_shards:
        with safe_open(str(sp), framework="pt") as f:
            for k in f.keys():
                if any(t in k for t in ("q_proj.weight", "gate_proj.weight")):
                    base_map[k] = sp

    diffs: dict[str, float] = {}
    for sp in merged_shards:
        with safe_open(str(sp), framework="pt") as fm:
            for k in fm.keys():
                if k in base_map and len(diffs) < 4:
                    with safe_open(str(base_map[k]), framework="pt") as fb:
                        diff = float((fm.get_tensor(k).float() - fb.get_tensor(k).float()).abs().max())
                        diffs[k] = diff
        if len(diffs) >= 4:
            break

    max_diff = max(diffs.values()) if diffs else 0.0
    assert max_diff > 1e-6, f"Merged checkpoint appears identical to base weights! diffs={diffs}"
    return diffs


def main() -> None:
    parser = argparse.ArgumentParser(description="Export and merge veRL FSDP LoRA checkpoint into full HF model.")
    parser.add_argument("--actor-dir", type=Path, required=True, help="e.g. /workspace/checkpoints/verl/grpo_ours_g05/global_step_16/actor")
    parser.add_argument("--base-dir", type=Path, default=Path("/workspace/checkpoints/qwen2.5-7b-sft-merged"))
    parser.add_argument("--target-dir", type=Path, required=True)
    args = parser.parse_args()

    raw_tmp = args.target_dir.parent / f".tmp_raw_{args.target_dir.name}"
    if raw_tmp.exists():
        shutil.rmtree(raw_tmp)

    print(f"[1/4] Extracting adapter via verl.model_merger -> {raw_tmp}")
    subprocess.run(
        [
            sys.executable,
            "-m",
            "verl.model_merger",
            "merge",
            "--backend",
            "fsdp",
            "--local_dir",
            str(args.actor_dir),
            "--target_dir",
            str(raw_tmp),
        ],
        check=True,
    )

    lora_dir = raw_tmp / "lora_adapter"
    assert lora_dir.exists(), f"Expected LoRA adapter at {lora_dir}"

    print(f"[2/4] Merging LoRA adapter {lora_dir} onto {args.base_dir}")
    tok = AutoTokenizer.from_pretrained(str(args.base_dir), local_files_only=True)
    base_model = AutoModelForCausalLM.from_pretrained(
        str(args.base_dir),
        torch_dtype=torch.bfloat16,
        local_files_only=True,
        device_map="cpu",
    )
    peft_model = PeftModel.from_pretrained(base_model, str(lora_dir), is_trainable=False)
    merged_model = peft_model.merge_and_unload()

    print(f"[3/4] Saving merged HF weights -> {args.target_dir}")
    if args.target_dir.exists():
        shutil.rmtree(args.target_dir)
    args.target_dir.mkdir(parents=True, exist_ok=True)
    merged_model.save_pretrained(str(args.target_dir), safe_serialization=True)
    tok.save_pretrained(str(args.target_dir))
    shutil.rmtree(raw_tmp, ignore_errors=True)

    print("[4/4] Verifying non-zero weight diff against base model...")
    diffs = _verify_nonzero_diff(args.base_dir, args.target_dir)
    print("Verified non-zero RL weight diffs:", diffs)


if __name__ == "__main__":
    main()
