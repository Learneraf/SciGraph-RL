"""Inspect M3SciQA (validation) and PaperScope (reasoning_corpus_1.jsonl) dataset schemas & counts."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from scigraph_rl.benchmarks.m3sciqa_loader import load_m3sciqa
from scigraph_rl.benchmarks.paperscope_loader import DEFAULT_REASONING_SUBTASKS, load_paperscope_reasoning


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect M3SciQA and PaperScope splits.")
    parser.add_argument("--m3sciqa-local", type=Path, default=None, help="Optional local M3SciQA JSON/JSONL file.")
    parser.add_argument("--paperscope-local", type=Path, default=None, help="Optional local reasoning_corpus_1.jsonl.")
    parser.add_argument("--limit", type=int, default=None, help="Optional sample limit.")
    args = parser.parse_args()

    print("=== M3SciQA (validation) ===")
    m3 = load_m3sciqa(split="validation", local_path=args.m3sciqa_local, limit=args.limit)
    print(f"Loaded samples: {len(m3)}")
    print("Subtask counts:", dict(Counter(s.sub_task for s in m3)))
    if m3:
        print("Sample[0]:", m3[0].sample_id, "| anchor:", m3[0].anchor_paper, "| gold_papers:", m3[0].gold_papers)

    print("\n=== PaperScope (reasoning_corpus_1.jsonl) ===")
    ps_all = load_paperscope_reasoning(local_path=args.paperscope_local, subtasks=None, limit=args.limit)
    print(f"Loaded total reasoning samples: {len(ps_all)}")
    print("Subtask counts:", dict(Counter(s.sub_task for s in ps_all)))
    ps_target = [s for s in ps_all if s.sub_task in DEFAULT_REASONING_SUBTASKS]
    print(f"Target multimodal/formula/algorithm subset count: {len(ps_target)}")
    if ps_target:
        print("Target[0]:", ps_target[0].sub_task, "| source_papers:", ps_target[0].gold_papers)


if __name__ == "__main__":
    main()
