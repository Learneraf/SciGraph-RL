"""Aggregate evaluation JSONs and GRPO logs into summary Markdown tables and Pareto/training plots."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont


METHOD_LABELS: dict[str, str] = {
    "b1": "B1: Flat Text RAG",
    "b2_k1": "B2: Static Late-Fusion (k=1)",
    "b2_k2": "B2: Static Late-Fusion (k=2)",
    "b2_k3": "B2: Static Late-Fusion (k=3)",
    "b3": "B3: Prompt ReAct Agent",
    "b5_sft": "B5: SFT-Only Graph Agent",
    "b4_grpo": "B4: Uniform-Cost Graph RL",
    "ours_grpo": "Ours: SciGraph-RL (gamma=0.5)",
    "ours_g12": "Ours: SciGraph-RL (gamma=1.2)",
    "ours_no_edges": "Ablation: Ours w/o Structural Edges",
}

METHOD_COLORS: dict[str, str] = {
    "b1": "#7f8c8d",
    "b2_k1": "#f39c12",
    "b2_k2": "#e67e22",
    "b2_k3": "#d35400",
    "b3": "#8e44ad",
    "b5_sft": "#2980b9",
    "b4_grpo": "#c0392b",
    "ours_grpo": "#16a085",
    "ours_g12": "#27ae60",
    "ours_no_edges": "#95a5a6",
}


def _hex_to_rgb(hx: str) -> tuple[int, int, int]:
    hx = hx.lstrip("#")
    return int(hx[0:2], 16), int(hx[2:4], 16), int(hx[4:6], 16)


def _load_eval_results(results_dir: Path) -> dict[str, dict[str, Any]]:
    order = ["b1", "b2_k1", "b2_k2", "b2_k3", "b3", "b5_sft", "b4_grpo", "ours_grpo", "ours_g12", "ours_no_edges"]
    loaded: dict[str, dict[str, Any]] = {}
    for m in order:
        p = results_dir / f"eval_{m}.json"
        if p.exists():
            loaded[m] = json.loads(p.read_text(encoding="utf-8"))
    return loaded


def _parse_verl_log(log_path: Path) -> list[dict[str, float]]:
    if not log_path.exists():
        return []
    rows: list[dict[str, float]] = []
    for line in log_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if "step:" not in line or "critic/score/mean:" not in line:
            continue
        m_step = re.search(r"step:(\d+)", line)
        m_rew = re.search(r"critic/score/mean:([-+]?\d*\.?\d+)", line)
        m_acc = re.search(r"(?:critic/rewards/mean|acc|reward):([-+]?\d*\.?\d+)", line)
        m_tc = re.search(r"num_tool_calls/mean:([-+]?\d*\.?\d+)", line)
        if m_step and m_rew:
            rows.append(
                {
                    "step": float(m_step.group(1)),
                    "reward_mean": float(m_rew.group(1)),
                    "tool_calls_mean": float(m_tc.group(1)) if m_tc else 0.0,
                    "alt_metric": float(m_acc.group(1)) if m_acc else 0.0,
                }
            )
    return rows


def _parse_rollout_vlm_curve(rollout_dir: Path) -> list[dict[str, float]]:
    if not rollout_dir.exists():
        return []
    pts: list[dict[str, float]] = []
    files = sorted(rollout_dir.glob("*.jsonl"), key=lambda p: int(re.sub(r"\D+", "", p.stem) or "0"))
    for fp in files:
        step = int(re.sub(r"\D+", "", fp.stem) or "0")
        lines = [json.loads(l) for l in fp.read_text(encoding="utf-8").splitlines() if l.strip()]
        if not lines:
            continue
        vlm = []
        acc = []
        rew = []
        f1s = []
        for r in lines:
            if "vlm_calls" in r:
                vlm.append(float(r["vlm_calls"]))
            if "acc" in r:
                acc.append(float(r["acc"]))
            elif "r_ans" in r:
                acc.append(float(r["r_ans"]))
            if "score" in r:
                rew.append(float(r["score"]))
            if "evid_f1_valid" in r:
                f1s.append(float(r["evid_f1_valid"]))
        n = len(lines)
        pts.append(
            {
                "step": float(step),
                "vlm_mean": sum(vlm) / max(len(vlm), 1),
                "acc_mean": sum(acc) / max(len(acc), 1),
                "score_mean": sum(rew) / max(len(rew), 1),
                "evid_f1_mean": sum(f1s) / max(len(f1s), 1),
                "n": float(n),
            }
        )
    return pts


def _draw_scatter_chart(
    points: list[dict[str, Any]],
    x_key: str,
    y_key: str,
    title: str,
    x_label: str,
    y_label: str,
    out_svg: Path,
    out_png: Path,
) -> None:
    if not points:
        return
    w, h = 1100, 660
    pad_l, pad_r, pad_t, pad_b = 110, 320, 80, 95
    pw, ph = w - pad_l - pad_r, h - pad_t - pad_b

    xs = [float(p[x_key]) for p in points]
    ys = [float(p[y_key]) for p in points]
    x_min = 0.0
    x_max = max(max(xs) * 1.15, 0.5)
    y_min = 0.0
    y_max = min(1.05, max(max(ys) * 1.15, 0.5))

    def _px(x: float) -> float:
        return pad_l + ((x - x_min) / max(x_max - x_min, 1e-6)) * pw

    def _py(y: float) -> float:
        return pad_t + ph - ((y - y_min) / max(y_max - y_min, 1e-6)) * ph

    # SVG generation
    svg_parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{pad_l + pw / 2}" y="42" text-anchor="middle" font-family="DejaVu Sans, Arial" font-size="22" font-weight="bold" fill="#222">{title}</text>',
    ]
    for g in range(6):
        yg = y_min + g * (y_max - y_min) / 5
        py = _py(yg)
        svg_parts.append(f'<line x1="{pad_l}" y1="{py:.1f}" x2="{pad_l + pw}" y2="{py:.1f}" stroke="#e5e7eb" stroke-width="1"/>')
        svg_parts.append(f'<text x="{pad_l - 12}" y="{py + 5:.1f}" text-anchor="end" font-family="DejaVu Sans" font-size="13" fill="#444">{yg:.2f}</text>')
        xg = x_min + g * (x_max - x_min) / 5
        px = _px(xg)
        svg_parts.append(f'<line x1="{px:.1f}" y1="{pad_t}" x2="{px:.1f}" y2="{pad_t + ph}" stroke="#e5e7eb" stroke-width="1"/>')
        svg_parts.append(f'<text x="{px:.1f}" y="{pad_t + ph + 24}" text-anchor="middle" font-family="DejaVu Sans" font-size="13" fill="#444">{xg:.2f}</text>')

    svg_parts.append(f'<rect x="{pad_l}" y="{pad_t}" width="{pw}" height="{ph}" fill="none" stroke="#333" stroke-width="1.5"/>')
    svg_parts.append(f'<text x="{pad_l + pw / 2}" y="{h - 24}" text-anchor="middle" font-family="DejaVu Sans" font-size="16" font-weight="bold" fill="#222">{x_label}</text>')
    svg_parts.append(f'<text x="32" y="{pad_t + ph / 2}" text-anchor="middle" transform="rotate(-90 32 {pad_t + ph / 2})" font-family="DejaVu Sans" font-size="16" font-weight="bold" fill="#222">{y_label}</text>')

    # Draw B2 dashed frontier if >= 2 B2 points exist
    b2_pts = sorted([p for p in points if p["method"].startswith("b2_")], key=lambda z: z[x_key])
    if len(b2_pts) >= 2:
        d_str = " ".join(
            f"{'M' if i == 0 else 'L'}{_px(p[x_key]):.1f},{_py(p[y_key]):.1f}" for i, p in enumerate(b2_pts)
        )
        svg_parts.append(f'<path d="{d_str}" fill="none" stroke="#e67e22" stroke-width="2" stroke-dasharray="6,4"/>')

    # Draw points + legend
    for idx, p in enumerate(points):
        px, py = _px(p[x_key]), _py(p[y_key])
        color = p["color"]
        r = 10 if p["method"].startswith("ours_") else 8
        svg_parts.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="{r}" fill="{color}" stroke="#111" stroke-width="1.4"/>')
        short = p["short_label"]
        svg_parts.append(f'<text x="{px + 12:.1f}" y="{py - 6:.1f}" font-family="DejaVu Sans" font-size="13" font-weight="bold" fill="#111">{short}</text>')
        ly = pad_t + 25 + idx * 32
        lx = pad_l + pw + 24
        svg_parts.append(f'<circle cx="{lx}" cy="{ly}" r="7" fill="{color}" stroke="#111" stroke-width="1"/>')
        svg_parts.append(f'<text x="{lx + 16}" y="{ly + 5}" font-family="DejaVu Sans" font-size="13" fill="#222">{p["label"]}</text>')

    svg_parts.append("</svg>")
    out_svg.write_text("\n".join(svg_parts), encoding="utf-8")

    # PIL PNG version (2x supersampled)
    scale = 2
    img = Image.new("RGB", (w * scale, h * scale), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    font_sm = ImageFont.load_default()
    draw.rectangle([pad_l * scale, pad_t * scale, (pad_l + pw) * scale, (pad_t + ph) * scale], outline=(40, 40, 40), width=3)
    draw.text((pad_l * scale, 24 * scale), title, fill=(20, 20, 20), font=font_sm)
    for g in range(6):
        yg = y_min + g * (y_max - y_min) / 5
        py = int(_py(yg) * scale)
        draw.line([(pad_l * scale, py), ((pad_l + pw) * scale, py)], fill=(225, 228, 232), width=2)
        draw.text((35 * scale, py - 8), f"{yg:.2f}", fill=(60, 60, 60), font=font_sm)
        xg = x_min + g * (x_max - x_min) / 5
        px = int(_px(xg) * scale)
        draw.line([(px, pad_t * scale), (px, (pad_t + ph) * scale)], fill=(225, 228, 232), width=2)
        draw.text((px - 15, (pad_t + ph + 16) * scale), f"{xg:.2f}", fill=(60, 60, 60), font=font_sm)

    if len(b2_pts) >= 2:
        coords = [(_px(p[x_key]) * scale, _py(p[y_key]) * scale) for p in b2_pts]
        draw.line(coords, fill=_hex_to_rgb("#e67e22"), width=4)

    for idx, p in enumerate(points):
        px, py = int(_px(p[x_key]) * scale), int(_py(p[y_key]) * scale)
        rgb = _hex_to_rgb(p["color"])
        r = (11 if p["method"].startswith("ours_") else 8) * scale
        draw.ellipse([px - r, py - r, px + r, py + r], fill=rgb, outline=(20, 20, 20), width=3)
        draw.text((px + r + 8, py - 12), f"{p['short_label']} ({p[x_key]:.2f}, {p[y_key]:.2f})", fill=(20, 20, 20), font=font_sm)
        lx, ly = (pad_l + pw + 24) * scale, (pad_t + 25 + idx * 32) * scale
        draw.ellipse([lx - 12, ly - 12, lx + 12, ly + 12], fill=rgb, outline=(20, 20, 20), width=2)
        draw.text((lx + 24, ly - 10), p["label"], fill=(30, 30, 30), font=font_sm)

    draw.text(((pad_l + pw // 3) * scale, (h - 40) * scale), x_label, fill=(20, 20, 20), font=font_sm)
    img_small = img.resize((w, h), Image.Resampling.LANCZOS)
    img_small.save(out_png)


def _draw_training_curves(
    b4_rows: list[dict[str, float]],
    ours_rows: list[dict[str, float]],
    b4_vlm: list[dict[str, float]],
    ours_vlm: list[dict[str, float]],
    out_svg: Path,
    out_png: Path,
) -> None:
    if not b4_rows and not ours_rows:
        return
    w, h = 1100, 560
    pad_l, pad_r, pad_t, pad_b = 90, 50, 70, 80
    panel_w = 430
    gap = 90
    ph = h - pad_t - pad_b

    all_steps = [r["step"] for r in b4_rows + ours_rows + b4_vlm + ours_vlm] or [1.0]
    max_step = max(all_steps)

    svg_parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<text x="550" y="36" text-anchor="middle" font-family="DejaVu Sans" font-size="20" font-weight="bold" fill="#222">GRPO Training Dynamics: Ours (Cost-Asymmetric) vs B4 (Uniform-Cost)</text>',
    ]

    def _draw_panel(x0: int, panel_title: str, s1: list[tuple[float, float]], s2: list[tuple[float, float]], y_label: str, y_lo: float, y_hi: float) -> None:
        svg_parts.append(f'<text x="{x0 + panel_w/2}" y="{pad_t - 14}" text-anchor="middle" font-family="DejaVu Sans" font-size="15" font-weight="bold" fill="#222">{panel_title}</text>')
        svg_parts.append(f'<rect x="{x0}" y="{pad_t}" width="{panel_w}" height="{ph}" fill="none" stroke="#333" stroke-width="1.3"/>')
        for g in range(5):
            yv = y_lo + g * (y_hi - y_lo) / 4
            py = pad_t + ph - ((yv - y_lo) / max(y_hi - y_lo, 1e-6)) * ph
            svg_parts.append(f'<line x1="{x0}" y1="{py:.1f}" x2="{x0 + panel_w}" y2="{py:.1f}" stroke="#eee" stroke-width="1"/>')
            svg_parts.append(f'<text x="{x0 - 8}" y="{py + 4:.1f}" text-anchor="end" font-family="DejaVu Sans" font-size="11" fill="#444">{yv:.2f}</text>')
        for pts, col in ((s1, "#c0392b"), (s2, "#16a085")):
            if len(pts) >= 2:
                d = " ".join(
                    f"{'M' if i == 0 else 'L'}{x0 + (sx / max(max_step, 1.0)) * panel_w:.1f},{pad_t + ph - ((sy - y_lo) / max(y_hi - y_lo, 1e-6)) * ph:.1f}"
                    for i, (sx, sy) in enumerate(pts)
                )
                svg_parts.append(f'<path d="{d}" fill="none" stroke="{col}" stroke-width="2.5"/>')
        svg_parts.append(f'<text x="{x0 + panel_w/2}" y="{h - 24}" text-anchor="middle" font-family="DejaVu Sans" font-size="13" fill="#333">GRPO Step (1..{int(max_step)}) | {y_label}</text>')

    rew_vals = [r["reward_mean"] for r in b4_rows + ours_rows] or [0.0, 2.0]
    _draw_panel(
        pad_l,
        "Mean Trajectory Reward (critic/score/mean)",
        [(r["step"], r["reward_mean"]) for r in b4_rows],
        [(r["step"], r["reward_mean"]) for r in ours_rows],
        "Red=B4 Uniform, Teal=Ours",
        min(0.0, min(rew_vals) - 0.1),
        max(1.8, max(rew_vals) + 0.15),
    )
    vlm_vals = [r["vlm_mean"] for r in b4_vlm + ours_vlm] or [0.0, 1.5]
    _draw_panel(
        pad_l + panel_w + gap,
        "Mean VLM Calls per Rollout Trajectory",
        [(r["step"], r["vlm_mean"]) for r in b4_vlm],
        [(r["step"], r["vlm_mean"]) for r in ours_vlm],
        "Red=B4 Uniform, Teal=Ours",
        0.0,
        max(1.0, max(vlm_vals) * 1.15),
    )
    svg_parts.append("</svg>")
    out_svg.write_text("\n".join(svg_parts), encoding="utf-8")

    # Simple crisp PIL PNG
    img = Image.new("RGB", (w * 2, h * 2), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default()
    draw.text((280, 40), "GRPO Training Dynamics (Teal=Ours, Red=B4 Uniform-Cost)", fill=(20, 20, 20), font=font)
    for idx_p, (x0, title_p, s1, s2, y_lo, y_hi) in enumerate(
        [
            (pad_l, "Mean Reward", [(r["step"], r["reward_mean"]) for r in b4_rows], [(r["step"], r["reward_mean"]) for r in ours_rows], min(0.0, min(rew_vals) - 0.1), max(1.8, max(rew_vals) + 0.15)),
            (pad_l + panel_w + gap, "Mean VLM Calls", [(r["step"], r["vlm_mean"]) for r in b4_vlm], [(r["step"], r["vlm_mean"]) for r in ours_vlm], 0.0, max(1.0, max(vlm_vals) * 1.15)),
        ]
    ):
        draw.rectangle([x0 * 2, pad_t * 2, (x0 + panel_w) * 2, (pad_t + ph) * 2], outline=(40, 40, 40), width=3)
        draw.text(((x0 + 80) * 2, (pad_t - 20) * 2), title_p, fill=(20, 20, 20), font=font)
        for pts, col in ((s1, (192, 57, 43)), (s2, (22, 160, 133))):
            if len(pts) >= 2:
                coords = [
                    (
                        (x0 + (sx / max(max_step, 1.0)) * panel_w) * 2,
                        (pad_t + ph - ((sy - y_lo) / max(y_hi - y_lo, 1e-6)) * ph) * 2,
                    )
                    for sx, sy in pts
                ]
                draw.line(coords, fill=col, width=5)
    img.resize((w, h), Image.Resampling.LANCZOS).save(out_png)


def _group_sciroute_categories(by_cat: dict[str, dict[str, Any]]) -> dict[str, float]:
    def _wavg(keys: list[str], field: str) -> float:
        tot_n = sum(by_cat[k]["count"] for k in keys if k in by_cat)
        if tot_n == 0:
            return 0.0
        return sum(by_cat[k][field] * by_cat[k]["count"] for k in keys if k in by_cat) / tot_n

    return {
        "table_acc": _wavg(["L1_table_argmax", "L1_table_diff"], "accuracy"),
        "fig_acc": _wavg(["L1_figure_grounding"], "accuracy"),
        "eq_acc": _wavg(["L1_equation_lookup"], "accuracy"),
        "l2_acc": _wavg(["L2_cross_paper_table", "L2_citation_hop"], "accuracy"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate SciGraph-RL experiment metrics and plots.")
    parser.add_argument("--results-dir", type=Path, default=Path("/workspace/results"))
    args = parser.parse_args()

    evals = _load_eval_results(args.results_dir)
    md: list[str] = ["# SciGraph-RL Experimental Evaluation Summary\n"]

    # Table 1: Main SciRoute-MMBench Comparison (69 held-out items from 9 unseen papers)
    md.append("## 1. Main Comparison on `SciRoute-MMBench` Held-Out Test (N=69, 9 Unseen Papers)\n")
    md.append("| Method | Accuracy | Evid F1 | Table Acc | Fig Acc | Eq Acc | L2 Acc | Avg VLM Calls | Avg Cost | Avg Steps | Format OK |")
    md.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")

    scatter_pts: list[dict[str, Any]] = []
    for m, payload in evals.items():
        sci = payload.get("datasets", {}).get("sciroute")
        if not sci:
            continue
        s = sci["summary"]
        g = _group_sciroute_categories(s.get("by_category", {}))
        label = METHOD_LABELS.get(m, m)
        md.append(
            f"| {label} | {s['accuracy']:.3f} | {s['evid_f1']:.3f} | {g['table_acc']:.3f} | {g['fig_acc']:.3f} | "
            f"{g['eq_acc']:.3f} | {g['l2_acc']:.3f} | {s['avg_vlm_calls']:.2f} | {s['avg_cost']:.3f} | "
            f"{s['avg_steps']:.2f} | {s['format_valid_rate']:.3f} |"
        )
        scatter_pts.append(
            {
                "method": m,
                "label": label,
                "short_label": m,
                "color": METHOD_COLORS.get(m, "#333333"),
                "avg_vlm_calls": s["avg_vlm_calls"],
                "avg_cost": s["avg_cost"],
                "accuracy": s["accuracy"],
                "evid_f1": s["evid_f1"],
            }
        )

    # Table 2: M3SciQA OOD Evaluation (N=50 balanced 25 table / 25 figure)
    has_m3 = any("m3sciqa" in p.get("datasets", {}) for p in evals.values())
    if has_m3:
        md.append("\n## 2. Out-of-Domain Generalization on `M3SciQA` Validation Sample (N=50: 25 Table / 25 Figure)\n")
        md.append("| Method | Ans Acc | Token F1 | MRR | Recall@3 | Evid F1 | VLM (Table) | VLM (Figure) | Avg VLM |")
        md.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for m, payload in evals.items():
            m3 = payload.get("datasets", {}).get("m3sciqa")
            if not m3:
                continue
            s = m3["summary"]
            bc = s.get("by_category", {})
            vlm_tab = bc.get("m3sciqa_table", {}).get("avg_vlm_calls", 0.0)
            vlm_fig = bc.get("m3sciqa_figure", {}).get("avg_vlm_calls", 0.0)
            md.append(
                f"| {METHOD_LABELS.get(m, m)} | {s['accuracy']:.3f} | {s['token_f1']:.3f} | {s.get('mrr', 0.0):.3f} | "
                f"{s.get('recall@3', 0.0):.3f} | {s['evid_f1']:.3f} | {vlm_tab:.2f} | {vlm_fig:.2f} | {s['avg_vlm_calls']:.2f} |"
            )

    # Table 3: PaperScope OOD Evaluation (N=40)
    has_ps = any("paperscope" in p.get("datasets", {}) for p in evals.values())
    if has_ps:
        md.append("\n## 3. Out-of-Domain Generalization on `PaperScope` Corpus-1 Reasoning Sample (N=40, 4 Subtasks)\n")
        md.append("| Method | Paper Recall | Paper F1 | Token F1 | EM | Avg Steps | Avg VLM Calls | Avg Cost |")
        md.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for m, payload in evals.items():
            ps = payload.get("datasets", {}).get("paperscope")
            if not ps:
                continue
            s = ps["summary"]
            md.append(
                f"| {METHOD_LABELS.get(m, m)} | {s.get('paper_recall', 0.0):.3f} | {s.get('paper_f1', 0.0):.3f} | "
                f"{s.get('token_f1', 0.0):.3f} | {s.get('em', 0.0):.3f} | {s['avg_steps']:.2f} | "
                f"{s['avg_vlm_calls']:.2f} | {s['avg_cost']:.3f} |"
            )

    # Plot Pareto frontier & Training curves
    _draw_scatter_chart(
        scatter_pts,
        x_key="avg_vlm_calls",
        y_key="accuracy",
        title="SciRoute-MMBench Pareto Frontier: Accuracy vs. Avg VLM Calls",
        x_label="Average High-Cost VLM Calls per Query (Lower is Cheaper)",
        y_label="Answer Accuracy (Higher is Better)",
        out_svg=args.results_dir / "pareto_frontier.svg",
        out_png=args.results_dir / "pareto_frontier.png",
    )

    b4_log = _parse_verl_log(args.results_dir / "logs/b4_uniform.log")
    ours_log = _parse_verl_log(args.results_dir / "logs/ours_g05.log")
    b4_vlm = _parse_rollout_vlm_curve(args.results_dir / "rollouts_grpo_b4_uniform")
    ours_vlm = _parse_rollout_vlm_curve(args.results_dir / "rollouts_grpo_ours_g05")
    _draw_training_curves(
        b4_log,
        ours_log,
        b4_vlm,
        ours_vlm,
        out_svg=args.results_dir / "training_curves.svg",
        out_png=args.results_dir / "training_curves.png",
    )

    if b4_log or ours_log:
        md.append("\n## 4. GRPO Training Trajectory Summary\n")
        if b4_log:
            md.append(f"- **B4 Uniform-Cost GRPO** (`{len(b4_log)}` steps): initial reward `{b4_log[0]['reward_mean']:.4f}` -> final `{b4_log[-1]['reward_mean']:.4f}`")
        if ours_log:
            md.append(f"- **Ours Cost-Asymmetric GRPO (`gamma=0.5`)** (`{len(ours_log)}` steps): initial reward `{ours_log[0]['reward_mean']:.4f}` -> final `{ours_log[-1]['reward_mean']:.4f}`")
        if b4_vlm and ours_vlm:
            md.append(f"- **Final Rollout Avg VLM Calls**: B4=`{b4_vlm[-1]['vlm_mean']:.3f}` vs. Ours=`{ours_vlm[-1]['vlm_mean']:.3f}`")

    out_md = args.results_dir / "eval_summary.md"
    out_md.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"Saved summary report -> {out_md}")
    print(f"Saved plots -> {args.results_dir / 'pareto_frontier.png'} & {args.results_dir / 'training_curves.png'}")


if __name__ == "__main__":
    main()
