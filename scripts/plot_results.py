"""Read real evaluation/GRPO artifacts and report provenance-aware clustered statistics."""
from __future__ import annotations

import argparse
from collections import defaultdict
from html import escape
import json
import math
from pathlib import Path
import random
import re
from typing import Any

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
METHOD_LABELS = {
    "b1": "B1: Flat Text RAG", "b2_k1": "B2 (k=1)", "b2_k2": "B2 (k=2)", "b2_k3": "B2 (k=3)",
    "b3": "B3: Prompt ReAct", "b5_sft": "B5: SFT", "b5_clean": "B5_clean", "b5_exploratory": "B5_exploratory",
    "b4_grpo": "B4_simplified (historical b4_grpo)", "b4_simplified": "B4_simplified", "b4_matched": "B4_matched",
    "ours_grpo": "Ours (gamma=0.5)", "ours_g12": "Ours (gamma=1.2)", "ours_g15": "Ours (gamma=1.5)",
    "ours_no_edges": "Ours w/o edges",
}
METHOD_COLORS = {key: color for key, color in zip(METHOD_LABELS, [
    "#7f8c8d", "#f39c12", "#e67e22", "#d35400", "#8e44ad", "#2980b9", "#2471a3", "#5dade2",
    "#c0392b", "#a93226", "#e74c3c", "#16a085", "#27ae60", "#117864", "#95a5a6"])}


def _canonical_method(label: str, payload: dict | None = None) -> str:
    for candidate in (label, str((payload or {}).get("method", ""))):
        for method in sorted(METHOD_LABELS, key=len, reverse=True):
            if candidate == method or candidate.startswith(method + "_") or candidate.startswith(method + "-"):
                return method
    return label


def _read_json(path: Path) -> dict:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError):
        return {}


def _load_eval_results(results_dir: Path) -> dict[str, dict[str, Any]]:
    loaded = {}
    for path in sorted(results_dir.glob("eval_*.json")):
        payload = _read_json(path)
        if isinstance(payload.get("datasets"), dict):
            for dataset in payload["datasets"].values():
                if isinstance(dataset, dict):
                    if not isinstance(dataset.get("summary"), dict):
                        dataset["summary"] = {}
                    if not isinstance(dataset.get("predictions"), list):
                        dataset["predictions"] = []
            loaded[path.stem.removeprefix("eval_")] = payload
    return loaded


def _jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            row = json.loads(line)
            if isinstance(row, dict):
                rows.append(row)
        except ValueError:
            # Interrupted writers may leave a partial final line.
            continue
    return rows


def _float(value: Any) -> float | None:
    try:
        result = float(value)
        return result if math.isfinite(result) else None
    except (TypeError, ValueError):
        return None


def _parse_verl_log(log_path: Path) -> list[dict[str, float]]:
    if not log_path.exists():
        return []
    rows = {}
    number = r"([-+]?(?:\d*\.\d+|\d+\.?\d*)(?:[eE][-+]?\d+)?)"
    for line in log_path.read_text(encoding="utf-8", errors="replace").splitlines():
        metrics = {key: float(value) for key, value in re.findall(r"([\w/@.\-]+):\s*" + number, line)}
        step = metrics.get("step", metrics.get("training/global_step"))
        if step is None or not 1 <= step <= 36:
            continue
        row = {"step": step}
        for target, sources in {
            "reward_mean": ("critic/score/mean", "reward_mean"),
            "acc_mean": ("reward_extra_info/acc/mean", "reward_extra_info/r_ans/mean", "reward_extra_info/acc", "reward_extra_info/r_ans", "train/acc", "acc", "r_ans"),
            "vlm_mean": ("reward_extra_info/vlm_calls/mean", "reward_extra_info/vlm_calls", "train/vlm_calls", "vlm_calls/mean", "vlm_calls"),
        }.items():
            for source in sources:
                if source in metrics:
                    row[target] = metrics[source]
                    break
        if len(row) > 1:
            rows[step] = row
    return [rows[key] for key in sorted(rows)]


def _parse_rollout_vlm_curve(rollout_dir: Path) -> list[dict[str, float]]:
    points = []
    if not rollout_dir.exists():
        return points
    for path in sorted(rollout_dir.glob("*.jsonl")):
        match = re.search(r"(\d+)$", path.stem)
        if not match or not 1 <= int(match[1]) <= 36:
            continue
        records = _jsonl(path)
        point = {"step": float(match[1]), "n": float(len(records))}
        for dest, sources in {"vlm_mean": ("vlm_calls",), "acc_mean": ("acc", "r_ans"),
                              "reward_mean": ("score", "total", "reward_ours"), "evid_f1_mean": ("evid_f1_valid",)}.items():
            values = []
            for record in records:
                for source in sources:
                    value = _float(record.get(source))
                    if value is not None:
                        values.append(value)
                        break
            if values:
                point[dest] = sum(values) / len(values)
        if len(point) > 2:
            points.append(point)
    return sorted(points, key=lambda p: p["step"])


def _training_series(results_dir: Path) -> dict[str, list[dict]]:
    series = {}
    for path in sorted((results_dir / "logs").glob("*.log")):
        rows = _parse_verl_log(path)
        if rows:
            series[path.stem] = {r["step"]: r for r in rows}
    for path in sorted(results_dir.glob("rollouts_*")):
        if not path.is_dir():
            continue
        label = re.sub(r"^rollouts_(?:grpo_)?", "", path.name)
        points = _parse_rollout_vlm_curve(path)
        if points:
            target = series.setdefault(label, {})
            for point in points:
                target.setdefault(point["step"], {"step": point["step"]}).update(point)
    return {key: [rows[s] for s in sorted(rows)] for key, rows in series.items()}


def _phase(label: str, payload: dict, phase3_labels: set[str]) -> str:
    meta = payload.get("metadata") or {}
    explicit = str(payload.get("phase", meta.get("phase", ""))).lower()
    if label in phase3_labels or explicit in {"3", "phase3", "phase 3", "p3"}:
        return "Phase 3 (updated-tool re-run)"
    if explicit in {"2", "phase2", "phase 2", "p2"}:
        return "Phase 2 (historical)"
    method = _canonical_method(label, payload)
    if label == method and method not in {"b4_matched", "b4_simplified", "b5_clean", "b5_exploratory", "ours_g15"}:
        return "Phase 2 (historical; legacy filename)"
    return "Phase 3 candidate (updated-tool re-run unconfirmed)"


def _initialization(label: str, payload: dict) -> str:
    value = payload.get("initialization", (payload.get("metadata") or {}).get("initialization"))
    if value:
        return str(value)
    if "exploratory" in label:
        return "exploratory"
    if "clean" in label:
        return "clean"
    canonical = _canonical_method(label, payload)
    suffix = label[len(canonical):].strip("_-") if label.startswith(canonical) else ""
    return suffix or "unspecified"


def _paper_map(data_dir: Path, dataset: str) -> dict[str, str]:
    filename = "sciroute_test.jsonl" if dataset == "sciroute" else "sciroute_test_dual_visual.jsonl"
    result = {}
    for row in _jsonl(data_dir / filename):
        papers = row.get("paper_ids", [])
        if papers:
            result[str(row["sample_id"])] = str(papers[0])
    return result


def _cluster_rows(dataset: dict, paper_map: dict[str, str]) -> tuple[dict[str, dict], int]:
    rows = {}
    missing = 0
    for row in dataset.get("predictions", []):
        if not isinstance(row, dict):
            missing += 1
            continue
        sid = str(row.get("sample_id", ""))
        papers = row.get("paper_ids", [])
        paper = paper_map.get(sid) or row.get("paper_id") or (papers[0] if papers else None)
        if not sid or not paper or sid in rows:
            missing += 1
            continue
        rows[sid] = dict(row, cluster=str(paper))
    return rows, missing


def _bootstrap(rows: list[dict], field: str, iterations: int = 2000) -> dict | None:
    if not rows or any(_float(row.get(field)) is None for row in rows):
        return None
    groups = defaultdict(list)
    for row in rows:
        groups[row["cluster"]].append(float(row[field]))
    clusters = sorted(groups)
    # A single observed paper cannot estimate between-paper uncertainty.
    if len(clusters) < 2:
        return None
    aggregates = [(sum(groups[c]), len(groups[c])) for c in clusters]
    rng = random.Random(42)
    samples = []
    for _ in range(iterations):
        chosen = rng.choices(aggregates, k=len(clusters))
        samples.append(sum(s for s, n in chosen) / sum(n for s, n in chosen))
    samples.sort()
    estimate = sum(float(row[field]) for row in rows) / len(rows)
    return {"mean": estimate, "low": samples[int(0.025 * iterations)],
            "high": samples[min(iterations - 1, int(0.975 * iterations))],
            "clusters": len(clusters), "n": len(rows),
            "probability_positive": sum(x > 0 for x in samples) / iterations}


def _ci_text(value: Any, interval: dict | None) -> str:
    numeric = _float(value)
    if numeric is None:
        return "N/A"
    if interval is None:
        return f"{numeric:.3f} [CI unavailable]"
    return f"{numeric:.3f} [{interval['low']:.3f}, {interval['high']:.3f}]"


def _metric(value: Any) -> str:
    number = _float(value)
    return "N/A" if number is None else f"{number:.3f}"


def _display(label: str, payload: dict) -> str:
    canonical = _canonical_method(label, payload)
    name = str(payload.get("label") or METHOD_LABELS.get(canonical, label))
    return name if label == canonical else f"{name} ({label})"


def _draw_plot(panels: list[dict], out_svg: Path, out_png: Path) -> None:
    """One renderer for Pareto/training panels; no plotting-library dependency."""
    width, height = 650 * len(panels), 660
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    font_path = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
    try:
        font = ImageFont.truetype(font_path, 12)
    except OSError:
        font = ImageFont.load_default()
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">', '<rect width="100%" height="100%" fill="white"/>']
    def text(x, y, value, size=12, color="#222222"):
        svg.append(f'<text x="{x:.1f}" y="{y:.1f}" font-family="DejaVu Sans, sans-serif" font-size="{size}" fill="{color}">{escape(str(value))}</text>')
        draw.text((x, y - size), str(value), fill=color, font=font)
    for i, panel in enumerate(panels):
        left, top, pw, ph = 650 * i + 65, 65, 540, 345
        all_points = [p for s in panel["series"] for p in s["points"]]
        xs = [p[0] for p in all_points] or [0, 1]
        ys = [p[1] for p in all_points] or [0, 1]
        xmin, xmax = panel.get("xlim", (0, max(0.5, max(xs) * 1.1)))
        ymin, ymax = panel.get("ylim", (min(0, min(ys)), max(0.5, max(ys) * 1.1)))
        if ymax == ymin:
            ymax = ymin + 1
        def xy(point):
            return (left + (point[0] - xmin) / (xmax - xmin) * pw,
                    top + ph - (point[1] - ymin) / (ymax - ymin) * ph)
        text(left, 30, panel["title"], 17)
        for tick in range(5):
            value = ymin + (ymax - ymin) * tick / 4
            yy = top + ph - ph * tick / 4
            svg.append(f'<path d="M{left},{yy}H{left+pw}" stroke="#dddddd"/>')
            draw.line((left, yy, left + pw, yy), fill="#dddddd")
            text(left - 55, yy + 4, f"{value:.2f}")
            value = xmin + (xmax - xmin) * tick / 4
            text(left + pw * tick / 4 - 8, top + ph + 24, f"{value:g}")
        svg.append(f'<rect x="{left}" y="{top}" width="{pw}" height="{ph}" fill="none" stroke="#333333"/>')
        draw.rectangle((left, top, left + pw, top + ph), outline="#333333")
        text(left + 100, top + ph + 47, panel["xlabel"])
        if not all_points:
            text(left + 130, top + 160, "No observations available")
        for j, series in enumerate(panel["series"]):
            color = series["color"]
            coords = [xy(p) for p in series["points"]]
            if series.get("line") and len(coords) > 1:
                svg.append('<polyline points="' + ' '.join(f'{x:.1f},{y:.1f}' for x, y in coords) + f'" fill="none" stroke="{color}" stroke-width="2"/>')
                draw.line(coords, fill=color, width=2)
            for x, y in coords:
                svg.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="{color}"/>')
                draw.ellipse((x - 4, y - 4, x + 4, y + 4), fill=color)
            # Two-column legend for incremental experiments.
            text(left + (j % 2) * 270, top + ph + 78 + (j // 2) * 17, series["label"], 11, color)
    svg.append("</svg>")
    out_svg.write_text("\n".join(svg), encoding="utf-8")
    image.save(out_png)


def _pareto_series(points: list[dict]) -> list[dict]:
    series = []
    for point in points:
        series.append({"label": point["label"], "color": point["color"], "points": [(point["cost"], point["accuracy"])]})
    # Connect only non-dominated points, separately within each provenance cohort.
    for phase in sorted({p["phase"] for p in points}):
        group = [p for p in points if p["phase"] == phase]
        frontier = [p for p in group if not any(q["cost"] <= p["cost"] and q["accuracy"] >= p["accuracy"]
                    and (q["cost"] < p["cost"] or q["accuracy"] > p["accuracy"]) for q in group)]
        if len(frontier) > 1:
            series.append({"label": f"Pareto: {phase}", "color": "#444444", "line": True,
                           "points": [(p["cost"], p["accuracy"]) for p in sorted(frontier, key=lambda p: p["cost"])]})
    return series


def generate_report(results_dir: Path, data_dir: Path = ROOT / "data/processed", phase3_labels: set[str] | None = None,
                    out_dir: Path | None = None) -> Path:
    out_dir = out_dir or results_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    evals = _load_eval_results(results_dir)
    phase3_labels = phase3_labels or set()
    md = ["# SciGraph-RL Evaluation Summary", "",
          "Phase 2 (historical) and Phase 3 (updated-tool re-run) are reported separately. "
          "Legacy filenames default to historical; explicit JSON phase metadata or --phase3-methods marks re-runs. "
          "New/custom filenames without provenance are unconfirmed candidates, not certified updated-tool runs.", "",
          "95% percentile bootstrap CIs use 2,000 deterministic draws (seed 42), resampling primary-anchor paper clusters "
          "with replacement and retaining all questions in each drawn cluster. Multi-paper questions use their first "
          "dataset paper_id as anchor. Predictions are joined to dataset items by sample_id, never by predicted/cited papers. "
          "The target is nine unseen papers; partial coverage is labeled k/9. Missing cluster mappings or fewer than "
          "two observed clusters make CIs unavailable. Intervals describe the observed run, not variation over training seeds.", ""]
    for dataset_name, heading in (("sciroute", "SciRoute-MMBench (N=69; 9 unseen papers)"),
                                  ("sciroute_dual_visual", "sciroute_dual_visual (independent supplemental evaluation; 9 unseen papers)")):
        md.extend([f"## {heading}", "", "| Method | Phase | Init | N | Papers | Accuracy [95% CI] | Evidence F1 [95% CI] | Avg cost [95% CI] | VLM calls [95% CI] | Steps | Format OK |",
                   "| :--- | :--- | :--- | ---: | :--- | :--- | :--- | :--- | :--- | ---: | ---: |"])
        mapped = {}
        paper_map = _paper_map(data_dir, dataset_name)
        points = []
        for label, payload in evals.items():
            dataset = payload["datasets"].get(dataset_name)
            if not isinstance(dataset, dict):
                continue
            summary = dataset.get("summary", {})
            rows, missing = _cluster_rows(dataset, paper_map)
            mapped[label] = (rows, missing)
            phase = _phase(label, payload, phase3_labels)
            init = _initialization(label, payload)
            intervals = {field: _bootstrap(list(rows.values()), field) if not missing else None
                         for field in ("acc", "evid_f1", "total_cost", "vlm_calls")}
            cells = []
            for field, key in (("acc", "accuracy"), ("evid_f1", "evid_f1"), ("total_cost", "avg_cost"), ("vlm_calls", "avg_vlm_calls")):
                interval = intervals[field]
                # Never display an aggregate next to a CI for a different mean.
                cells.append(_ci_text(interval["mean"] if interval else summary.get(key), interval))
            clusters = len({r["cluster"] for r in rows.values()})
            coverage = f"{clusters}/9" + (f"; {missing} unmapped" if missing else "")
            md.append(f"| {_display(label, payload)} | {phase} | {init} | {summary.get('num_samples', len(rows))} | {coverage} | " + " | ".join(cells)
                      + f" | {_metric(summary.get('avg_steps'))} | {_metric(summary.get('format_valid_rate'))} |")
            cost, acc = _float(summary.get("avg_cost")), _float(summary.get("accuracy"))
            if cost is not None and acc is not None:
                points.append({"label": f"{label} ({'P2' if phase.startswith('Phase 2') else 'P3' if 'unconfirmed' not in phase else 'unconfirmed'})",
                               "color": METHOD_COLORS.get(_canonical_method(label, payload), "#555555"),
                               "cost": cost, "accuracy": acc, "phase": phase})
        if not mapped:
            md.append("\nNo evaluation artifacts available for this dataset.")
        else:
            category_names = set()
            for payload in evals.values():
                dataset = payload["datasets"].get(dataset_name)
                if isinstance(dataset, dict):
                    category_names.update(dataset["summary"].get("by_category") or {})
            categories = sorted(category_names)
            if categories:
                md.extend(["", "### Category accuracy", "",
                           "| Method | " + " | ".join(categories) + " |",
                           "| :--- | " + " | ".join("---:" for _ in categories) + " |"])
                for label, payload in evals.items():
                    dataset = payload["datasets"].get(dataset_name)
                    if isinstance(dataset, dict):
                        by_category = dataset.get("summary", {}).get("by_category") or {}
                        md.append(f"| {_display(label, payload)} | " + " | ".join(
                            _metric((by_category.get(category) or {}).get("accuracy")) for category in categories) + " |")
        md.extend(["", "### Paired comparisons (Ours minus comparator)", "",
                   "Only identical sample_id sets, paper assignments, provenance cohorts and initialization labels are paired. "
                   "No unmatched questions or historical/current cohorts are silently pooled. Positive cost/VLM differences mean higher cost.", "",
                   "| Pair | Metric | Difference [95% CI] | P(bootstrap difference > 0) | N | Papers |",
                   "| :--- | :--- | :--- | ---: | ---: | ---: |"])
        comparisons = 0
        for ours, (left, left_missing) in mapped.items():
            if not _canonical_method(ours, evals[ours]).startswith("ours_"):
                continue
            for other, (right, right_missing) in mapped.items():
                canonical = _canonical_method(other, evals[other])
                if canonical not in {"b4_matched", "b5_sft", "b5_clean", "b5_exploratory"}:
                    continue
                if (_phase(ours, evals[ours], phase3_labels) != _phase(other, evals[other], phase3_labels)
                    or _initialization(ours, evals[ours]) != _initialization(other, evals[other])
                    or left_missing or right_missing or not left or left.keys() != right.keys()
                    or any(left[s]["cluster"] != right[s]["cluster"] for s in left)):
                    continue
                for metric in ("acc", "evid_f1", "total_cost", "vlm_calls"):
                    if any(_float(left[s].get(metric)) is None or _float(right[s].get(metric)) is None for s in left):
                        continue
                    differences = [{"cluster": left[s]["cluster"], "delta": float(left[s][metric]) - float(right[s][metric])} for s in sorted(left)]
                    ci = _bootstrap(differences, "delta")
                    if ci:
                        md.append(f"| {ours} vs {other} | {metric} | {_ci_text(ci['mean'], ci)} | {ci['probability_positive']:.3f} | {ci['n']} | {ci['clusters']}/9 |")
                        comparisons += 1
        if not comparisons:
            md.append("\nPaired statistics unavailable: no compatible complete prediction pairs with at least two paper clusters.")
        md.append("")
        basename = "pareto_frontier" if dataset_name == "sciroute" else "pareto_frontier_dual_visual"
        _draw_plot([{"title": f"{dataset_name}: accuracy vs cost", "xlabel": "Average asymmetric tool cost (lower is cheaper)",
                     "ylim": (0, 1.05), "series": _pareto_series(points)}], out_dir / f"{basename}.svg", out_dir / f"{basename}.png")
    md.extend(["## M3SciQA (N=50 target)", "", "| Method | Phase | N | Accuracy | Token F1 | MRR | reference_only_mrr | joint_paper_recall | Recall@3 | Evidence F1 | Avg VLM |",
               "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"])
    for label, payload in evals.items():
        dataset = payload["datasets"].get("m3sciqa")
        if not isinstance(dataset, dict):
            continue
        summary = dataset.get("summary", {})
        fields = ("accuracy", "token_f1", "mrr", "reference_only_mrr", "joint_paper_recall", "recall@3", "evid_f1", "avg_vlm_calls")
        md.append(f"| {_display(label, payload)} | {_phase(label, payload, phase3_labels)} | {summary.get('num_samples', 'N/A')} | " + " | ".join(_metric(summary.get(f)) for f in fields) + " |")
    md.extend(["", "Missing historical metrics are N/A, never zero-filled.", "", "## PaperScope (N=40 target)", "",
               "Restricted-index / anchor-scope disclaimer: this benchmark searches a restricted index of titles and concept hubs, "
               "within the supplied corpus/anchor scope. These are multi-document retrieval metrics, not full-text QA or unrestricted scientific search.", "",
               "| Method | Phase | N | Paper recall | Paper F1 | MRR | Token F1 | EM | Avg cost |",
               "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"])
    for label, payload in evals.items():
        dataset = payload["datasets"].get("paperscope")
        if not isinstance(dataset, dict):
            continue
        summary = dataset.get("summary", {})
        fields = ("paper_recall", "paper_f1", "mrr", "token_f1", "em", "avg_cost")
        md.append(f"| {_display(label, payload)} | {_phase(label, payload, phase3_labels)} | {summary.get('num_samples', 'N/A')} | " + " | ".join(_metric(summary.get(f)) for f in fields) + " |")
    training = _training_series(results_dir)
    md.extend(["", "## GRPO training (steps 1..36)", "",
               "Only observed steps are plotted; missing metrics/steps remain absent. Accuracy uses acc/r_ans, "
               "never critic/rewards/mean. Rollout metrics take precedence over matching log metrics. "
               "Training filenames are retained as run labels; filenames alone do not certify Phase 3 provenance.", ""])
    panels = []
    for metric, title in (("reward_mean", "Reward"), ("acc_mean", "Accuracy"), ("vlm_mean", "VLM calls")):
        series = []
        for i, (label, rows) in enumerate(training.items()):
            points = [(r["step"], r[metric]) for r in rows if metric in r]
            if points:
                color = list(METHOD_COLORS.values())[i % len(METHOD_COLORS)]
                series.append({"label": label, "color": color, "points": points, "line": True})
        panel = {"title": f"GRPO {title}", "xlabel": "GRPO step (1..36)", "xlim": (1, 36), "series": series}
        if metric == "acc_mean":
            panel["ylim"] = (0, 1.05)
        panels.append(panel)
    _draw_plot(panels, out_dir / "training_curves.svg", out_dir / "training_curves.png")
    if not training:
        md.append("No training logs/rollouts available.")
    for label, rows in training.items():
        md.append(f"- {label}: {len(rows)} observed steps ({int(rows[0]['step'])}..{int(rows[-1]['step'])}).")
    output = out_dir / "eval_summary.md"
    output.write_text("\n".join(md) + "\n", encoding="utf-8")
    return output


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--out-dir", type=Path, default=None, help="Optional separate output directory for read-only result inputs.")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/processed")
    parser.add_argument("--phase3-methods", default="", help="Comma-separated eval filename labels explicitly confirmed as updated-tool re-runs.")
    args = parser.parse_args(argv)
    labels = {label.strip() for label in args.phase3_methods.split(",") if label.strip()}
    print(f"Saved summary report -> {generate_report(args.results_dir, args.data_dir, labels, args.out_dir)}")


if __name__ == "__main__":
    main()
