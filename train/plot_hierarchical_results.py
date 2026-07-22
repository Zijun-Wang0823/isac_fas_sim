from __future__ import annotations

import argparse
import csv
import html
import math
from pathlib import Path


COLORS = ["#2563eb", "#dc2626", "#16a34a", "#9333ea", "#ea580c", "#0891b2"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create SVG plots for staged hierarchical runs.")
    parser.add_argument("--layer1-metrics", type=Path, required=True)
    parser.add_argument("--bc-validation", type=Path, required=True)
    parser.add_argument("--drl-training", type=Path, required=True)
    parser.add_argument("--drl-validation", type=Path, required=True)
    parser.add_argument("--joint-metrics", type=Path, required=True)
    parser.add_argument("--evaluation-summary", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    outputs = plot_all(args)
    index = args.output_dir / "index.html"
    index.write_text(
        "<html><body><h1>Hierarchical ISAC-FAS Results</h1>"
        + "\n".join(
            f'<div><h2>{html.escape(path.stem)}</h2><img src="{html.escape(path.name)}"></div>'
            for path in outputs
        )
        + "</body></html>",
        encoding="utf-8",
    )
    outputs.append(index)
    for output in outputs:
        print(f"[plot-hier] {output}")


def plot_all(args: argparse.Namespace) -> list[Path]:
    layer1 = _read_csv(args.layer1_metrics)
    bc = _read_csv(args.bc_validation)
    drl_train = _read_csv(args.drl_training)
    drl_val = _read_csv(args.drl_validation)
    joint = _read_csv(args.joint_metrics)
    eval_summary = _read_csv(args.evaluation_summary)
    outputs = [
        _line_plot(
            args.output_dir / "layer1_reward_curve.svg",
            layer1,
            "Layer-1 Reward Curve",
            [("episode", "reward", "top reward"), ("episode", "top_advantage", "stay advantage")],
        ),
        _line_plot(
            args.output_dir / "layer2_reward_curve.svg",
            drl_train,
            "Layer-2 Reward Curve",
            [("step", "fast_reward", "fast reward"), ("step", "value_loss", "value loss")],
        ),
        _bar_plot(
            args.output_dir / "heuristic_vs_neural_scheduler.svg",
            eval_summary,
            "Heuristic Versus Neural Scheduler",
            "method",
            "reward",
        ),
        _scatter_plot(
            args.output_dir / "sensing_vs_rate_violation.svg",
            eval_summary,
            "Sensing Versus Rate Violation",
            "mean_rate_violation",
            "wall_clock_sensing_avg",
            "method",
        ),
        _line_plot(
            args.output_dir / "scheduler_entropy.svg",
            drl_train,
            "Scheduler Entropy",
            [("step", "entropy", "entropy")],
        ),
        _line_plot(
            args.output_dir / "bc_weight_decay.svg",
            drl_train,
            "BC Weight Decay",
            [("step", "bc_weight", "BC weight")],
        ),
        _line_plot(
            args.output_dir / "port_changed_rate.svg",
            joint,
            "Port Changed Rate",
            [("step", "port_changed", "port changed")],
        ),
        _line_plot(
            args.output_dir / "movement_distance.svg",
            joint,
            "Movement Distance",
            [("step", "movement_distance", "movement distance")],
        ),
        _bar_plot(
            args.output_dir / "duration_histogram.svg",
            _histogram_rows(joint, "duration"),
            "Duration Histogram",
            "duration",
            "count",
        ),
        _line_plot(
            args.output_dir / "joint_training_reward_curves.svg",
            joint,
            "Joint Training Reward Curves",
            [("step", "top_reward", "top reward"), ("step", "fast_reward", "fast reward")],
        ),
        _line_plot(
            args.output_dir / "bc_validation_curve.svg",
            bc,
            "Behavior Cloning Validation",
            [("step", "bc_loss", "BC loss"), ("step", "validation_reward", "validation reward")],
        ),
        _line_plot(
            args.output_dir / "drl_validation_curve.svg",
            drl_val,
            "DRL Validation",
            [("step", "downstream_reward", "neural reward"), ("step", "heuristic_reward", "heuristic reward")],
        ),
    ]
    return outputs


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _line_plot(path: Path, rows: list[dict[str, str]], title: str, series: list[tuple[str, str, str]]) -> Path:
    width, height = 900, 500
    left, right, top, bottom = 84, 32, 54, 68
    values = []
    for x_key, y_key, _ in series:
        for row in rows:
            x = _float(row.get(x_key))
            y = _float(row.get(y_key))
            if math.isfinite(x) and math.isfinite(y):
                values.append((x, y))
    if not values:
        return _empty(path, width, height, title)
    x_min, x_max = _span([x for x, _ in values])
    y_min, y_max = _span([y for _, y in values])
    pieces = [_header(width, height, title), _axes(left, top, width - left - right, height - top - bottom)]
    for idx, (x_key, y_key, label) in enumerate(series):
        points = []
        for row in rows:
            x = _float(row.get(x_key))
            y = _float(row.get(y_key))
            if math.isfinite(x) and math.isfinite(y):
                points.append((_scale(x, x_min, x_max, left, width - right), _scale(y, y_max, y_min, top, height - bottom)))
        color = COLORS[idx % len(COLORS)]
        if points:
            pieces.append(
                '<polyline fill="none" stroke="{color}" stroke-width="2.5" points="{points}" />'.format(
                    color=color,
                    points=" ".join(f"{x:.2f},{y:.2f}" for x, y in points),
                )
            )
        pieces.append(f'<text x="{left + 12}" y="{top + 18 + idx * 18}" fill="{color}" font-size="13">{html.escape(label)}</text>')
    pieces.append("</svg>")
    path.write_text("\n".join(pieces), encoding="utf-8")
    return path


def _bar_plot(path: Path, rows: list[dict[str, str]], title: str, label_key: str, value_key: str) -> Path:
    width, height = 980, 520
    left, right, top, bottom = 90, 32, 60, 130
    labels = [str(row[label_key]) for row in rows]
    values = [_float(row[value_key]) for row in rows]
    finite = [value for value in values if math.isfinite(value)]
    if not finite:
        return _empty(path, width, height, title)
    y_min, y_max = _span(finite + [0.0])
    pieces = [_header(width, height, title), _axes(left, top, width - left - right, height - top - bottom)]
    bar_w = (width - left - right) / max(len(rows), 1) * 0.68
    for idx, (label, value) in enumerate(zip(labels, values)):
        x = left + (idx + 0.16) * (width - left - right) / max(len(rows), 1)
        y = _scale(value, y_max, y_min, top, height - bottom)
        zero = _scale(0.0, y_max, y_min, top, height - bottom)
        pieces.append(
            f'<rect x="{x:.2f}" y="{min(y, zero):.2f}" width="{bar_w:.2f}" height="{abs(zero-y):.2f}" fill="{COLORS[idx % len(COLORS)]}" />'
        )
        pieces.append(f'<text transform="translate({x + bar_w / 2:.2f},{height - 28}) rotate(-35)" text-anchor="end" font-size="12">{html.escape(label)}</text>')
    pieces.append("</svg>")
    path.write_text("\n".join(pieces), encoding="utf-8")
    return path


def _scatter_plot(path: Path, rows: list[dict[str, str]], title: str, x_key: str, y_key: str, label_key: str) -> Path:
    width, height = 900, 520
    left, right, top, bottom = 95, 32, 60, 80
    points = [(_float(row[x_key]), _float(row[y_key]), str(row[label_key])) for row in rows]
    points = [point for point in points if math.isfinite(point[0]) and math.isfinite(point[1])]
    if not points:
        return _empty(path, width, height, title)
    x_min, x_max = _span([point[0] for point in points])
    y_min, y_max = _span([point[1] for point in points])
    pieces = [_header(width, height, title), _axes(left, top, width - left - right, height - top - bottom)]
    for idx, (x_value, y_value, label) in enumerate(points):
        x = _scale(x_value, x_min, x_max, left, width - right)
        y = _scale(y_value, y_max, y_min, top, height - bottom)
        pieces.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="5" fill="{COLORS[idx % len(COLORS)]}" />')
        pieces.append(f'<text x="{x + 7:.2f}" y="{y - 7:.2f}" font-size="12">{html.escape(label)}</text>')
    pieces.append("</svg>")
    path.write_text("\n".join(pieces), encoding="utf-8")
    return path


def _histogram_rows(rows: list[dict[str, str]], key: str) -> list[dict[str, str]]:
    counts: dict[str, int] = {}
    for row in rows:
        value = str(int(_float(row[key])))
        counts[value] = counts.get(value, 0) + 1
    return [{"duration": key, "count": str(value)} for key, value in sorted(counts.items())]


def _header(width: int, height: int, title: str) -> str:
    return f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}"><rect width="100%" height="100%" fill="white"/><text x="{width/2:.1f}" y="32" text-anchor="middle" font-size="20" font-family="Arial">{html.escape(title)}</text>'


def _axes(left: int, top: int, plot_w: int, plot_h: int) -> str:
    return f'<rect x="{left}" y="{top}" width="{plot_w}" height="{plot_h}" fill="#f9fafb" stroke="#d1d5db"/>'


def _empty(path: Path, width: int, height: int, title: str) -> Path:
    path.write_text(_header(width, height, title) + '<text x="50%" y="50%" text-anchor="middle">No data</text></svg>', encoding="utf-8")
    return path


def _float(value: str | None) -> float:
    try:
        return float(value) if value is not None else math.nan
    except ValueError:
        return math.nan


def _span(values: list[float]) -> tuple[float, float]:
    lo, hi = min(values), max(values)
    if math.isclose(lo, hi):
        pad = max(abs(lo) * 0.1, 1.0)
    else:
        pad = 0.08 * (hi - lo)
    return lo - pad, hi + pad


def _scale(value: float, lo: float, hi: float, out_lo: float, out_hi: float) -> float:
    return out_lo + (value - lo) / (hi - lo) * (out_hi - out_lo)


if __name__ == "__main__":
    main()
