from __future__ import annotations

import argparse
import csv
import html
import json
import math
from pathlib import Path
from typing import Iterable


COLORS = [
    "#2563eb",
    "#dc2626",
    "#16a34a",
    "#9333ea",
    "#ea580c",
    "#0891b2",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create SVG plots from a training run metrics.csv file."
    )
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--window", type=int, default=5)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    outputs = plot_run(args.run_dir, smooth_window=args.window)
    print(f"[plot] wrote {len(outputs)} files under {args.run_dir / 'plots'}")
    for output in outputs:
        print(f"[plot] {output}")


def plot_run(run_dir: Path, *, smooth_window: int = 5) -> list[Path]:
    run_dir = Path(run_dir)
    metrics_path = run_dir / "metrics.csv"
    if not metrics_path.exists():
        raise FileNotFoundError(f"missing metrics file: {metrics_path}")

    rows = _read_metrics(metrics_path)
    if not rows:
        raise ValueError(f"metrics file has no rows: {metrics_path}")

    plot_dir = run_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    summary = _read_json(run_dir / "summary.json")
    outputs = [
        _write_line_svg(
            plot_dir / "reward.svg",
            rows,
            title="Reward",
            series=[
                ("reward", "train reward"),
                ("baseline", "baseline"),
                ("validation_reward", "validation reward"),
            ],
            smooth_window=smooth_window,
        ),
        _write_baseline_svg(plot_dir / "baseline_comparison.svg", summary, rows),
        _write_line_svg(
            plot_dir / "rate_sensing.svg",
            rows,
            title="Rate and sensing",
            series=[
                ("rate_avg_mean", "mean rate"),
                ("sensing_avg", "sensing avg"),
            ],
            smooth_window=smooth_window,
        ),
        _write_line_svg(
            plot_dir / "queue.svg",
            rows,
            title="Queue",
            series=[
                ("queue_mean", "queue mean"),
                ("queue_max", "queue max"),
                ("arrivals_sum", "arrivals"),
                ("served_sum", "served"),
                ("dropped_sum", "dropped"),
            ],
            smooth_window=smooth_window,
        ),
        _write_line_svg(
            plot_dir / "switching.svg",
            rows,
            title="Switching and duration",
            series=[
                ("movement_total_distance", "total movement distance"),
                ("movement_max_distance", "max single-FA movement"),
                ("tau_sw", "switch delay"),
                ("e_sw", "switch energy"),
                ("duration", "duration"),
            ],
            smooth_window=smooth_window,
        ),
        _write_line_svg(
            plot_dir / "layer1_exploration.svg",
            rows,
            title="Layer-1 exploration",
            series=[
                ("top_advantage", "selected minus stay reward"),
                ("best_nonstay_advantage", "best non-stay minus stay"),
                ("port_changed_rate_recent", "recent movement rate"),
                ("p_move_explore", "move exploration probability"),
            ],
            smooth_window=smooth_window,
        ),
        _write_line_svg(
            plot_dir / "runtime.svg",
            rows,
            title="Runtime",
            series=[
                ("elapsed_seconds", "elapsed seconds"),
                ("seconds_per_episode", "seconds per episode"),
            ],
            smooth_window=smooth_window,
        ),
        _write_candidate_svg(plot_dir / "candidate_kind.svg", rows),
    ]
    index_path = _write_index(plot_dir / "index.html", outputs, summary, rows)
    outputs.append(index_path)
    return outputs


def _read_metrics(path: Path) -> list[dict[str, float | str]]:
    rows: list[dict[str, float | str]] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            parsed: dict[str, float | str] = {}
            for key, value in row.items():
                parsed[key] = _parse_float(value)
                if isinstance(parsed[key], float) and math.isnan(parsed[key]):
                    parsed[key] = value
            rows.append(parsed)
    return rows


def _parse_float(value: str | None) -> float:
    if value is None:
        return math.nan
    stripped = value.strip()
    if stripped == "":
        return math.nan
    try:
        return float(stripped)
    except ValueError:
        return math.nan


def _read_json(path: Path) -> dict:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _write_line_svg(
    path: Path,
    rows: list[dict[str, float | str]],
    *,
    title: str,
    series: list[tuple[str, str]],
    smooth_window: int,
) -> Path:
    width, height = 980, 560
    margin_left, margin_right, margin_top, margin_bottom = 84, 28, 56, 76
    plot_width = width - margin_left - margin_right
    plot_height = height - margin_top - margin_bottom
    x_values = [_number(row.get("episode"), idx + 1.0) for idx, row in enumerate(rows)]
    all_y = [
        value
        for key, _ in series
        for value in _finite_values(row.get(key) for row in rows)
    ]
    if not all_y:
        path.write_text(_empty_svg(width, height, title), encoding="utf-8")
        return path

    y_min, y_max = min(all_y), max(all_y)
    if math.isclose(y_min, y_max):
        pad = max(abs(y_min) * 0.1, 1.0)
    else:
        pad = (y_max - y_min) * 0.08
    y_min -= pad
    y_max += pad
    x_min, x_max = min(x_values), max(x_values)
    if math.isclose(x_min, x_max):
        x_min -= 1.0
        x_max += 1.0

    def sx(value: float) -> float:
        return margin_left + (value - x_min) / (x_max - x_min) * plot_width

    def sy(value: float) -> float:
        return margin_top + (y_max - value) / (y_max - y_min) * plot_height

    pieces = [_svg_header(width, height, title)]
    pieces.append(_grid_and_axes(width, height, margin_left, margin_top, plot_width, plot_height))
    pieces.append(_tick_labels(x_min, x_max, y_min, y_max, margin_left, margin_top, plot_width, plot_height))
    legend_y = margin_top + 4
    for color_idx, (key, label) in enumerate(series):
        color = COLORS[color_idx % len(COLORS)]
        raw_y = [_as_float(row.get(key)) for row in rows]
        smoothed = _moving_average(raw_y, smooth_window)
        points = [
            (sx(x), sy(y))
            for x, y in zip(x_values, smoothed)
            if y is not None and math.isfinite(y)
        ]
        if points:
            pieces.append(
                '<polyline fill="none" stroke="{color}" stroke-width="2.5" '
                'points="{points}" />'.format(
                    color=color,
                    points=" ".join(f"{x:.2f},{y:.2f}" for x, y in points),
                )
            )
        pieces.append(
            '<g><rect x="{x}" y="{y}" width="16" height="3" fill="{color}" />'
            '<text x="{tx}" y="{ty}" font-size="13" fill="#111827">{label}</text></g>'.format(
                x=margin_left + 16,
                y=legend_y + 18 * color_idx,
                color=color,
                tx=margin_left + 40,
                ty=legend_y + 18 * color_idx + 5,
                label=html.escape(label),
            )
        )
    pieces.append(
        f'<text x="{width / 2:.1f}" y="{height - 22}" text-anchor="middle" '
        'font-size="13" fill="#374151">episode</text>'
    )
    pieces.append("</svg>")
    path.write_text("\n".join(pieces), encoding="utf-8")
    return path


def _write_baseline_svg(
    path: Path, summary: dict, rows: list[dict[str, float | str]]
) -> Path:
    final = rows[-1]
    candidates = [
        ("Fixed heuristic", summary.get("fixed_heuristic_reward")),
        ("Random top", summary.get("random_top_reward")),
        ("Initial learned", summary.get("initial_learned_reward")),
        ("Best validation", summary.get("best_validation_reward")),
        ("Final validation", final.get("validation_reward")),
    ]
    labels: list[str] = []
    values: list[float] = []
    for label, raw_value in candidates:
        value = _as_float(raw_value)
        if value is not None:
            labels.append(label)
            values.append(value)

    width, height = 860, 460
    left, right, top, bottom = 94, 34, 60, 104
    chart_width = width - left - right
    chart_height = height - top - bottom
    if not values:
        path.write_text(_empty_svg(width, height, "Baseline comparison"), encoding="utf-8")
        return path

    y_min, y_max = min(values), max(values)
    if y_min > 0.0:
        y_min = 0.0
    if y_max < 0.0:
        y_max = 0.0
    if math.isclose(y_min, y_max):
        y_min -= 1.0
        y_max += 1.0
    pad = (y_max - y_min) * 0.12
    y_min -= pad
    y_max += pad

    def sy(value: float) -> float:
        return top + (y_max - value) / (y_max - y_min) * chart_height

    baseline_y = sy(0.0)
    bar_width = chart_width / max(len(values), 1) * 0.58
    pieces = [_svg_header(width, height, "Baseline comparison")]
    pieces.append(_grid_and_axes(width, height, left, top, chart_width, chart_height))
    pieces.append(_tick_labels(1.0, float(len(values)), y_min, y_max, left, top, chart_width, chart_height))
    pieces.append(
        f'<line x1="{left}" y1="{baseline_y:.2f}" x2="{left + chart_width}" '
        'y2="{baseline_y:.2f}" stroke="#111827" stroke-width="1.4" />'
    )
    for idx, (label, value) in enumerate(zip(labels, values)):
        center = left + (idx + 0.5) * chart_width / max(len(values), 1)
        y = min(sy(value), baseline_y)
        bar_height = abs(sy(value) - baseline_y)
        color = COLORS[idx % len(COLORS)]
        pieces.append(
            f'<rect x="{center - bar_width / 2.0:.2f}" y="{y:.2f}" '
            f'width="{bar_width:.2f}" height="{bar_height:.2f}" fill="{color}" />'
        )
        pieces.append(
            f'<text x="{center:.2f}" y="{height - 66}" text-anchor="middle" '
            'font-size="12" fill="#374151">'
            f'{html.escape(label)}</text>'
        )
        label_y = y - 8.0 if value >= 0.0 else y + bar_height + 18.0
        pieces.append(
            f'<text x="{center:.2f}" y="{label_y:.2f}" text-anchor="middle" '
            'font-size="12" fill="#111827">'
            f'{_format_number(value)}</text>'
        )
    pieces.append(
        f'<text x="{width / 2:.1f}" y="{height - 24}" text-anchor="middle" '
        'font-size="13" fill="#374151">reward</text>'
    )
    pieces.append("</svg>")
    path.write_text("\n".join(pieces), encoding="utf-8")
    return path


def _write_candidate_svg(path: Path, rows: list[dict[str, float | str]]) -> Path:
    counts: dict[str, int] = {}
    for row in rows:
        kind = str(row.get("candidate_kind", "unknown"))
        counts[kind] = counts.get(kind, 0) + 1
    labels = sorted(counts)
    values = [counts[label] for label in labels]
    width, height = 760, 420
    left, top, bottom = 86, 58, 74
    chart_width = width - left - 36
    chart_height = height - top - bottom
    max_value = max(values, default=1)
    bar_width = chart_width / max(len(labels), 1) * 0.62
    pieces = [_svg_header(width, height, "Candidate action sources")]
    pieces.append(
        f'<line x1="{left}" y1="{top + chart_height}" x2="{left + chart_width}" '
        f'y2="{top + chart_height}" stroke="#9ca3af" />'
    )
    pieces.append(
        f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top + chart_height}" '
        'stroke="#9ca3af" />'
    )
    for idx, (label, value) in enumerate(zip(labels, values)):
        center = left + (idx + 0.5) * chart_width / max(len(labels), 1)
        bar_height = 0.0 if max_value <= 0 else value / max_value * chart_height
        x = center - bar_width / 2.0
        y = top + chart_height - bar_height
        color = COLORS[idx % len(COLORS)]
        pieces.append(
            f'<rect x="{x:.2f}" y="{y:.2f}" width="{bar_width:.2f}" '
            f'height="{bar_height:.2f}" fill="{color}" />'
        )
        pieces.append(
            f'<text x="{center:.2f}" y="{top + chart_height + 22}" '
            'text-anchor="middle" font-size="12" fill="#374151">'
            f'{html.escape(label)}</text>'
        )
        pieces.append(
            f'<text x="{center:.2f}" y="{y - 8:.2f}" text-anchor="middle" '
            'font-size="12" fill="#111827">'
            f'{value}</text>'
        )
    pieces.append("</svg>")
    path.write_text("\n".join(pieces), encoding="utf-8")
    return path


def _write_index(
    path: Path, plots: list[Path], summary: dict, rows: list[dict[str, float | str]]
) -> Path:
    final = rows[-1]
    body = [
        "<!doctype html>",
        "<html><head><meta charset=\"utf-8\"><title>Training Results</title>",
        "<style>body{font-family:Arial,sans-serif;margin:24px;color:#111827}"
        ".grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(460px,1fr));gap:18px}"
        "img{max-width:100%;border:1px solid #e5e7eb}code{background:#f3f4f6;padding:2px 4px}</style>",
        "</head><body>",
        "<h1>Training Results</h1>",
        "<h2>Summary</h2>",
        "<ul>",
    ]
    for key in (
        "episodes",
        "steps_per_episode",
        "best_validation_reward",
        "fixed_heuristic_reward",
        "random_top_reward",
        "beats_random",
        "best_episode",
        "use_hbf",
    ):
        if key in summary:
            body.append(f"<li><code>{key}</code>: {html.escape(str(summary[key]))}</li>")
    body.extend(
        [
            f"<li><code>final_reward</code>: {html.escape(str(final.get('reward')))}</li>",
            f"<li><code>final_validation</code>: {html.escape(str(final.get('validation_reward')))}</li>",
            f"<li><code>final_queue_mean</code>: {html.escape(str(final.get('queue_mean')))}</li>",
            "</ul>",
            "<h2>Plots</h2>",
            "<div class=\"grid\">",
        ]
    )
    for plot in plots:
        rel = html.escape(plot.name)
        title = html.escape(plot.stem.replace("_", " ").title())
        body.append(f"<section><h3>{title}</h3><img src=\"{rel}\" alt=\"{title}\"></section>")
    body.extend(["</div>", "</body></html>"])
    path.write_text("\n".join(body), encoding="utf-8")
    return path


def _svg_header(width: int, height: int, title: str) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">'
        '<rect width="100%" height="100%" fill="white" />'
        f'<text x="{width / 2:.1f}" y="30" text-anchor="middle" '
        f'font-size="20" font-weight="700" fill="#111827">{html.escape(title)}</text>'
    )


def _empty_svg(width: int, height: int, title: str) -> str:
    return (
        _svg_header(width, height, title)
        + f'<text x="{width / 2:.1f}" y="{height / 2:.1f}" text-anchor="middle" '
        'font-size="16" fill="#6b7280">No finite data</text></svg>'
    )


def _grid_and_axes(
    width: int,
    height: int,
    left: int,
    top: int,
    plot_width: int,
    plot_height: int,
) -> str:
    pieces = [
        f'<rect x="{left}" y="{top}" width="{plot_width}" height="{plot_height}" '
        'fill="#f9fafb" stroke="#d1d5db" />'
    ]
    for idx in range(1, 5):
        y = top + idx * plot_height / 5.0
        x = left + idx * plot_width / 5.0
        pieces.append(
            f'<line x1="{left}" y1="{y:.2f}" x2="{left + plot_width}" y2="{y:.2f}" '
            'stroke="#e5e7eb" />'
        )
        pieces.append(
            f'<line x1="{x:.2f}" y1="{top}" x2="{x:.2f}" y2="{top + plot_height}" '
            'stroke="#e5e7eb" />'
        )
    return "\n".join(pieces)


def _tick_labels(
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
    left: int,
    top: int,
    plot_width: int,
    plot_height: int,
) -> str:
    pieces = []
    for idx in range(6):
        x_value = x_min + (x_max - x_min) * idx / 5.0
        x = left + plot_width * idx / 5.0
        pieces.append(
            f'<text x="{x:.2f}" y="{top + plot_height + 20}" '
            f'text-anchor="middle" font-size="11" fill="#4b5563">{_format_number(x_value)}</text>'
        )
        y_value = y_max - (y_max - y_min) * idx / 5.0
        y = top + plot_height * idx / 5.0
        pieces.append(
            f'<text x="{left - 10}" y="{y + 4:.2f}" text-anchor="end" '
            f'font-size="11" fill="#4b5563">{_format_number(y_value)}</text>'
        )
    return "\n".join(pieces)


def _finite_values(values: Iterable[float | str | None]) -> list[float]:
    result = []
    for value in values:
        number = _as_float(value)
        if number is not None and math.isfinite(number):
            result.append(number)
    return result


def _as_float(value: float | str | None) -> float | None:
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, int):
        return float(value)
    parsed = _parse_float(value if isinstance(value, str) else None)
    return parsed if math.isfinite(parsed) else None


def _number(value: float | str | None, fallback: float) -> float:
    parsed = _as_float(value)
    return fallback if parsed is None else parsed


def _moving_average(values: list[float | None], window: int) -> list[float | None]:
    window = max(int(window), 1)
    smoothed: list[float | None] = []
    for idx in range(len(values)):
        start = max(0, idx - window + 1)
        chunk = [value for value in values[start : idx + 1] if value is not None]
        smoothed.append(None if not chunk else sum(chunk) / len(chunk))
    return smoothed


def _format_number(value: float) -> str:
    if abs(value) >= 1.0e6 or (0 < abs(value) < 1.0e-3):
        return f"{value:.2e}"
    if abs(value) >= 100.0:
        return f"{value:.0f}"
    if abs(value) >= 1.0:
        return f"{value:.2f}"
    return f"{value:.4f}"


if __name__ == "__main__":
    main()
