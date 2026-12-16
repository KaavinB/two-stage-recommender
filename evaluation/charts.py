"""Render the README's results and latency charts from one JSON summary of measured numbers.

Usage: ``python -m evaluation.charts --summary-json docs/results_summary.json --output-dir docs``

writes ``results_comparison.png`` and ``latency_breakdown.png``. The summary holds:

* ``test_ndcg_at_10`` and ``val_recall_at_100``: ``{"values": {label: value}}`` in drawing
  order (top to bottom), plus optional ``highlight`` (labels drawn in the accent colour, default
  the last one). ``test_ndcg_at_10`` may name a ``lift_reference`` label: highlighted rows then
  show their relative lift over it.
* ``step_latency``: ``{step: {"p50_ms": ..., "p95_ms": ...}}`` with a ``total`` entry, in step
  order; the ``steps`` of a ``serving.benchmark`` report fit as they are.
* ``http_latency``: ``{run name: {"p50_ms", "p95_ms", "p99_ms", "requests_per_s"}}`` for one to
  three load-test runs (e.g. local Uvicorn and the Docker container).

Charts render without a display (Agg backend).
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

matplotlib.use("Agg")

RESULTS_CHART = "results_comparison.png"
LATENCY_CHART = "latency_breakdown.png"
DPI = 200

SURFACE = "#ffffff"
TEXT = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e7e7e7"
BASELINE = "#c2c2c2"
ACCENT = "#257de0"
DE_EMPHASIS = "#b4b4b4"
# Categorical slots for load-test runs, in fixed order.
RUN_COLORS: tuple[str, ...] = ("#257de0", "#f47230", "#00b894")
# Ordinal ramp for the p50 and p95 of each request step (light to dark).
PERCENTILE_COLORS: dict[str, str] = {"p50_ms": "#84b9f3", "p95_ms": "#1b64be"}
HTTP_PERCENTILES: tuple[str, ...] = ("p50_ms", "p95_ms", "p99_ms")
TOTAL_STEP = "total"
STYLE: dict[str, Any] = {
    "font.size": 9,
    "axes.edgecolor": BASELINE,
    "axes.labelcolor": TEXT_SECONDARY,
    "axes.titlecolor": TEXT,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "xtick.color": TEXT_SECONDARY,
    "ytick.color": TEXT_SECONDARY,
    "ytick.labelcolor": TEXT,
    "legend.frameon": False,
}


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(f"invalid chart summary: {message}")


def _is_value(value: Any) -> bool:
    return (
        isinstance(value, int | float)
        and not isinstance(value, bool)
        and math.isfinite(value)
        and value >= 0
    )


def _check_bar_panel(summary: Mapping[str, Any], name: str) -> None:
    panel = summary.get(name)
    _require(isinstance(panel, Mapping), f"{name!r} must be an object")
    values = panel.get("values")
    _require(isinstance(values, Mapping) and len(values) > 0, f"{name}.values must not be empty")
    _require(all(map(_is_value, values.values())), f"{name}.values must be numbers >= 0")
    unknown = [label for label in panel.get("highlight", ()) if label not in values]
    _require(not unknown, f"{name}.highlight names unknown labels {unknown}")
    reference = panel.get("lift_reference")
    _require(reference is None or reference in values, f"{name}.lift_reference {reference!r}")


def _check_percentiles(rows: Mapping[str, Any], keys: Sequence[str], name: str) -> None:
    for row_name, row in rows.items():
        _require(
            isinstance(row, Mapping) and all(_is_value(row.get(key)) for key in keys),
            f"{name}.{row_name} needs numbers >= 0 for {list(keys)}",
        )


def validate_summary(summary: Mapping[str, Any]) -> None:
    """Raise ``ValueError`` unless ``summary`` follows the schema in the module docstring."""
    for name in ("test_ndcg_at_10", "val_recall_at_100"):
        _check_bar_panel(summary, name)
    steps = summary.get("step_latency")
    _require(isinstance(steps, Mapping), "'step_latency' must be an object")
    _require(TOTAL_STEP in steps and len(steps) > 1, "step_latency needs steps and a 'total'")
    _check_percentiles(steps, tuple(PERCENTILE_COLORS), "step_latency")
    runs = summary.get("http_latency")
    _require(
        isinstance(runs, Mapping) and 1 <= len(runs) <= len(RUN_COLORS),
        f"'http_latency' must hold 1 to {len(RUN_COLORS)} runs",
    )
    _check_percentiles(runs, (*HTTP_PERCENTILES, "requests_per_s"), "http_latency")


def _style_axes(ax: Axes, value_axis: str) -> None:
    """Hairline grid along the value axis only, under the data; the bars' baseline is the only
    axis line kept."""
    hidden = ("top", "right", "bottom" if value_axis == "x" else "left")
    for side in hidden:
        ax.spines[side].set_visible(False)
    ax.grid(axis=value_axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def _bar_panel(
    ax: Axes, panel: Mapping[str, Any], title: str, metric: str, decimals: int = 4
) -> None:
    """Horizontal bars, first label on top, highlighted rows in the accent colour and every bar
    labelled with its value."""
    values = dict(panel["values"])
    labels = list(values)
    highlight = set(panel.get("highlight", labels[-1:]))
    reference = panel.get("lift_reference")
    row_labels = []
    for label in labels:
        if label in highlight and reference is not None and values[reference] > 0:
            lift = 100.0 * (values[label] / values[reference] - 1.0)
            row_labels.append(f"{label}\n{lift:+.1f}% vs {reference}")
        else:
            row_labels.append(label)

    rows = np.arange(len(labels))[::-1]
    colors = [ACCENT if label in highlight else DE_EMPHASIS for label in labels]
    bars = ax.barh(rows, list(values.values()), height=0.4, color=colors)
    ax.set_yticks(rows, row_labels)
    for bar, value in zip(bars, values.values(), strict=True):
        ax.annotate(
            f"{value:.{decimals}f}",
            xy=(bar.get_width(), bar.get_y() + bar.get_height() / 2),
            xytext=(4, 0),
            textcoords="offset points",
            va="center",
            color=TEXT,
        )
    ax.set_xlim(0, max(values.values()) * 1.2 or 1.0)
    ax.set_title(title, loc="left")
    ax.set_xlabel(metric)
    _style_axes(ax, "x")


def _render_results(summary: Mapping[str, Any], path: Path) -> Path:
    fig = Figure(figsize=(13, 5.6), dpi=DPI, facecolor=SURFACE, layout="constrained")
    ndcg_ax, recall_ax = fig.subplots(1, 2)
    _bar_panel(
        ndcg_ax, summary["test_ndcg_at_10"], "Held-out test week: ranking quality", "NDCG@10"
    )
    _bar_panel(
        recall_ax, summary["val_recall_at_100"], "Validation week: retrieval recall", "Recall@100"
    )
    fig.savefig(path, dpi=DPI, facecolor=SURFACE)
    return path


def _format_ms(value: float) -> str:
    return f"{value:.0f} ms" if value >= 10 else f"{value:.1f} ms"


def _step_latency_panel(ax: Axes, steps: Mapping[str, Mapping[str, float]]) -> None:
    names = [name for name in steps if name != TOTAL_STEP]
    rows = np.arange(len(names))[::-1]
    height = 0.36
    for offset, (key, color) in zip(
        (height / 2, -height / 2), PERCENTILE_COLORS.items(), strict=True
    ):
        values = [steps[name][key] for name in names]
        bars = ax.barh(
            rows + offset,
            values,
            height=height,
            color=color,
            edgecolor=SURFACE,
            linewidth=1.0,
            label=key.removesuffix("_ms"),
        )
        for bar, value in zip(bars, values, strict=True):
            ax.annotate(
                f"{value:.3f} ms",
                xy=(bar.get_width(), bar.get_y() + bar.get_height() / 2),
                xytext=(4, 0),
                textcoords="offset points",
                va="center",
                fontsize=7.5,
                color=TEXT_SECONDARY,
            )
    ax.set_yticks(rows, [f"{position}. {name}" for position, name in enumerate(names, start=1)])
    largest = max(max(steps[name].values()) for name in names)
    ax.set_xlim(0, largest * 1.3 or 1.0)
    total = steps[TOTAL_STEP]
    ax.set_title(
        f"In-process latency per request step (total p50 {total['p50_ms']:.2f} ms, "
        f"p95 {total['p95_ms']:.2f} ms)",
        loc="left",
    )
    ax.set_xlabel("milliseconds")
    ax.legend(loc="lower right")
    _style_axes(ax, "x")


def _http_latency_panel(ax: Axes, runs: Mapping[str, Mapping[str, float]]) -> None:
    columns = np.arange(len(HTTP_PERCENTILES))
    width = 0.7 / len(runs)
    for position, ((name, run), color) in enumerate(zip(runs.items(), RUN_COLORS, strict=False)):
        values = [run[key] for key in HTTP_PERCENTILES]
        offset = (position - (len(runs) - 1) / 2) * width
        bars = ax.bar(
            columns + offset,
            values,
            width=width,
            color=color,
            edgecolor=SURFACE,
            linewidth=1.0,
            label=f"{name} ({run['requests_per_s']:.0f} req/s)",
        )
        for bar, value in zip(bars, values, strict=True):
            ax.annotate(
                _format_ms(value),
                xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                color=TEXT,
            )
    ax.set_xticks(columns, [key.removesuffix("_ms") for key in HTTP_PERCENTILES])
    largest = max(run[key] for run in runs.values() for key in HTTP_PERCENTILES)
    ax.set_ylim(0, largest * 1.2 or 1.0)
    ax.set_ylabel("milliseconds")
    if len(runs) == 1:
        ((name, run),) = runs.items()
        ax.set_title(
            f"HTTP latency under load: {name} ({run['requests_per_s']:.0f} req/s)", loc="left"
        )
    else:
        ax.set_title("HTTP latency under load", loc="left")
        ax.legend(loc="upper left")
    _style_axes(ax, "y")


def _render_latency(summary: Mapping[str, Any], path: Path) -> Path:
    fig = Figure(figsize=(13, 5.2), dpi=DPI, facecolor=SURFACE, layout="constrained")
    steps_ax, http_ax = fig.subplots(1, 2, width_ratios=(1.4, 1))
    _step_latency_panel(steps_ax, summary["step_latency"])
    _http_latency_panel(http_ax, summary["http_latency"])
    fig.savefig(path, dpi=DPI, facecolor=SURFACE)
    return path


def generate_charts(summary: Mapping[str, Any], output_dir: Path) -> list[Path]:
    """Write ``results_comparison.png`` and ``latency_breakdown.png`` for ``summary`` into
    ``output_dir`` and return their paths."""
    validate_summary(summary)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with matplotlib.rc_context(STYLE):
        return [
            _render_results(summary, output_dir / RESULTS_CHART),
            _render_latency(summary, output_dir / LATENCY_CHART),
        ]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--summary-json", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("docs"))
    args = parser.parse_args(argv)

    for path in generate_charts(json.loads(args.summary_json.read_text()), args.output_dir):
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
