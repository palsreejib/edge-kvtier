"""Pie charts: where each platform's wall-clock time goes during the agent runs.

Reads the measured agent traces in traces/raw/ (one CSV per platform, written by agent/react_harness.py) and
splits each platform's total time into three parts, summed over every step of every task:
    Decode      generating output tokens               (decode_ms, from llama-server's timings)
    Prefill     processing the new prompt tokens       (prefill_ms, from llama-server's timings)
    Tool gaps   waiting between steps: tool call
                (live Wikipedia lookup) + prompt build (tool_gap_ms)
These are measured times from the real runs, not simulator output. traces/invalid/ is never read.

Outputs (overwritten on every run):
    analysis/plots/time_pies.png      one pie per platform, side by side

Run from the repo root:  python analysis/time_pies.py
"""
import math
import sys
from pathlib import Path

import pandas as pd
import matplotlib
matplotlib.use("Agg")                     # file output only, no display needed
import matplotlib.pyplot as plt          # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
TRACE_DIR = REPO_ROOT / "traces" / "raw"
PLOT_DIR = REPO_ROOT / "analysis" / "plots"
OUT_PATH = PLOT_DIR / "time_pies.png"

# Slices in a fixed order (clockwise from 12 o'clock) so every pie reads the same way
PARTS = ["decode", "prefill", "tool_gap"]
PART_COLUMNS = {"decode": "decode_ms", "prefill": "prefill_ms", "tool_gap": "tool_gap_ms"}
PART_LABELS = {"decode": "Decode", "prefill": "Prefill", "tool_gap": "Tool gaps"}

PLATFORM_ORDER = ["igpu", "4060", "cpu"]
PLATFORM_ALIASES = {"rtx4060": "4060"}    # traces say "rtx4060", the rest of the repo says "4060"
PLATFORM_LABELS = {"cpu": "CPU", "igpu": "iGPU (Arc, shared DDR5)", "4060": "RTX 4060 (GDDR6)"}

# Same palette and text colours as analysis/traffic_bars.py and energy_robustness.py, so the figures match.
# Tool gaps are grey on purpose: it is idle waiting, not model work.
INK, INK_2 = "#191919", "#666666"
PART_COLORS = {"decode": "#2370cd", "prefill": "#f47230", "tool_gap": "#b8b8b8"}
REQUIRED = ["task_id", "step", "platform"] + list(PART_COLUMNS.values())


def load_traces(trace_dir: Path = TRACE_DIR) -> dict[str, tuple[Path, pd.DataFrame]]:
    """platform -> (trace path, trace). Each trace must hold one platform, and each platform one trace."""
    files = sorted(trace_dir.glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"no trace CSVs in {trace_dir}")
    traces: dict[str, tuple[Path, pd.DataFrame]] = {}
    for path in files:
        df = pd.read_csv(path)
        missing = [c for c in REQUIRED if c not in df.columns]
        if missing:
            raise ValueError(f"{path.name}: missing columns {missing}")
        platforms = df["platform"].unique()
        if len(platforms) != 1:
            raise ValueError(f"{path.name}: holds several platforms {list(platforms)}, expected one")
        platform = PLATFORM_ALIASES.get(platforms[0], platforms[0])
        if platform in traces:
            raise ValueError(f"two traces for platform '{platform}': {traces[platform][0].name} and {path.name}")
        traces[platform] = (path, df)
    return traces


def time_breakdown(df: pd.DataFrame) -> pd.Series:
    """Seconds spent in each part, summed over the whole trace, indexed by PARTS."""
    secs = pd.Series({part: df[col].sum() / 1000.0 for part, col in PART_COLUMNS.items()})[PARTS]
    if df[list(PART_COLUMNS.values())].isna().any().any():
        raise ValueError("trace has blank timing values")
    if (secs < 0).any():
        raise ValueError(f"negative time in {list(secs.index[secs < 0])}")
    if secs.sum() <= 0:
        raise ValueError("trace has no time in it")
    return secs


def whole_percents(values) -> list[int]:
    """Whole-number percentages that add up to exactly 100 (largest-remainder rounding), so the labels on a
    pie never sum to 99 or 101."""
    total = float(sum(values))
    raw = [100 * v / total for v in values]
    out = [math.floor(r) for r in raw]
    for i in sorted(range(len(raw)), key=lambda i: raw[i] - out[i], reverse=True)[:100 - sum(out)]:
        out[i] += 1
    return out


def _slice_label(pct: int, secs: float) -> str:
    return f"{pct}%\n{secs:,.0f} s"


def plot_pies(breakdowns: dict[str, pd.Series], traces: dict[str, tuple[Path, pd.DataFrame]], path: Path) -> Path:
    platforms = [p for p in PLATFORM_ORDER if p in breakdowns] + [p for p in breakdowns if p not in PLATFORM_ORDER]
    fig, axes = plt.subplots(1, len(platforms), figsize=(5.2 * len(platforms), 5.0), squeeze=False)
    axes = axes[0]
    fig.subplots_adjust(left=0.02, right=0.98, top=0.74, bottom=0.11, wspace=0.08)

    for ax, platform in zip(axes, platforms):
        secs = breakdowns[platform]
        total = secs.sum()
        wedges, _ = ax.pie(
            secs.values, colors=[PART_COLORS[p] for p in PARTS], startangle=90, counterclock=False,
            wedgeprops={"edgecolor": "white", "linewidth": 2},   # surface gap between slices
        )
        # values inside each slice (dark text on the light grey slice, white on the others)
        for wedge, part, s, pct in zip(wedges, PARTS, secs.values, whole_percents(secs.values)):
            if 100 * s / total < 3:                     # too thin to hold a label; the legend still names it
                continue

            ang = math.radians((wedge.theta1 + wedge.theta2) / 2)
            r = 0.62
            ax.text(r * math.cos(ang), r * math.sin(ang), _slice_label(pct, s), ha="center", va="center",
                    fontsize=10, color=INK if part == "tool_gap" else "white", fontweight="bold")
        ax.set_aspect("equal")
        _, df = traces[platform]
        n_tasks, n_steps = df["task_id"].nunique(), len(df)
        ax.set_title(f"{PLATFORM_LABELS.get(platform, platform)}\n{total:,.0f} s total · "
                     f"{n_tasks} tasks, {n_steps} steps", fontsize=11, color=INK, pad=6)

    handles = [plt.matplotlib.patches.Patch(facecolor=PART_COLORS[p], label=PART_LABELS[p]) for p in PARTS]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.01, 0.915), ncol=len(PARTS),
               frameon=False, fontsize=10, handlelength=1.2)
    fig.suptitle("Where each platform's time goes during the agent runs (measured)",
                 x=0.01, ha="left", fontsize=14, color=INK, y=0.985)
    fig.text(0.01, 0.07,
             "Sums over every step of each platform's trace in traces/raw/: "
             + ", ".join(traces[p][0].stem for p in platforms) + ".  Llama-3.2-3B Q4_K_M, q4_0 KV, llama-server.\n"
             "Decode and prefill come from llama-server's timings. Tool gaps = time from one response to the next "
             "request: the live Wikipedia lookup plus building the next prompt.",
             ha="left", va="top", fontsize=8.5, color=INK_2)

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)
    return path


def main(trace_dir: Path = TRACE_DIR, out_path: Path = OUT_PATH) -> Path:
    try:
        traces = load_traces(trace_dir)
    except (FileNotFoundError, ValueError) as e:
        sys.exit(f"error: {e}")
    breakdowns = {p: time_breakdown(df) for p, (_, df) in traces.items()}
    for p, secs in breakdowns.items():
        shares = ", ".join(f"{PART_LABELS[k]} {100 * v / secs.sum():.1f}% ({v:,.1f} s)" for k, v in secs.items())
        print(f"{p:5s} total {secs.sum():7.1f} s: {shares}")
    path = plot_pies(breakdowns, traces, out_path)
    try:
        print(f"wrote {path.relative_to(REPO_ROOT)}")
    except ValueError:
        print(f"wrote {path}")
    return path


if __name__ == "__main__":
    main()
