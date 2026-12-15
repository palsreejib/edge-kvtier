"""M1 scratchpad sweep: run policy P at a range of scratchpad sizes on every platform trace, write the
results to results/M1_sweep/, and plot KV DRAM traffic and energy against scratchpad size into analysis/plots/.

Sizes (MiB): 0, 1, 2, 4, 8, 16, 32, 48, 64, 96, 128, 256. At SP = 0, P has no scratchpad (same as P-M1).
Every other setting matches run_all.py: hardware codec, fused kernel, chunk 512, e_nominal, awake DRAM in gaps.

Outputs. Every run overwrites the previous sweep's files (same names), so the folder always holds the latest sweep:
    results/M1_sweep/sweep_summary.csv      THE file to plot from: one row per (platform, sp_mib), sums over all
                                            tasks (energy_J, dram_kv_gib, total_s, e_leak_mJ, ...), plus
                                            kv_reduction_frac, energy_vs_sp0_pct, is_knee, is_energy_min
    results/M1_sweep/knee_and_min.csv       one row per platform: the knee and the energy minimum
    results/M1_sweep/<trace>_steps.csv      full per-step simulator output for every size (simulator format)
    results/M1_sweep/<trace>_tasks.csv      full per-task simulator output for every size
    analysis/plots/m1_sweep.pdf             one panel per platform (7 in wide, two-column figure): KV DRAM traffic
                                            (blue, left axis from 0) and total energy (red, right axis zoomed to
                                            the data) vs scratchpad size on a log2 axis (0 MiB one step left of
                                            the smallest size, with a break mark); dotted line = knee, open ring
                                            = energy minimum. Same style as analysis/codec_sweep.py.
    analysis/plots/m1_sweep_<platform>.pdf  the same for one platform (3.4 in wide, one column)
    results/M1_sweep/<platform>_codec_compare.csv  CPU and iGPU: the sweep again with the HW codec's throughput
                                            sized to SRAM bandwidth (T_codec_tuner = BW_SRAM / BW_kv), next to
                                            the original rows
    analysis/plots/m1_sweep_cpu_codec_sram.pdf  the CPU sweep with that codec (solid) over the original (dashed)
    analysis/plots/m1_sweep_codec_sram_cpu_igpu.pdf  CPU and iGPU panels stacked in one ACM sigconf column
                                            (3.33 in wide), same solid/dashed scheme
                                            Skip all three with --no-codec-compare.

Knee: the smallest swept size that removes at least --knee-frac (default 90%) of the KV DRAM traffic the
scratchpad can remove, i.e. dram_kv_gib <= kv(smallest size) - frac * (kv(smallest size) - min kv over the sweep).
Energy minimum: the swept size with the lowest total energy. Past it, SRAM leakage grows faster than the
DRAM energy the extra capacity saves. A minimum at the largest swept size is flagged (the sweep may be too short).

Run from the repo root:
    uv run python analysis/scratchpad_sweep.py
    uv run python analysis/scratchpad_sweep.py --mode pasr --platforms igpu
    uv run python analysis/scratchpad_sweep.py --sizes 0 16 32 48 64 80 96 --knee-frac 0.95
"""

import argparse
import math
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:          # so `python analysis/scratchpad_sweep.py` finds the packages
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib                                                   # noqa: E402
matplotlib.use("Agg")                                               # file output only, no display needed
import matplotlib.pyplot as plt                                     # noqa: E402
from matplotlib.lines import Line2D                                 # noqa: E402
from matplotlib.ticker import FuncFormatter, MaxNLocator           # noqa: E402

from model.model import DEFAULT_N_UBATCH, MEBI                      # noqa: E402
from model.constants import SCENARIOS                               # noqa: E402
from model.simulator import MissingConstantError, TraceSimulator, load_params, make_policy   # noqa: E402
from analysis.run_all import MODES, canonical_platform, find_traces, summarize_run  # noqa: E402
# same colors, sizes and paper style as the codec sweep, so the figures match in the paper
from analysis.codec_sweep import BLUE, RED, INK_2, GRID, LW, MS, HEAD_BYTES, _paper_style  # noqa: E402

DEFAULT_SIZES_MIB = (0, 1, 2, 4, 8, 16, 32, 48, 64, 96, 128, 256)
DEFAULT_KNEE_FRAC = 0.90
OUT_DIR = REPO_ROOT / "results" / "M1_sweep"
PLOT_DIR = REPO_ROOT / "analysis" / "plots"
SUMMARY_CSV = "sweep_summary.csv"
POINTS_CSV = "knee_and_min.csv"
PLOT_NAME = "m1_sweep"
POLICY = "P"

PLATFORM_LABELS = {"cpu": "CPU", "igpu": "iGPU", "4060": "RTX 4060"}
PLATFORM_ORDER = ("cpu", "igpu", "4060")
XLABEL = "Scratchpad size (MiB, log scale)"
# CPU codec comparison: the original codec (throughput sized to DRAM KV bandwidth) drawn behind, dashed and faded
CODEC_COMPARE_CSV = "{platform}_codec_compare.csv"
CODEC_COMPARE_PLOT = "m1_sweep_cpu_codec_sram"
CODEC_STACK_PLATFORMS = ("cpu", "igpu")
CODEC_STACK_PLOT = "m1_sweep_codec_sram_cpu_igpu"
COLUMN_IN = 3.33      # ACM sigconf \columnwidth: (8.5 in page - 2 x 54 pt margins - 24 pt column gap) / 2
BG_ALPHA, BG_LW, BG_MS, BG_DASH = 0.45, 1.0, 3.0, (0, (3.5, 2))

SUMMARY_FIRST_COLS = ["platform", "sp_mib", "mode", "M_tokens", "dram_kv_gib", "kv_reduction_frac", "energy_J",
                      "energy_vs_sp0_pct", "is_knee", "is_energy_min", "total_s", "dram_gib", "dram_weights_gib",
                      "sram_kv_gib", "e_leak_mJ", "e_mem_mJ", "e_codec_mJ", "e_compute_mJ", "gap_energy_J"]


###################################################################################
#   SWEEP
###################################################################################
def run_sweep(traces: dict, sizes_mib: list[float], mode: str, *, scenario: str, sw_codec: bool,
              fused_kernel: bool, chunk: int, quiet: bool = False, overrides: dict | None = None):
    """Run P at every size on every trace. overrides: extra constants (e.g. T_codec_tuner) for every run.
    Returns (summary rows, {trace path: (steps, tasks)})."""
    rows, detail = [], {}
    n_runs, i = len(traces) * len(sizes_mib), 0
    for platform, (path, trace) in traces.items():
        all_steps, all_tasks = [], []
        for mib in sizes_mib:
            i += 1
            policy = make_policy(POLICY, sp_bytes=int(round(mib * MEBI)), sw_codec=sw_codec,
                                 fused_kernel=fused_kernel, chunk=chunk)
            sim = TraceSimulator(policy, scenario=scenario,
                                 overrides={"gap_dram_mode": MODES[mode], **(overrides or {})})
            try:
                steps, tasks = sim.run(trace)
            except MissingConstantError as e:
                raise SystemExit(f"error: {e}")
            row = summarize_run(POLICY, mode, path, steps, tasks)
            row["sp_mib"] = mib
            row["M_tokens"] = int(steps["M_tokens"].iloc[0])
            rows.append(row)
            all_steps.append(steps)
            all_tasks.append(tasks)
            if not quiet:
                print(f"[{i:2d}/{n_runs}] {platform:<5} SP {mib:6g} MiB  KV DRAM {row['dram_kv_gib']:8.2f} GiB  "
                      f"energy {row['energy_J']:9.2f} J", flush=True)
        detail[path] = (pd.concat(all_steps, ignore_index=True), pd.concat(all_tasks, ignore_index=True))
    return rows, detail


def find_knee(sp_mib: pd.Series, kv_gib: pd.Series, frac: float) -> float | None:
    """Smallest size whose KV DRAM traffic is within (1 - frac) of the removable traffic from the floor.
    Removable = kv at the smallest size - the lowest kv in the sweep. None if nothing is removable."""
    order = sp_mib.sort_values().index
    sp, kv = sp_mib.loc[order], kv_gib.loc[order]
    removable = kv.iloc[0] - kv.min()
    if removable <= 0:
        return None
    target = kv.iloc[0] - frac * removable
    hit = sp[kv <= target + 1e-9 * max(1.0, abs(target))]
    return float(hit.iloc[0])


def annotate_sweep(summary: pd.DataFrame, knee_frac: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Add kv_reduction_frac, energy_vs_sp0_pct, is_knee, is_energy_min; build the per-platform points table."""
    order = list(dict.fromkeys(summary["platform"]))  # keep trace order (cpu, igpu, 4060), not alphabetical
    summary = summary.sort_values("sp_mib", kind="stable").copy()
    points = []
    parts = []
    for platform in order:
        g = summary[summary["platform"] == platform].copy()
        kv0, kv_min = g["dram_kv_gib"].iloc[0], g["dram_kv_gib"].min()
        e0 = g["energy_J"].iloc[0]
        g["kv_reduction_frac"] = (kv0 - g["dram_kv_gib"]) / (kv0 - kv_min) if kv0 > kv_min else 0.0
        g["energy_vs_sp0_pct"] = (g["energy_J"] - e0) / e0 * 100
        knee = find_knee(g["sp_mib"], g["dram_kv_gib"], knee_frac)
        i_min = g["energy_J"].idxmin()
        e_min_sp = g.loc[i_min, "sp_mib"]
        g["is_knee"] = g["sp_mib"] == knee
        g["is_energy_min"] = g.index == i_min
        k = g[g["is_knee"]].iloc[0] if knee is not None else None
        sizes = g["sp_mib"]
        points.append({
            "platform": platform,
            "mode": g["mode"].iloc[0],
            "knee_frac": knee_frac,
            "knee_sp_mib": knee,
            "knee_M_tokens": k["M_tokens"] if k is not None else None,
            "knee_dram_kv_gib": k["dram_kv_gib"] if k is not None else None,
            "knee_energy_J": k["energy_J"] if k is not None else None,
            "energy_min_sp_mib": e_min_sp,
            "energy_min_J": g.loc[i_min, "energy_J"],
            "energy_min_dram_kv_gib": g.loc[i_min, "dram_kv_gib"],
            "energy_at_smallest_J": e0,
            "energy_at_largest_J": g["energy_J"].iloc[-1],
            "energy_min_vs_smallest_pct": (g.loc[i_min, "energy_J"] - e0) / e0 * 100,
            "kv_at_smallest_gib": kv0,
            "kv_floor_gib": kv_min,
            "energy_min_at_sweep_edge": bool(e_min_sp in (sizes.min(), sizes.max())),
        })
        parts.append(g)
    summary = pd.concat(parts)
    cols = SUMMARY_FIRST_COLS + [c for c in summary.columns if c not in SUMMARY_FIRST_COLS]
    return summary[cols].reset_index(drop=True), pd.DataFrame(points)


def write_outputs(summary: pd.DataFrame, points: pd.DataFrame, detail: dict, out_dir: Path) -> list[Path]:
    """Overwrite (never merge) every output CSV, so the folder only holds the latest sweep."""
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for df, name in ((summary, SUMMARY_CSV), (points, POINTS_CSV)):
        df.to_csv(out_dir / name, index=False)
        written.append(out_dir / name)
    for path, (steps, tasks) in detail.items():
        for df, suffix in ((steps, "steps"), (tasks, "tasks")):
            p = out_dir / f"{Path(path).stem}_{suffix}.csv"
            df.to_csv(p, index=False)
            written.append(p)
    return written


###################################################################################
#   PLOTS (paper style, shared with analysis/codec_sweep.py)
###################################################################################
def _xpos(sizes) -> dict[float, float]:
    """x position of each size on a log2 axis. 0 MiB has no log, so it sits one step left of the smallest
    non-zero size (a break mark on the axis shows the gap)."""
    pos = [s for s in sizes if s > 0]
    zero_x = math.log2(min(pos)) - 1 if pos else 0.0
    return {s: (math.log2(s) if s > 0 else zero_x) for s in sizes}


def _xticks(sizes, every: int = 1) -> tuple[list[float], list[str]]:
    """Ticks at 0 and at the powers of two inside the swept range, keeping every `every`-th power counted down
    from the largest (narrow panels use 2: 0, 1, 4, 16, 64, 256). Other swept sizes are points without labels."""
    xp = _xpos(sizes)
    ticks, labels = [], []
    if 0 in xp:
        ticks.append(xp[0]); labels.append("0")
    pos = [s for s in sizes if s > 0]
    if pos:
        lo, hi = math.ceil(math.log2(min(pos))), math.floor(math.log2(max(pos)))
        for k in range(lo, hi + 1):
            if (hi - k) % every == 0:
                ticks.append(float(k)); labels.append(f"{2 ** k:g}")
    return ticks, labels


def _axis_break(ax, x0: float, x1: float):
    """Two short slashes on the x axis between the 0 point and the first log2 point."""
    xm = (x0 + x1) / 2
    for dx in (-0.07, 0.07):
        ax.plot([xm + dx - 0.06, xm + dx + 0.06], [-0.025, 0.025], transform=ax.get_xaxis_transform(),
                color="black", lw=0.8, clip_on=False, zorder=5)


def draw_panel(ax, g: pd.DataFrame, pt: pd.Series, title: str | None, left_label: bool, right_label: bool,
               xlabel: bool = True, tick_every: int = 1, background: pd.DataFrame | None = None):
    """Blue: KV DRAM traffic (GiB, left axis from 0). Red: total energy (J, right axis zoomed to the data).
    Dotted line: knee. Open ring: energy minimum. background: another sweep of the same sizes, drawn behind
    as thin dashed lines in the same colors (knee and minimum are marked for g only)."""
    g = g.sort_values("sp_mib")
    xp = _xpos(list(g["sp_mib"]))
    x = g["sp_mib"].map(xp)
    ax2 = ax.twinx()
    both = [g] if background is None else [g, background]
    if background is not None:
        b = background.sort_values("sp_mib")
        xb = b["sp_mib"].map(xp)
        ax.plot(xb, b["dram_kv_gib"], color=BLUE, alpha=BG_ALPHA, lw=BG_LW, ls=BG_DASH, marker="o",
                ms=BG_MS, zorder=2, clip_on=False)
        ax2.plot(xb, b["energy_J"], color=RED, alpha=BG_ALPHA, lw=BG_LW, ls=BG_DASH, marker="s",
                 ms=BG_MS - 0.5, zorder=2, clip_on=False)
    ax.plot(x, g["dram_kv_gib"], color=BLUE, marker="o", ms=MS, lw=LW, zorder=3, clip_on=False)
    ax2.plot(x, g["energy_J"], color=RED, marker="s", ms=MS - 0.5, lw=LW, zorder=3, clip_on=False)

    knee = pt["knee_sp_mib"]
    if pd.notna(knee):
        ax.axvline(xp[knee], color=INK_2, lw=0.8, ls=(0, (2, 2)), zorder=1)
        ax.text(xp[knee] + 0.12, 0.98, "knee", transform=ax.get_xaxis_transform(), fontsize=7, color=INK_2,
                ha="left", va="top")
    e_min = pt["energy_min_sp_mib"]
    ax2.plot([xp[e_min]], [pt["energy_min_J"]], ls="none", marker="o", ms=MS + 5, mfc="none", mec=RED,
             mew=0.9, zorder=4, clip_on=False)

    ax.set_ylim(0, max(d["dram_kv_gib"].max() for d in both) * HEAD_BYTES)
    lo, hi = min(d["energy_J"].min() for d in both), max(d["energy_J"].max() for d in both)
    span = (hi - lo) or abs(hi) * 0.01 or 1.0
    # zoomed (the change is a few percent of the total); extra room on top keeps the red line in the lower part
    # of the panel, below where the blue line starts
    ax2.set_ylim(lo - 0.3 * span, hi + 0.9 * span)
    ax2.yaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
    ax2.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))

    ticks, labels = _xticks(list(g["sp_mib"]), tick_every)
    ax.set_xticks(ticks, labels)
    ax.set_xlim(min(xp.values()) - 0.4, max(xp.values()) + 0.4)
    if 0 in xp and len(xp) > 1:
        _axis_break(ax, xp[0], min(v for s, v in xp.items() if s > 0))
    if xlabel:
        ax.set_xlabel(XLABEL)
    if left_label:
        ax.set_ylabel("KV DRAM traffic (GiB)", color=BLUE)
    if right_label:
        ax2.set_ylabel("Total energy (J)", color=RED)
    ax.tick_params(axis="y", colors=BLUE)
    ax2.tick_params(axis="y", colors=RED)
    ax.spines["left"].set_color(BLUE)
    ax2.spines["right"].set_color(RED)
    for a in (ax, ax2):
        a.spines["top"].set_visible(False)
    ax2.spines["left"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.yaxis.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    if title:
        ax.set_title(title, fontsize=8.5, pad=4)
    return ax2


def _legend_handles():
    return [Line2D([], [], color=BLUE, marker="o", ms=MS, lw=LW, label="KV DRAM traffic"),
            Line2D([], [], color=RED, marker="s", ms=MS - 0.5, lw=LW, label="Total energy"),
            Line2D([], [], ls="none", marker="o", ms=MS + 5, mfc="none", mec=RED, mew=0.9,
                   label="Energy minimum")]


def _codec_compare_legend(fig, top: float = 1.0):
    """Row 1: the measures; row 2: the codec sizing (legend fills column by column)."""
    gray = "#444444"
    kv = Line2D([], [], color=BLUE, marker="o", ms=MS, lw=LW, label="KV DRAM traffic")
    en = Line2D([], [], color=RED, marker="s", ms=MS - 0.5, lw=LW, label="Total energy")
    mn = Line2D([], [], ls="none", marker="o", ms=MS + 5, mfc="none", mec=RED, mew=0.9, label="Energy min.")
    sr = Line2D([], [], color=gray, lw=LW, label="Codec at SRAM BW")
    dr = Line2D([], [], color=gray, alpha=BG_ALPHA + 0.15, lw=BG_LW, ls=BG_DASH, label="Codec at DRAM BW")
    blank = Line2D([], [], ls="none", label=" ")
    # legend fills column by column: row 1 = the measures, row 2 = the codec sizing
    fig.legend(handles=[kv, sr, en, dr, mn, blank], loc="upper center", bbox_to_anchor=(0.5, top), ncol=3,
               frameon=False, handlelength=1.5, columnspacing=0.7, handletextpad=0.35, fontsize=6.5)


def plot_codec_compare(new: pd.DataFrame, new_pt: pd.Series, orig: pd.DataFrame, path: Path) -> Path:
    """One CPU panel (3.4 in): solid = codec throughput sized to SRAM bandwidth, dashed = original codec
    (sized to DRAM KV bandwidth). Knee and energy minimum are for the SRAM-sized codec."""
    _paper_style()
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    draw_panel(ax, new, new_pt, None, left_label=True, right_label=True, background=orig)
    _codec_compare_legend(fig)
    fig.tight_layout(rect=(0, 0, 1, 0.87))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_codec_compare_stack(runs: list[tuple[str, pd.DataFrame, pd.Series, pd.DataFrame]], path: Path) -> Path:
    """Panels stacked in one column (ACM sigconf column width): each platform's sweep with the codec sized to SRAM
    bandwidth (solid) over the original DRAM-sized codec (dashed). runs = [(platform, new, new_pt, orig)]."""
    _paper_style()
    n = len(runs)
    fig, axes = plt.subplots(n, 1, figsize=(COLUMN_IN, 0.55 + 2.05 * n), squeeze=False)
    for i, (platform, new, pt, orig) in enumerate(runs):
        ax = axes[i, 0]
        draw_panel(ax, new, pt, None, left_label=True, right_label=True, xlabel=(i == n - 1), background=orig,
                   tick_every=2)
        title = PLATFORM_LABELS.get(platform, platform)
        same = (orig.sort_values("sp_mib")["energy_J"].to_numpy() - new.sort_values("sp_mib")["energy_J"].to_numpy())
        if abs(same).max() <= 1e-9 * new["energy_J"].abs().max():
            title += " (both codec sizings identical: lines overlap)"     # dashed lines are fully hidden
        ax.set_title(title, fontsize=8.5, pad=3)
    _codec_compare_legend(fig)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.36 / (0.55 + 2.05 * n)), h_pad=0.8)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_sweep(summary: pd.DataFrame, points: pd.DataFrame, path: Path, platforms: list[str]) -> Path:
    """One panel per platform (7 in wide for several, 3.4 in for one), saved as a vector PDF."""
    _paper_style()
    n = len(platforms)
    fig, axes = plt.subplots(1, n, figsize=(7.0, 2.35) if n > 1 else (3.4, 2.45), squeeze=False)
    for i, (ax, p) in enumerate(zip(axes[0], platforms)):
        g = summary[summary["platform"] == p]
        pt = points[points["platform"] == p].iloc[0]
        draw_panel(ax, g, pt, PLATFORM_LABELS.get(p, p) if n > 1 else None, left_label=(i == 0),
                   right_label=(i == n - 1), xlabel=(n == 1), tick_every=2 if n > 1 else 1)
    if n > 1:
        fig.legend(handles=_legend_handles(), loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.0))
        fig.tight_layout(rect=(0, 0.07, 1, 0.9), w_pad=1.6)
        fig.supxlabel(XLABEL, fontsize=8, y=0.03)
    else:
        axes[0, 0].legend(handles=_legend_handles(), loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3,
                          frameon=False, handlelength=1.4, columnspacing=0.8, handletextpad=0.4, fontsize=7)
        fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


###################################################################################
#   CLI

###################################################################################
def run_codec_compare(traces: dict, sizes: list[float], a, summary: pd.DataFrame, out_dir: Path,
                      platform: str = "cpu") -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Re-sweep one platform with the hardware codec's throughput sized to SRAM bandwidth instead of DRAM KV
    bandwidth: T_codec = T_codec_tuner * BW_kv / (b_og r) with T_codec_tuner = BW_SRAM / BW_kv gives
    BW_SRAM / (b_og r). Writes <platform>_codec_compare.csv (both sizings). Returns (new rows, new points row,
    original rows)."""
    prm = load_params(platform, sp_bytes=MEBI, scenario=a.scenario)
    tuner = prm.BW_SRAM / prm.BW_kv
    rows, _ = run_sweep({platform: traces[platform]}, sizes, a.mode, scenario=a.scenario, sw_codec=False,
                        fused_kernel=not a.no_fused, chunk=a.chunk, quiet=True,
                        overrides={"T_codec_tuner": tuner})
    new, new_pts = annotate_sweep(pd.DataFrame(rows), a.knee_frac)
    orig = summary[summary["platform"] == platform]
    both = pd.concat([orig.assign(codec_throughput="DRAM KV bandwidth (original)", T_codec_tuner=1.0),
                      new.assign(codec_throughput="SRAM bandwidth", T_codec_tuner=tuner)], ignore_index=True)
    csv = out_dir / CODEC_COMPARE_CSV.format(platform=platform)
    both.to_csv(csv, index=False)
    pt = new_pts.iloc[0]
    print(f"\n{platform} with codec throughput = SRAM bandwidth (T_codec_tuner = {tuner:.3f}): knee "
          f"{pt.knee_sp_mib:g} MiB, energy min {pt.energy_min_sp_mib:g} MiB ({pt.energy_min_J:,.1f} J, "
          f"{pt.energy_min_vs_smallest_pct:+.2f}% vs 0 MiB). Wrote {csv}")
    return new, pt, orig


def main(argv: list[str] | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    ap = argparse.ArgumentParser(description="Sweep the M1 scratchpad size for policy P on every platform, "
                                             "write results/M1_sweep/ and plot to analysis/plots/.")
    ap.add_argument("--sizes", nargs="+", type=float, default=list(DEFAULT_SIZES_MIB), metavar="MIB",
                    help="scratchpad sizes in MiB (default: %(default)s)")
    ap.add_argument("--traces", nargs="+", metavar="CSV", help="trace CSVs, one per platform (default: traces/raw)")
    ap.add_argument("--platforms", nargs="+", metavar="NAME", help="only these platforms (cpu, igpu, 4060/rtx4060)")
    ap.add_argument("--mode", choices=list(MODES), default="awake", help="DRAM state in tool gaps (default awake)")
    ap.add_argument("--knee-frac", type=float, default=DEFAULT_KNEE_FRAC,
                    help="knee = smallest size removing this fraction of the removable KV DRAM traffic (default 0.9)")
    ap.add_argument("--scenario", default="e_nominal", choices=list(SCENARIOS), help="energy scenario")
    ap.add_argument("--sw-codec", action="store_true", help="software codec (default: hardware codec)")
    ap.add_argument("--no-fused", action="store_true", help="no fused kernel: new KV is re-read (llama.cpp)")
    ap.add_argument("--chunk", type=int, default=DEFAULT_N_UBATCH, help="prefill micro-batch size c")
    ap.add_argument("--out-dir", default=str(OUT_DIR), help="CSV output folder (default results/M1_sweep)")
    ap.add_argument("--plot-dir", default=str(PLOT_DIR), help="plot folder (default analysis/plots)")
    ap.add_argument("--no-plots", action="store_true", help="write the CSVs only")
    ap.add_argument("--no-codec-compare", action="store_true",
                    help="skip the extra CPU sweep with the HW codec's throughput sized to SRAM bandwidth")
    ap.add_argument("--quiet", action="store_true", help="no per-run progress lines")
    a = ap.parse_args(argv)

    sizes = sorted(dict.fromkeys(a.sizes))
    if len(sizes) < 2 or sizes[0] < 0:
        raise SystemExit("error: --sizes needs at least two sizes, all >= 0")
    if not 0 < a.knee_frac <= 1:
        raise SystemExit("error: --knee-frac must be in (0, 1]")
    traces = find_traces(a.traces)
    if a.platforms:
        wanted = [canonical_platform(p) for p in a.platforms]
        absent = [p for p in wanted if p not in traces]
        if absent:
            raise SystemExit(f"error: no trace for platform(s) {absent}. Traces cover {list(traces)}")
        traces = {p: traces[p] for p in traces if p in wanted}

    rows, detail = run_sweep(traces, sizes, a.mode, scenario=a.scenario, sw_codec=a.sw_codec,
                             fused_kernel=not a.no_fused, chunk=a.chunk, quiet=a.quiet)
    summary, points = annotate_sweep(pd.DataFrame(rows), a.knee_frac)
    out_dir = Path(a.out_dir)
    written = write_outputs(summary, points, detail, out_dir)
    print(f"\nWrote {len(written)} CSVs to {out_dir} (plot from {out_dir / SUMMARY_CSV})")

    for pt in points.itertuples(index=False):
        knee = "none" if pd.isna(pt.knee_sp_mib) else f"{pt.knee_sp_mib:g} MiB ({pt.knee_dram_kv_gib:.1f} GiB KV DRAM)"
        print(f"  {pt.platform:<5} knee {knee:<28} energy min {pt.energy_min_sp_mib:g} MiB "
              f"({pt.energy_min_J:,.1f} J, {pt.energy_min_vs_smallest_pct:+.2f}% vs smallest size)")
        if pt.energy_min_at_sweep_edge and pt.energy_min_sp_mib == max(sizes):
            print(f"        warning: {pt.platform} energy is lowest at the largest size; extend --sizes")

    if not a.no_plots:
        p0 = Path(a.plot_dir)
        present = list(points["platform"])
        order = [p for p in PLATFORM_ORDER if p in present] + [p for p in present if p not in PLATFORM_ORDER]
        made = [plot_sweep(summary, points, p0 / f"{PLOT_NAME}.pdf", order)]
        if len(order) > 1:
            made += [plot_sweep(summary, points, p0 / f"{PLOT_NAME}_{p}.pdf", [p]) for p in order]
        print(f"Wrote {len(made)} plots to {p0}: " + ", ".join(m.name for m in made))

    if "cpu" in traces and not a.no_codec_compare:
        if a.sw_codec:
            print("Skipping the codec comparison: it is for the hardware codec (drop --sw-codec).")
        else:
            runs = {p: run_codec_compare(traces, sizes, a, summary, out_dir, p)
                    for p in CODEC_STACK_PLATFORMS if p in traces}
            if not a.no_plots:
                p0 = Path(a.plot_dir)
                new, pt, orig = runs["cpu"]
                made = [plot_codec_compare(new, pt, orig, p0 / f"{CODEC_COMPARE_PLOT}.pdf")]
                if len(runs) == len(CODEC_STACK_PLATFORMS):
                    made.append(plot_codec_compare_stack([(p, *runs[p]) for p in CODEC_STACK_PLATFORMS],
                                                         p0 / f"{CODEC_STACK_PLOT}.pdf"))
                print("Wrote " + ", ".join(str(m) for m in made))
    return summary, points


if __name__ == "__main__":
    main(sys.argv[1:])
