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
    analysis/plots/m1_sweep.png             KV DRAM traffic (top row) and energy (bottom row) vs size, per platform
    analysis/plots/m1_sweep_<platform>.png  the same for one platform (for a single slide)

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
from matplotlib.ticker import FuncFormatter                         # noqa: E402

from model.model import DEFAULT_N_UBATCH, MEBI                      # noqa: E402
from model.constants import SCENARIOS                               # noqa: E402
from model.simulator import MissingConstantError, TraceSimulator, make_policy   # noqa: E402
from analysis.run_all import MODES, canonical_platform, find_traces, summarize_run  # noqa: E402

DEFAULT_SIZES_MIB = (0, 1, 2, 4, 8, 16, 32, 48, 64, 96, 128, 256)
DEFAULT_KNEE_FRAC = 0.90
OUT_DIR = REPO_ROOT / "results" / "M1_sweep"
PLOT_DIR = REPO_ROOT / "analysis" / "plots"
SUMMARY_CSV = "sweep_summary.csv"
POINTS_CSV = "knee_and_min.csv"
PLOT_NAME = "m1_sweep"
POLICY = "P"

PLATFORM_LABELS = {"cpu": "CPU", "igpu": "iGPU (Arc, shared DDR5)", "4060": "RTX 4060 (GDDR6)"}
# Reference palette (dataviz skill): categorical slots 1-2 for the two measures, text inks for annotations.
COLOR_KV = "#257de0"
COLOR_ENERGY = "#f47230"
INK = "#191919"
INK_2 = "#666666"
GRID = "#e6e6e6"

SUMMARY_FIRST_COLS = ["platform", "sp_mib", "mode", "M_tokens", "dram_kv_gib", "kv_reduction_frac", "energy_J",
                      "energy_vs_sp0_pct", "is_knee", "is_energy_min", "total_s", "dram_gib", "dram_weights_gib",
                      "sram_kv_gib", "e_leak_mJ", "e_mem_mJ", "e_codec_mJ", "e_compute_mJ", "gap_energy_J"]


###################################################################################
#   SWEEP
###################################################################################
def run_sweep(traces: dict, sizes_mib: list[float], mode: str, *, scenario: str, sw_codec: bool,
              fused_kernel: bool, chunk: int, quiet: bool = False):
    """Run P at every size on every trace. Returns (summary rows, {trace path: (steps, tasks)})."""
    rows, detail = [], {}
    n_runs, i = len(traces) * len(sizes_mib), 0
    for platform, (path, trace) in traces.items():
        all_steps, all_tasks = [], []
        for mib in sizes_mib:
            i += 1
            policy = make_policy(POLICY, sp_bytes=int(round(mib * MEBI)), sw_codec=sw_codec,
                                 fused_kernel=fused_kernel, chunk=chunk)
            sim = TraceSimulator(policy, scenario=scenario, overrides={"gap_dram_mode": MODES[mode]})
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
#   PLOTS
###################################################################################
def _style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK_2)
    ax.tick_params(colors=INK_2, labelsize=8.5, length=3)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _xticks(sizes):
    """Ticks at round sizes that don't collide on a linear axis: 0, then every 32 MiB step that was swept."""
    top = max(sizes)
    step = 32 if top <= 160 else 64
    ticks = [0] + [s for s in range(step, int(top) + 1, step)]
    if top not in ticks:
        ticks.append(top)
    return ticks


def plot_sweep(summary: pd.DataFrame, points: pd.DataFrame, path: Path, platforms: list[str],
               subtitle_parts: list[str], knee_frac: float) -> Path:
    """Two rows (KV DRAM GiB, energy J) x one column per platform. Each panel has its own y-scale:
    the platforms differ in absolute energy, and the effect of the scratchpad is a few percent."""
    n = len(platforms)
    narrow = n == 1                       # one platform: wrap the subtitle and stack the legend
    fig, axes = plt.subplots(2, n, figsize=(6.2 if narrow else 4.3 * n + 0.6, 7.4 if narrow else 6.6),
                             sharex=True, squeeze=False)
    gib = FuncFormatter(lambda v, _: f"{v:,.0f}")
    joule = FuncFormatter(lambda v, _: f"{v:,.0f}")
    for col, platform in enumerate(platforms):
        g = summary[summary["platform"] == platform].sort_values("sp_mib")
        pt = points[points["platform"] == platform].iloc[0]
        x = g["sp_mib"].to_numpy()
        ax_kv, ax_e = axes[0, col], axes[1, col]
        knee = pt["knee_sp_mib"]
        e_min_sp = pt["energy_min_sp_mib"]

        for ax, y, color in ((ax_kv, g["dram_kv_gib"], COLOR_KV), (ax_e, g["energy_J"], COLOR_ENERGY)):
            _style(ax)
            if pd.notna(knee):
                ax.axvline(knee, color=INK_2, linestyle=(0, (4, 3)), linewidth=1.1, zorder=1)
            if e_min_sp != knee:
                ax.axvline(e_min_sp, color=INK_2, linestyle=(0, (1, 2.5)), linewidth=1.2, zorder=1)
            ax.plot(x, y, color=color, linewidth=2, marker="o", markersize=5, markeredgecolor="white",
                    markeredgewidth=1, zorder=3, solid_capstyle="round")

        # KV panel: mark the knee on the curve, label it at the top of the dashed line
        ax_kv.set_title(PLATFORM_LABELS.get(platform, platform), fontsize=11, color=INK, loc="left", pad=8)
        ax_kv.yaxis.set_major_formatter(gib)
        ax_kv.set_ylim(bottom=0)
        if pd.notna(knee):
            ky = pt["knee_dram_kv_gib"]
            ax_kv.plot([knee], [ky], marker="o", markersize=11, markerfacecolor="none", markeredgecolor=INK,
                       markeredgewidth=1.6, zorder=4)
            ax_kv.annotate(f"knee {knee:g} MiB\n{ky:,.1f} GiB", xy=(knee, ky), xytext=(10, 18),
                           textcoords="offset points", fontsize=8.5, color=INK, ha="left", va="bottom",
                           bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="none", alpha=0.9), zorder=5)

        # energy panel: mark the minimum on the curve
        ey = pt["energy_min_J"]
        ax_e.plot([e_min_sp], [ey], marker="o", markersize=11, markerfacecolor="none", markeredgecolor=INK,
                  markeredgewidth=1.6, zorder=4)
        lo, hi = g["energy_J"].min(), g["energy_J"].max()
        pad = (hi - lo) * 0.18 or 1.0
        ax_e.set_ylim(lo - pad, hi + pad)
        ax_e.yaxis.set_major_formatter(joule)
        # label in the panel's empty upper band (the curve only reaches the top at the sweep's ends), with a
        # leader line to the ringed minimum, so no label box sits on top of the curve
        label_x = 0.34 if e_min_sp <= 0.6 * x.max() else 0.06
        ax_e.annotate(f"min {ey:,.1f} J at {e_min_sp:g} MiB\n{pt['energy_min_vs_smallest_pct']:+.1f}% vs {x.min():g} MiB",
                      xy=(e_min_sp, ey), xytext=(label_x, 0.96), textcoords="axes fraction",
                      fontsize=8.5, color=INK, ha="left", va="top", zorder=5,
                      arrowprops=dict(arrowstyle="-", color=INK_2, linewidth=0.8, shrinkA=2, shrinkB=7))
        ax_e.set_xlabel("Scratchpad size (MiB)", fontsize=9, color=INK_2)
        ax_e.set_xticks(_xticks(x))
        ax_e.set_xlim(-0.03 * x.max(), x.max() * 1.03)

    axes[0, 0].set_ylabel("KV DRAM traffic (GiB)", fontsize=9.5, color=INK)
    axes[1, 0].set_ylabel("Energy, all tasks (J)", fontsize=9.5, color=INK)
    if narrow:
        subtitle = "  |  ".join(subtitle_parts[:2]) + "\n" + "  |  ".join(subtitle_parts[2:])
    else:
        subtitle = "  |  ".join(subtitle_parts)
    fig.suptitle("M1 scratchpad sweep, policy P", x=0.01, ha="left", fontsize=13, color=INK, y=0.995)
    fig.text(0.01, 0.958, subtitle, ha="left", va="top", fontsize=8.5, color=INK_2, linespacing=1.4)
    handles = [Line2D([], [], color=INK_2, linestyle=(0, (4, 3)), linewidth=1.1,
                      label=f"knee: smallest size removing {knee_frac:.0%} of removable KV DRAM traffic"),
               Line2D([], [], color=INK_2, linestyle=(0, (1, 2.5)), linewidth=1.2, label="energy minimum")]
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.01, 0.0), ncol=1 if narrow else 2,
               frameon=False, fontsize=8.5, labelcolor=INK_2)
    fig.tight_layout(rect=(0, 0.075 if narrow else 0.045, 1, 0.905 if narrow else 0.935))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)
    return path


###################################################################################
#   CLI
###################################################################################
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
        codec = "SW codec" if a.sw_codec else "HW codec"
        kernel = "no fused kernel" if a.no_fused else "fused kernel"
        subtitle = [f"{a.mode} DRAM in tool gaps", a.scenario, f"{codec}, {kernel}, chunk {a.chunk}",
                    "sums over all tasks of each platform's trace"]
        order = list(points["platform"])
        made = [plot_sweep(summary, points, p0 / f"{PLOT_NAME}.png", order, subtitle, a.knee_frac)]
        if len(order) > 1:
            made += [plot_sweep(summary, points, p0 / f"{PLOT_NAME}_{p}.png", [p], subtitle, a.knee_frac)
                     for p in order]
        print(f"Wrote {len(made)} plots to {p0}")
    return summary, points


if __name__ == "__main__":
    main(sys.argv[1:])
