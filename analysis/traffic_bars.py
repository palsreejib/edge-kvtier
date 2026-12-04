"""Headline bar chart: where the DRAM traffic goes, and what the tier changes.

Reads results/sim/run_all_summary.csv (written by analysis/run_all.py) and draws one figure per platform with
four panels, bars in the order B0, B1, P, P-M1, P-M2, P-M3:
    1. DRAM traffic, stacked: weights (grey) + KV (blue), with KV's share of the total above each bar
    2. KV DRAM traffic only, zoomed in, so the ablations are visible
    3. Total time (s)
    4. Total energy (J)
Only the "awake" DRAM mode is plotted: traffic and time are identical in both modes, only energy differs, and
the energy-by-mode comparison is in analysis/energy_robustness.py. P-oracle is left out (it only changes M3's
gap predictor, which is the M3 figure's job).

Outputs (overwritten on every run):
    analysis/plots/traffic_bars_<platform>.png

Run from the repo root:  python analysis/traffic_bars.py
"""
import sys
from pathlib import Path

import pandas as pd
import matplotlib
matplotlib.use("Agg")                     # file output only, no display needed
import matplotlib.pyplot as plt          # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
SUMMARY = REPO_ROOT / "results" / "sim" / "run_all_summary.csv"
PLOT_DIR = REPO_ROOT / "analysis" / "plots"

POLICIES = ["B0", "B1", "P", "P-M1", "P-M2", "P-M3"]
POLICY_LABELS = {"B0": "B0", "B1": "B1", "P": "P", "P-M1": "P−M1", "P-M2": "P−M2", "P-M3": "P−M3"}
MODE = "awake"
PLATFORM_LABELS = {"cpu": "CPU", "igpu": "iGPU (Arc, shared DDR5)", "4060": "RTX 4060 (GDDR6)"}

# Same palette and text colours as analysis/energy_robustness.py, so the figures match
INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"
C_WEIGHTS = "#b8b8b8"
C_KV = "#2370cd"
C_BAR = "#2370cd"
HIGHLIGHT = {"P": "#f47230"}   # P in Jack's orange, so the proposed design stands out


def _style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK_2)
    ax.tick_params(colors=INK_2, labelsize=9, length=3)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _label_bars(ax, xs, values, fmt):
    top = max(values)
    for x, v in zip(xs, values):
        ax.text(x, v + top * 0.015, fmt(v), ha="center", va="bottom", fontsize=7.5, color=INK)


def _subtitle(rows: pd.DataFrame) -> str:
    r = rows.set_index("policy").loc["P"]
    codec = "software" if str(r.sw_codec) == "True" else "hardware"
    return (f"Trace {r['trace']} ({int(r.n_tasks)} tasks) · scratchpad {r.sp_mib:g} MiB for P and ablations · "
            f"{codec} codec · {r.scenario} energy constants · DRAM awake during tool gaps")


def plot_platform(df: pd.DataFrame, platform: str, path: Path) -> Path:
    rows = df[(df.platform == platform) & (df["mode"] == MODE)].set_index("policy").loc[POLICIES]

    # sanity: the stacked parts must add up to the total DRAM traffic the simulator reports
    parts = rows.dram_weights_gib + rows.dram_kv_gib
    bad = (parts - rows.dram_gib).abs() > 1e-6 * rows.dram_gib.abs().clip(lower=1)
    if bad.any():
        raise ValueError(f"{platform}: weights + KV != dram_gib for {list(rows.index[bad])}")

    xs = list(range(len(POLICIES)))
    labels = [POLICY_LABELS[p] for p in POLICIES]
    fills = [HIGHLIGHT.get(p, C_BAR) for p in POLICIES]

    fig, axes = plt.subplots(1, 4, figsize=(17, 4.6))
    fig.subplots_adjust(left=0.05, right=0.99, top=0.78, bottom=0.12, wspace=0.32)

    # 1. DRAM traffic, weights + KV stacked
    ax = axes[0]
    ax.bar(xs, rows.dram_weights_gib, color=C_WEIGHTS, label="Weights")
    ax.bar(xs, rows.dram_kv_gib, bottom=rows.dram_weights_gib, color=C_KV, label="KV cache")
    top = rows.dram_gib.max()
    for x, tot, kv in zip(xs, rows.dram_gib, rows.dram_kv_gib):
        ax.text(x, tot + top * 0.015, f"KV {100 * kv / tot:.1f}%", ha="center", va="bottom", fontsize=7.5, color=INK)
    ax.set_title("DRAM traffic (GiB)", loc="left", fontsize=10, color=INK)
    ax.set_ylim(0, top * 1.12)
    ax.legend(frameon=False, fontsize=8, ncol=2, loc="lower right", bbox_to_anchor=(1.0, 1.0))

    # 2. KV DRAM traffic only
    ax = axes[1]
    ax.bar(xs, rows.dram_kv_gib, color=[HIGHLIGHT.get(p, C_KV) for p in POLICIES])
    _label_bars(ax, xs, list(rows.dram_kv_gib), lambda v: f"{v:,.1f}")
    ax.set_title("KV DRAM traffic only (GiB)", loc="left", fontsize=10, color=INK)
    ax.set_ylim(0, rows.dram_kv_gib.max() * 1.12)

    # 3. Total time
    ax = axes[2]
    ax.bar(xs, rows.total_s, color=fills)
    _label_bars(ax, xs, list(rows.total_s), lambda v: f"{v:,.1f}")
    ax.set_title("Total time (s)", loc="left", fontsize=10, color=INK)
    ax.set_ylim(0, rows.total_s.max() * 1.12)

    # 4. Total energy
    ax = axes[3]
    ax.bar(xs, rows.energy_J, color=fills)
    _label_bars(ax, xs, list(rows.energy_J), lambda v: f"{v:,.0f}")
    ax.set_title("Total energy (J)", loc="left", fontsize=10, color=INK)
    ax.set_ylim(0, rows.energy_J.max() * 1.12)

    for ax in axes:
        _style(ax)
        ax.set_xticks(xs)
        ax.set_xticklabels(labels)

    b1, p = rows.loc["B1"], rows.loc["P"]
    title = (f"{PLATFORM_LABELS.get(platform, platform)}: P removes "
             f"{100 * (1 - p.dram_kv_gib / b1.dram_kv_gib):.0f}% of KV traffic vs B1, but only "
             f"{100 * (1 - p.dram_gib / b1.dram_gib):.0f}% of total DRAM traffic (weights dominate)")
    fig.suptitle(title, x=0.01, ha="left", fontsize=13, color=INK, y=0.985)
    fig.text(0.01, 0.905, _subtitle(rows.reset_index()), ha="left", va="top", fontsize=8.5, color=INK_2)

    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)
    return path


def main() -> list[Path]:
    df = pd.read_csv(SUMMARY)
    missing = [p for p in POLICIES if p not in set(df.policy)]
    if missing:
        sys.exit(f"{SUMMARY} has no rows for {missing}; rerun analysis/run_all.py")
    out = []
    for platform in [p for p in ("igpu", "4060", "cpu") if p in set(df.platform)]:
        path = plot_platform(df, platform, PLOT_DIR / f"traffic_bars_{platform}.png")
        print(f"wrote {path.relative_to(REPO_ROOT)}")
        out.append(path)
    return out


if __name__ == "__main__":
    main()