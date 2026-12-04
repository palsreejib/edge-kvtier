"""M3 (tool-gap tier controller) results: runs P with the EWMA and oracle gap predictors in awake and PASR modes
on each platform's trace, saves the per-gap log and a summary, and draws three bar charts.

Run from the repo root:
    python analysis/m3_results.py                        # every trace in traces/raw, nominal energy, SP = 64 MiB
    python analysis/m3_results.py --sp-mib 32 --scenario e_pessimistic --traces traces/raw/2026-11-30_igpu_q4.csv

Data (results/M3/, overwritten each run):
    m3_summary.csv   one row per (platform, predictor, mode): gap count, count of each D1+D2 decision,
                     gap energy (sum of prev_gap_energy_mJ), EVICT reload exposed ms, GATE refill ms
    m3_gaps.csv      one row per gap (the step after it): decision, gap length, gap energy, exposed and refill ms

Plots (analysis/plots/):
    m3_decisions.png    per-gap decisions summed over the trace, stacked by D1+D2 decision
    m3_gap_energy.png   gap energy summed over the trace; awake and PASR in separate panels (very different scales)
    m3_exposed.png      exposed reload ms summed over the trace, stacked: EVICT reload not hidden by the gap +
                        scratchpad refill after a GATE (both land on TTFT; the simulator's t_exposed_ms is their sum)

Each platform is one group of four bars: EWMA awake, EWMA PASR, oracle awake, oracle PASR. Gap energy here is
what M3 charges for the gap itself (retention, write-back, EVICT transfers, background power); the refill after a
GATE is charged to the next step and is not in it.
"""

import argparse
import sys
import warnings
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib                                                   # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                     # noqa: E402
from matplotlib.patches import Patch                                # noqa: E402

from model.model import MEBI                                        # noqa: E402
from model.simulator import TraceSimulator, make_policy, SCENARIOS  # noqa: E402
from analysis.run_all import MODES, find_traces                     # noqa: E402

OUT_DIR = REPO_ROOT / "results" / "M3"
PLOT_DIR = REPO_ROOT / "analysis" / "plots"
SUMMARY_CSV, GAPS_CSV = "m3_summary.csv", "m3_gaps.csv"
DEFAULT_SP_MIB = 64.0
PREDICTORS = {"EWMA": "m3", "oracle": "m3_oracle"}          # label -> simulator gap policy
MODE_LABELS = {"awake": "awake", "pasr": "PASR"}
BARS = [(p, m) for p in PREDICTORS for m in MODES]          # EWMA awake, EWMA pasr, oracle awake, oracle pasr
PLATFORM_LABELS = {"cpu": "CPU", "igpu": "iGPU", "4060": "RTX 4060"}
# Every D1+D2 combination M3 can record (DROP always records D1 = GATE). Fixed colors, so a decision keeps its
# color whichever ones appear.
DECISIONS = ["RETAIN+KEEP", "GATE+KEEP", "RETAIN+EVICT", "GATE+EVICT", "GATE+DROP"]
DECISION_COLORS = {"RETAIN+KEEP": "#257de0", "GATE+KEEP": "#f47230", "RETAIN+EVICT": "#00b894",
                   "GATE+EVICT": "#f2a600", "GATE+DROP": "#ee7fac"}
PREDICTOR_COLORS = {"EWMA": "#257de0", "oracle": "#f47230"}
EXPOSED_PARTS = [("refill_ms", "scratchpad refill after GATE", "#257de0"),
                 ("evict_exposed_ms", "EVICT reload not hidden by the gap", "#f47230")]


def _fmt_value(v: float) -> str:
    """Bar label: enough digits to tell close bars apart."""
    return f"{v:,.2f}" if v < 10 else f"{v:,.1f}" if v < 100 else f"{v:,.0f}"
INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"
BAR_W, GROUP_GAP = 0.8, 1.0                                  # bar width; extra space between platform groups


###################################################################################
#   RUNS
###################################################################################
def run_p(trace: pd.DataFrame, predictor: str, mode: str, sp_bytes: int, scenario: str) -> pd.DataFrame:
    """Steps table of P with the given gap predictor and DRAM gap mode."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        policy = make_policy("P", sp_bytes=sp_bytes, gap_policy=PREDICTORS[predictor])
        steps, _ = TraceSimulator(policy, scenario=scenario, overrides={"gap_dram_mode": MODES[mode]}).run(trace)
    return steps


def gap_rows(steps: pd.DataFrame) -> pd.DataFrame:
    """One row per gap: the step after it carries the decision, gap energy and exposed/refill time."""
    g = steps[steps["prev_gap_decision"].astype(str).str.len() > 0].copy()
    g["evict_exposed_ms"] = (g["t_exposed_ms"] - g["t_refill_ms"]).clip(lower=0.0)
    return g


def summarize(platform: str, predictor: str, mode: str, gaps: pd.DataFrame) -> dict:
    unknown = set(gaps["prev_gap_decision"]) - set(DECISIONS)
    if unknown:
        raise RuntimeError(f"unexpected M3 decision labels {sorted(unknown)}; add them to DECISIONS")
    counts = gaps["prev_gap_decision"].value_counts()
    return {"platform": platform, "predictor": predictor, "mode": mode, "n_gaps": len(gaps),
            **{d: int(counts.get(d, 0)) for d in DECISIONS},
            "gap_energy_mJ": gaps["prev_gap_energy_mJ"].sum(),
            "evict_exposed_ms": gaps["evict_exposed_ms"].sum(),
            "refill_ms": gaps["t_refill_ms"].sum(),
            "exposed_total_ms": gaps["t_exposed_ms"].sum()}


def run_all_m3(traces: dict, sp_bytes: int, scenario: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, logs = [], []
    for platform, (path, trace) in traces.items():
        for predictor, mode in BARS:
            g = gap_rows(run_p(trace, predictor, mode, sp_bytes, scenario))
            rows.append(summarize(platform, predictor, mode, g))
            log = g[["task_id", "step", "tool_name", "prev_gap_ms", "prev_gap_decision", "prev_gap_energy_mJ",
                     "evict_exposed_ms", "t_refill_ms", "t_exposed_ms", "prev_gap_kv_bytes_held"]].copy()
            log.insert(0, "mode", mode)
            log.insert(0, "predictor", predictor)
            log.insert(0, "platform", platform)
            log.insert(0, "trace", Path(path).stem)
            logs.append(log)
    summary = pd.DataFrame(rows)
    summary.insert(3, "sp_mib", sp_bytes / MEBI)
    summary.insert(4, "scenario", scenario)
    return summary, pd.concat(logs, ignore_index=True)


###################################################################################
#   PLOTS
###################################################################################
def _style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK_2)
    ax.tick_params(colors=INK_2, labelcolor=INK)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _positions(platforms: list[str], n_bars: int) -> dict[str, list[float]]:
    """x of each bar, grouped by platform with a gap between groups."""
    return {p: [i * (n_bars + GROUP_GAP) + j for j in range(n_bars)] for i, p in enumerate(platforms)}


def _group_axis(ax, pos: dict, bar_labels: list[str]):
    """Bar labels under each bar, platform names under each group."""
    xs, labels = [], []
    for p, xp in pos.items():
        xs += xp
        labels += bar_labels
    ax.set_xticks(xs, labels, fontsize=8)
    ax.tick_params(axis="x", length=0, pad=4)
    for p, xp in pos.items():
        ax.annotate(PLATFORM_LABELS.get(p, p), xy=(sum(xp) / len(xp), 0), xycoords=("data", "axes fraction"),
                    xytext=(0, -34), textcoords="offset points", ha="center", va="top", fontsize=10,
                    fontweight="bold", color=INK)


def _bar_labels() -> list[str]:
    return [f"{p}\n{MODE_LABELS[m]}" for p, m in BARS]


def _row(summary: pd.DataFrame, platform: str, predictor: str, mode: str) -> pd.Series:
    return summary[(summary.platform == platform) & (summary.predictor == predictor) & (summary["mode"] == mode)].iloc[0]


def plot_decisions(summary: pd.DataFrame, path: Path):
    platforms = list(dict.fromkeys(summary["platform"]))
    present = [d for d in DECISIONS if summary[d].sum() > 0]
    pos = _positions(platforms, len(BARS))
    fig, ax = plt.subplots(figsize=(10, 5.2))
    ymax = summary["n_gaps"].max()
    for p in platforms:
        for x, (pred, mode) in zip(pos[p], BARS):
            r, bottom = _row(summary, p, pred, mode), 0
            for d in present:
                v = r[d]
                if v <= 0:
                    continue
                ax.bar(x, v, BAR_W, bottom=bottom, color=DECISION_COLORS[d], edgecolor="white", linewidth=1.5,
                       zorder=2)
                if v >= 0.06 * ymax:
                    ax.text(x, bottom + v / 2, f"{int(v)}", ha="center", va="center", fontsize=8, color="white",
                            fontweight="bold", zorder=3)
                bottom += v
    _group_axis(ax, pos, _bar_labels())
    ax.set_ylabel("gaps (count, whole trace)", color=INK)
    ax.set_ylim(0, ymax * 1.08)
    _style(ax)
    ax.legend(handles=[Patch(color=DECISION_COLORS[d], label=d) for d in present], title="D1 + D2 decision",
              frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=9, title_fontsize=9)
    ax.set_title("M3 per-gap decisions, summed over each trace (policy P)", loc="left", color=INK, fontsize=12)
    fig.subplots_adjust(bottom=0.2, right=0.8, left=0.08, top=0.9)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_gap_energy(summary: pd.DataFrame, path: Path):
    platforms = list(dict.fromkeys(summary["platform"]))
    preds = list(PREDICTORS)
    pos = _positions(platforms, len(preds))
    fig, axes = plt.subplots(1, len(MODES), figsize=(11, 4.8))
    for ax, mode in zip(axes, MODES):
        vals = {(p, pr): _row(summary, p, pr, mode)["gap_energy_mJ"] / 1e3 for p in platforms for pr in preds}
        top = max(vals.values()) or 1.0
        for p in platforms:
            for x, pr in zip(pos[p], preds):
                v = vals[(p, pr)]
                ax.bar(x, v, BAR_W, color=PREDICTOR_COLORS[pr], edgecolor="white", linewidth=1.5, zorder=2)
                ax.text(x, v + top * 0.015, _fmt_value(v), ha="center", va="bottom", fontsize=8, color=INK)
        _group_axis(ax, pos, preds)
        ax.set_ylim(0, top * 1.12)
        ax.set_ylabel("gap energy (J, whole trace)", color=INK)
        _style(ax)
        ax.set_title(f"{MODE_LABELS[mode]} mode", loc="left", color=INK, fontsize=11)
    fig.legend(handles=[Patch(color=PREDICTOR_COLORS[p], label=f"{p} predictor") for p in preds], frameon=False,
               loc="upper right", ncol=len(preds), fontsize=9)
    fig.suptitle("M3 gap energy, summed over each trace (policy P; each panel has its own scale)", x=0.01,
                 ha="left", color=INK, fontsize=12)
    fig.subplots_adjust(bottom=0.2, left=0.07, right=0.98, top=0.83, wspace=0.25)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_exposed(summary: pd.DataFrame, path: Path):
    platforms = list(dict.fromkeys(summary["platform"]))
    pos = _positions(platforms, len(BARS))
    fig, ax = plt.subplots(figsize=(10, 5.2))
    top = summary[[c for c, _, _ in EXPOSED_PARTS]].sum(axis=1).max() or 1.0     # tallest drawn stack
    for p in platforms:
        for x, (pred, mode) in zip(pos[p], BARS):
            r, bottom = _row(summary, p, pred, mode), 0.0
            for col, _, color in EXPOSED_PARTS:
                v = r[col]
                if v > 0:
                    ax.bar(x, v, BAR_W, bottom=bottom, color=color, edgecolor="white", linewidth=1.5, zorder=2)
                bottom += v
            ax.text(x, bottom + top * 0.015, _fmt_value(bottom), ha="center", va="bottom", fontsize=8, color=INK)
    _group_axis(ax, pos, _bar_labels())
    ax.set_ylabel("exposed reload (ms, whole trace)", color=INK)
    ax.set_ylim(0, top * 1.12)
    _style(ax)
    no_evict = summary["evict_exposed_ms"].sum() == 0
    handles = [Patch(color=c, label=lab + (" (no EVICT chosen: 0)" if col == "evict_exposed_ms" and no_evict
                                           else "")) for col, lab, c in EXPOSED_PARTS]
    ax.legend(handles=handles, frameon=False, loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2, fontsize=9)
    fig.suptitle("M3 exposed reload time on TTFT, summed over each trace (policy P)", x=0.01, ha="left",
                 color=INK, fontsize=12)
    fig.subplots_adjust(bottom=0.2, right=0.98, left=0.08, top=0.84)
    fig.savefig(path, dpi=150)
    plt.close(fig)


###################################################################################
#   MAIN
###################################################################################
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="M3 results: decisions, gap energy and exposed reload for P with "
                                             "EWMA and oracle predictors, awake and PASR.")
    ap.add_argument("--traces", nargs="+", metavar="CSV", help="traces (default: every CSV in traces/raw)")
    ap.add_argument("--sp-mib", type=float, default=DEFAULT_SP_MIB, help="scratchpad size in MiB (default 64)")
    ap.add_argument("--scenario", default="e_nominal", choices=list(SCENARIOS), help="energy scenario")
    ap.add_argument("--out-dir", default=str(OUT_DIR), help="where the CSVs go (default results/M3)")
    ap.add_argument("--plot-dir", default=str(PLOT_DIR), help="where the PNGs go (default analysis/plots)")
    a = ap.parse_args(argv)

    traces = find_traces(a.traces)
    summary, gaps = run_all_m3(traces, int(round(a.sp_mib * MEBI)), a.scenario)
    out, plots = Path(a.out_dir), Path(a.plot_dir)
    out.mkdir(parents=True, exist_ok=True)
    plots.mkdir(parents=True, exist_ok=True)
    summary.round(4).to_csv(out / SUMMARY_CSV, index=False)
    gaps.round(4).to_csv(out / GAPS_CSV, index=False)
    plot_decisions(summary, plots / "m3_decisions.png")
    plot_gap_energy(summary, plots / "m3_gap_energy.png")
    plot_exposed(summary, plots / "m3_exposed.png")
    print(f"Wrote {out / SUMMARY_CSV}, {out / GAPS_CSV}")
    print(f"Plots: {plots / 'm3_decisions.png'}, {plots / 'm3_gap_energy.png'}, {plots / 'm3_exposed.png'}\n")
    cols = ["platform", "predictor", "mode", "n_gaps"] + [d for d in DECISIONS if summary[d].sum() > 0] + \
           ["gap_energy_mJ", "evict_exposed_ms", "refill_ms"]
    print(summary[cols].round(1).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
