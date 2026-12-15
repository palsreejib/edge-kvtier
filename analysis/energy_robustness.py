"""Energy robustness: does the policy ranking survive the energy-constant uncertainty?

Reruns B1, P, P-M1, P-M2 and P-M3 under every energy scenario (e_pessimistic, e_nominal, e_optimistic) and both
DRAM gap modes (active, pasr) on every platform trace, writes the results to results/energy/, and plots them
to analysis/plots/.

Scenario names describe the TIER's prospects, not total energy (model/constants.py, SCENARIOS):
    e_pessimistic  cheap DRAM, expensive and leaky SRAM, expensive ops: hurts the tier, LOWEST total energy
    e_optimistic   the reverse: helps the tier, HIGHEST total energy
DRAM modes: "active" is the simulator's awake mode (gap_dram_mode = 0: the whole DRAM stays awake through every
tool gap, paying P_precharge_static_DRAM while idle and P_active_static_DRAM while it moves data); "pasr" is
idealised partial-array self-refresh (gap_dram_mode = 1).
Other settings match run_all.py: 64 MiB scratchpad, hardware codec, fused kernel, chunk 512.

Outputs. Every run overwrites the previous files (same names):
    results/energy/energy_summary.csv     THE file to plot from: one row per (platform, policy, scenario, mode),
                                          sums over all tasks: energy_J, saved_vs_B1_pct, energy_rank (1 = least
                                          energy in its platform/scenario/mode), energy components, time, DRAM GiB
    results/energy/energy_ranking.csv     one row per (platform, mode, scenario): policies in energy order
    results/energy/<trace>_steps.csv      full per-step simulator output for every run
    results/energy/<trace>_tasks.csv      full per-task simulator output for every run
    analysis/plots/energy_total_<platform>.png    total energy: policies x 3 scenarios x {active, pasr}
    analysis/plots/energy_ranking_<platform>.png  policy order per (mode, scenario), lines link each policy
    analysis/plots/energy_saved_<platform>.png    % of B1's energy saved by each policy
    analysis/plots/energy_ranking_4060_active.pdf paper version of the ranking chart (PAPER_RANKING): one platform,
                                                  one DRAM mode, one column wide, no titles or energy values
    analysis/plots/energy_waterfall_<platform>.png where P's saving vs B1 comes from, one panel per scenario
                                                  (--waterfall-mode picks the DRAM mode, default active)
    results/energy/energy_waterfall.csv           the data behind it, for every policy vs B1: one row per
                                                  (platform, policy, scenario, mode, component), delta_J

Waterfall components (policy minus B1, same platform/scenario/mode; they sum exactly to the energy difference):
    runtime_background  chip static + DRAM background power x compute time: what finishing sooner saves
    dram_traffic        energy of bytes moved to and from DRAM (weights + KV)
    sram_traffic        energy of bytes moved to and from the scratchpad
    sram_leakage        scratchpad leakage x compute time
    codec               KV codec encode/decode energy
    compute             FLOP energy (identical for every policy on the same trace, so ~0)
    gaps_refill         tool-gap energy (M3 decisions) + scratchpad refills

Run from the repo root:
    uv run python analysis/energy_robustness.py
    uv run python analysis/energy_robustness.py --platforms igpu --no-plots
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:          # so `python analysis/energy_robustness.py` finds the packages
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib                                                   # noqa: E402
matplotlib.use("Agg")                                               # file output only, no display needed
import matplotlib.pyplot as plt                                     # noqa: E402
from matplotlib.patches import Patch                                # noqa: E402
from matplotlib.ticker import FuncFormatter                         # noqa: E402

from model.model import DEFAULT_N_UBATCH, MEBI                      # noqa: E402
from model.simulator import MissingConstantError, TraceSimulator, load_params, sram_leak_power   # noqa: E402
from analysis.run_all import (MODES, build_policy, canonical_platform, find_traces,  # noqa: E402
                              summarize_run)

POLICIES = ["B1", "P", "P-M1", "P-M2", "P-M3"]
BASELINE = "B1"
SCENARIO_ORDER = ["e_pessimistic", "e_nominal", "e_optimistic"]
MODE_SIM = {"active": "awake", "pasr": "pasr"}     # label used here -> run_all / simulator mode
DEFAULT_SP_MIB = 64.0
OUT_DIR = REPO_ROOT / "results" / "energy"
PLOT_DIR = REPO_ROOT / "analysis" / "plots"
SUMMARY_CSV = "energy_summary.csv"
RANKING_CSV = "energy_ranking.csv"
WATERFALL_CSV = "energy_waterfall.csv"
WATERFALL_POLICY = "P"
WATERFALL_STEPS = [   # (key, label on the chart)
    ("runtime_background", "Shorter runtime:\nstatic + DRAM\nbackground"),
    ("dram_traffic", "DRAM\ntraffic"),
    ("sram_traffic", "SRAM\ntraffic"),
    ("sram_leakage", "SRAM\nleakage"),
    ("codec", "KV codec"),
    ("compute", "Compute"),
    ("gaps_refill", "Tool gaps\n+ refills"),
]
COLOR_SAVE, COLOR_COST, COLOR_NET = "#257de0", "#f47230", "#191919"
# On the chart the small components are merged into one "Other" bar (the CSV keeps every component).
PLOT_BARS = [("runtime_background", "Shorter\nruntime*"), ("dram_traffic", "DRAM\ntraffic"),
             ("sram_leakage", "SRAM\nleakage"), ("other", "Other**")]
OTHER_PARTS = ("sram_traffic", "codec", "compute", "gaps_refill")

PLATFORM_LABELS = {"cpu": "CPU", "igpu": "iGPU (Arc, shared DDR5)", "4060": "RTX 4060 (GDDR6)"}
# Reference palette (dataviz skill). Scenarios are ordered (cheap DRAM -> expensive DRAM): one blue ramp, light->dark
# (ordinal steps 250 / 500 / 700, validated). Policies: categorical slots 1-5 in fixed order (validated).
SCENARIO_COLORS = {"e_pessimistic": "#84b9f3", "e_nominal": "#2370cd", "e_optimistic": "#0e3d7e"}
POLICY_COLORS = {"B1": "#257de0", "P": "#f47230", "P-M1": "#00b894", "P-M2": "#f2a600", "P-M3": "#ee7fac"}
INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"
TIE_PCT = 0.5          # ranking chart: neighbours closer than this (% of the lower energy) get an "≈" mark
# Paper figure: one compact ranking chart, one column wide (ACM sigconf \columnwidth = 3.33 in)
PAPER_RANKING = ("4060", "active")           # (platform, DRAM mode)
PAPER_COLUMN_IN = 3.33
SCENARIO_LABELS = {"e_pessimistic": "Pessimistic", "e_nominal": "Nominal", "e_optimistic": "Optimistic"}

SUMMARY_FIRST_COLS = ["platform", "policy", "scenario", "mode", "energy_J", "saved_vs_B1_pct", "energy_rank",
                      "total_s", "dram_gib", "dram_kv_gib", "e_compute_mJ", "e_mem_mJ", "e_codec_mJ", "e_leak_mJ",
                      "gap_energy_J"]


###################################################################################
#   RUNS
###################################################################################
def run_matrix(traces: dict, policies: list[str], scenarios: list[str], modes: list[str], *, sp_bytes: int,
               sw_codec: bool, fused_kernel: bool, chunk: int, quiet: bool = False):
    """Every (platform, scenario, mode, policy). Returns (summary rows, {trace path: (steps, tasks)})."""
    rows, detail = [], {}
    n_runs, i = len(traces) * len(scenarios) * len(modes) * len(policies), 0
    for platform, (path, trace) in traces.items():
        all_steps, all_tasks = [], []
        for scenario in scenarios:
            for mode in modes:
                for label in policies:
                    i += 1
                    policy = build_policy(label, sp_bytes, sw_codec, fused_kernel, chunk)
                    sim = TraceSimulator(policy, scenario=scenario,
                                         overrides={"gap_dram_mode": MODES[MODE_SIM[mode]]})
                    try:
                        steps, tasks = sim.run(trace)
                    except MissingConstantError as e:
                        raise SystemExit(f"error: {e}")
                    rows.append(summarize_run(label, mode, path, steps, tasks))
                    all_steps.append(steps)
                    all_tasks.append(tasks)
                    if not quiet:
                        print(f"[{i:2d}/{n_runs}] {platform:<5} {scenario:<13} {mode:<6} {label:<5} "
                              f"energy {rows[-1]['energy_J']:9.1f} J", flush=True)
        detail[path] = (pd.concat(all_steps, ignore_index=True), pd.concat(all_tasks, ignore_index=True))
    return rows, detail


def annotate(summary: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Add saved_vs_B1_pct and energy_rank within each (platform, scenario, mode); build the ranking table."""
    keys = ["platform", "scenario", "mode"]
    s = summary.copy()
    if BASELINE in set(s["policy"]):
        base = s[s["policy"] == BASELINE].set_index(keys)["energy_J"]
        ref = s.set_index(keys).index.map(base)
        s["saved_vs_B1_pct"] = (ref.to_numpy() - s["energy_J"].to_numpy()) / ref.to_numpy() * 100
    else:
        s["saved_vs_B1_pct"] = float("nan")
    s["energy_rank"] = s.groupby(keys, sort=False)["energy_J"].rank(method="first").astype(int)
    s = s[SUMMARY_FIRST_COLS + [c for c in s.columns if c not in SUMMARY_FIRST_COLS]]

    ranking = []
    for (platform, scenario, mode), g in s.groupby(keys, sort=False):
        g = g.sort_values("energy_J")
        row = {"platform": platform, "mode": mode, "scenario": scenario,
               "order_least_to_most": " < ".join(g["policy"])}
        for k, r in enumerate(g.itertuples(), start=1):
            row[f"rank{k}_policy"] = r.policy
            row[f"rank{k}_energy_J"] = r.energy_J
        ranking.append(row)
    ranking = pd.DataFrame(ranking)
    mode_pos = {m: i for i, m in enumerate(MODE_SIM)}
    scen_pos = {sc: i for i, sc in enumerate(SCENARIO_ORDER)}
    plat_pos = {p: i for i, p in enumerate(dict.fromkeys(s["platform"]))}
    ranking = ranking.sort_values(["platform", "mode", "scenario"],
                                  key=lambda c: c.map({**plat_pos, **mode_pos, **scen_pos})).reset_index(drop=True)
    return s.reset_index(drop=True), ranking


def write_outputs(summary: pd.DataFrame, ranking: pd.DataFrame, detail: dict, out_dir: Path) -> list[Path]:
    """Overwrite (never merge) every output CSV, so the folder only holds the latest run."""
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for df, name in ((summary, SUMMARY_CSV), (ranking, RANKING_CSV)):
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
    ax.tick_params(colors=INK_2, labelsize=9, length=3)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _titles(fig, title: str, subtitle: str):
    fig.suptitle(title, x=0.01, ha="left", fontsize=13, color=INK, y=0.985)
    fig.text(0.01, 0.935, subtitle, ha="left", va="top", fontsize=8.5, color=INK_2)


def _bar_offsets(n_scen: int, n_modes: int, width: float, pair_gap: float, scen_gap: float) -> list[list[float]]:
    """x offsets (bar centres) within one policy group: scenarios side by side, modes adjacent within a scenario."""
    total = n_scen * n_modes * width + n_scen * (n_modes - 1) * pair_gap + (n_scen - 1) * scen_gap
    x0, out = -total / 2 + width / 2, []
    for _ in range(n_scen):
        row = []
        for _ in range(n_modes):
            row.append(x0)
            x0 += width + pair_gap
        x0 += scen_gap - pair_gap
        out.append(row)
    return out


def plot_bars(summary: pd.DataFrame, platform: str, value: str, ylabel: str, title: str, subtitle: str,
              path: Path, policies: list[str], fmt: str = "{:,.0f}") -> Path:
    """Grouped bars: x = policy; within each policy one pair per scenario (active solid, pasr hatched + dashed)."""
    g = summary[summary["platform"] == platform]
    scenarios = [sc for sc in SCENARIO_ORDER if sc in set(g["scenario"])]
    modes = [m for m in MODE_SIM if m in set(g["mode"])]
    width = 0.115
    offsets = _bar_offsets(len(scenarios), len(modes), width, pair_gap=0.012, scen_gap=0.045)
    fig, ax = plt.subplots(figsize=(11, 5.6))
    _style(ax)
    with plt.rc_context({"hatch.linewidth": 1.1}):
        for gi, pol in enumerate(policies):
            for si, sc in enumerate(scenarios):
                color = SCENARIO_COLORS[sc]
                for mi, mode in enumerate(modes):
                    r = g[(g["policy"] == pol) & (g["scenario"] == sc) & (g["mode"] == mode)]
                    if r.empty:
                        continue
                    y = r[value].iloc[0]
                    x = gi + offsets[si][mi]
                    if mode == "active":
                        ax.bar(x, y, width, color=color, edgecolor=color, linewidth=1.2, zorder=3)
                    else:
                        ax.bar(x, y, width, facecolor="white", edgecolor=color, hatch="////", linewidth=1.2,
                               linestyle=(0, (3, 2)), zorder=3)
    ax.set_xticks(range(len(policies)))
    ax.set_xticklabels(policies, fontsize=10.5, color=INK)
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.55, len(policies) - 0.45)
    ax.set_ylabel(ylabel, fontsize=10, color=INK)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: fmt.format(v)))
    lo = g[g["policy"].isin(policies)][value].min()
    if lo < 0:
        ax.axhline(0, color=INK, linewidth=1, zorder=4)
    handles = [Patch(facecolor=SCENARIO_COLORS[sc], edgecolor=SCENARIO_COLORS[sc], label=sc) for sc in scenarios]
    handles += [Patch(facecolor="#9c9c9c", edgecolor="#9c9c9c", label="active DRAM in gaps (solid)"),
                Patch(facecolor="white", edgecolor="#7a7a7a", hatch="////", linestyle=(0, (3, 2)),
                      label="PASR in gaps (hatched, dashed outline)")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.01, 0.895), ncol=5, frameon=False,
               fontsize=8.5, labelcolor=INK_2, handlelength=1.6, columnspacing=1.4)
    _titles(fig, title, subtitle)
    fig.tight_layout(rect=(0, 0, 1, 0.85))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)
    return path


def plot_ranking(summary: pd.DataFrame, platform: str, subtitle: str, path: Path, policies: list[str]) -> Path:
    """Bump chart. One row per (mode, scenario); policies placed left to right by energy (rightmost = most energy),
    with each policy's nodes joined across rows so changes in order stand out."""
    g = summary[(summary["platform"] == platform) & summary["policy"].isin(policies)]
    rows = [(m, sc) for m in MODE_SIM for sc in SCENARIO_ORDER
            if not g[(g["mode"] == m) & (g["scenario"] == sc)].empty]
    ys, y = [], 0.0
    for k, (m, _) in enumerate(rows):
        if k and m != rows[k - 1][0]:
            y += 0.45                                 # extra space between the active and PASR blocks
        ys.append(y)
        y += 1.0
    n = len(policies)
    fig, ax = plt.subplots(figsize=(11, 0.72 * len(rows) + 2.2))
    ax.set_xlim(-2.05, n - 0.25)
    ax.set_ylim(ys[-1] + 0.75, -0.85)
    ax.axis("off")

    pos = {}                                          # (row index, policy) -> (x, y, energy)
    for k, (m, sc) in enumerate(rows):
        r = g[(g["mode"] == m) & (g["scenario"] == sc)].sort_values("energy_J")
        for rank, rr in enumerate(r.itertuples()):
            pos[(k, rr.policy)] = (rank, ys[k], rr.energy_J)
        e = r["energy_J"].to_numpy()
        for rank in range(len(e) - 1):                # effectively tied neighbours
            if (e[rank + 1] - e[rank]) / e[rank] * 100 < TIE_PCT:
                ax.text(rank + 0.5, ys[k], "≈", ha="center", va="center", fontsize=13, color=INK, zorder=4,
                        bbox=dict(boxstyle="round,pad=0.05", facecolor="white", edgecolor="none"))
        ax.annotate("", xy=(n - 0.45, ys[k]), xytext=(-0.35, ys[k]),
                    arrowprops=dict(arrowstyle="-|>", color="#cfcfcf", linewidth=1.0, mutation_scale=10), zorder=1)
        ax.text(-2.0, ys[k], m, ha="left", va="center", fontsize=10, color=INK)
        ax.text(-1.35, ys[k], sc, ha="left", va="center", fontsize=10, color=INK_2)

    for pol in policies:
        pts = [pos[(k, pol)] for k in range(len(rows)) if (k, pol) in pos]
        for mode in MODE_SIM:                         # lines only within a mode block: active -> PASR is no trend
            seg = [pos[(k, pol)] for k in range(len(rows)) if rows[k][0] == mode and (k, pol) in pos]
            ax.plot([p[0] for p in seg], [p[1] for p in seg], color=POLICY_COLORS[pol], linewidth=2.2,
                    alpha=0.85, zorder=2, solid_capstyle="round")
        ax.scatter([p[0] for p in pts], [p[1] for p in pts], s=90, color=POLICY_COLORS[pol], edgecolor="white",
                   linewidth=1.6, zorder=3)
        for x, yy, e in pts:                          # name left of the node, energy right: connectors stay clear
            ax.text(x - 0.075, yy, pol, ha="right", va="center", fontsize=9.5, color=INK, zorder=4,
                    bbox=dict(boxstyle="round,pad=0.1", facecolor="white", edgecolor="none", alpha=0.9))
            ax.text(x + 0.075, yy, f"{e:,.0f} J", ha="left", va="center", fontsize=7.5, color=INK_2, zorder=4,
                    bbox=dict(boxstyle="round,pad=0.08", facecolor="white", edgecolor="none", alpha=0.9))

    ax.text(0, -0.62, "least energy", ha="center", va="center", fontsize=8.5, color=INK_2)
    ax.text(n - 1, -0.62, "most energy", ha="center", va="center", fontsize=8.5, color=INK_2)
    ax.text(-2.0, -0.62, "DRAM mode", ha="left", va="center", fontsize=8.5, color=INK_2)
    ax.text(-1.35, -0.62, "energy scenario", ha="left", va="center", fontsize=8.5, color=INK_2)
    ax.text(-2.0, ys[-1] + 0.6, f"≈  neighbours within {TIE_PCT:g}% of each other (effectively tied)",
            ha="left", va="center", fontsize=8.5, color=INK_2)
    _titles(fig, f"Policy ranking by total energy: {PLATFORM_LABELS.get(platform, platform)}", subtitle)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)
    return path


def plot_ranking_paper(summary: pd.DataFrame, platform: str, mode: str, path: Path, policies: list[str]) -> Path:
    """Compact bump chart for the paper: one DRAM mode, one row per energy scenario, policies left to right from
    least to most energy, each policy's nodes joined across rows, "≈" between neighbours within TIE_PCT. No
    titles and no energy values; one column wide, vector PDF."""
    from analysis.codec_sweep import _paper_style
    _paper_style()
    g = summary[(summary["platform"] == platform) & (summary["mode"] == mode) & summary["policy"].isin(policies)]
    scen = [sc for sc in SCENARIO_ORDER if not g[g["scenario"] == sc].empty]
    n = len(policies)
    fig, ax = plt.subplots(figsize=(PAPER_COLUMN_IN, 0.42 * len(scen) + 0.36))
    x0 = -1.8                                          # scenario names live left of rank 0's label
    ax.set_xlim(x0 - 0.05, n - 0.38)
    ax.set_ylim(len(scen) - 0.62, -0.85)
    ax.axis("off")
    pos = {}
    for k, sc in enumerate(scen):
        r = g[g["scenario"] == sc].sort_values("energy_J")
        for rank, rr in enumerate(r.itertuples()):
            pos[(k, rr.policy)] = (rank, k)
        e = r["energy_J"].to_numpy()
        for rank in range(len(e) - 1):
            if (e[rank + 1] - e[rank]) / e[rank] * 100 < TIE_PCT:
                # in the gap between a node and the next policy's label, on the row
                ax.text(rank + 0.27, k, "≈", ha="center", va="center", fontsize=8.5, color=INK, zorder=4)
        ax.text(x0, k, SCENARIO_LABELS.get(sc, sc), ha="left", va="center", fontsize=7.5, color=INK)
    for pol in policies:
        pts = [pos[(k, pol)] for k in range(len(scen)) if (k, pol) in pos]
        ax.plot([p[0] for p in pts], [p[1] for p in pts], color=POLICY_COLORS[pol], lw=1.6, alpha=0.85, zorder=2,
                solid_capstyle="round")
        ax.scatter([p[0] for p in pts], [p[1] for p in pts], s=34, color=POLICY_COLORS[pol], edgecolor="white",
                   linewidth=1.0, zorder=3)
        for x, y in pts:
            ax.text(x - 0.09, y, pol, ha="right", va="center", fontsize=7, color=INK, zorder=4,
                    bbox=dict(boxstyle="round,pad=0.06", facecolor="white", edgecolor="none", alpha=0.9))
    ax.text(0, -0.62, "least energy", ha="center", va="center", fontsize=6.8, color=INK_2)
    ax.text(n - 1, -0.62, "most energy", ha="center", va="center", fontsize=6.8, color=INK_2)
    ax.annotate("", xy=(n - 1.65, -0.62), xytext=(0.65, -0.62),
                arrowprops=dict(arrowstyle="-|>", color=INK_2, lw=0.7, mutation_scale=7))
    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


def energy_components(row) -> dict[str, float]:
    """Split one run's total energy (J) into the waterfall components. They sum to energy_J exactly:
    energy = compute + mem + codec + leak + refill + gaps, with leak = (SRAM leak + DRAM active background
    + chip static) x compute time and mem = DRAM bytes + SRAM bytes."""
    sp_bytes = int(round(row["sp_mib"] * MEBI))
    prm = load_params(row["platform"], sp_bytes, row["scenario"])
    t_compute = (row["prefill_ms"] + row["decode_ms"]) / 1e3            # sum of chunk times = what e_leak used
    sram_leak = sram_leak_power(prm, sp_bytes) * t_compute
    sram_bytes = (row["sram_kv_gib_prefill"] + row["sram_kv_gib_decode"]) * 2**30
    sram_traffic = sram_bytes * prm.e_per_b_moved_SRAM if sram_bytes > 0 else 0.0
    return {
        "runtime_background": row["e_leak_mJ"] / 1e3 - sram_leak,
        "dram_traffic": row["e_mem_mJ"] / 1e3 - sram_traffic,
        "sram_traffic": sram_traffic,
        "sram_leakage": sram_leak,
        "codec": row["e_codec_mJ"] / 1e3,
        "compute": row["e_compute_mJ"] / 1e3,
        "gaps_refill": (row["gap_energy_mJ"] + row["e_refill_mJ"]) / 1e3,
    }


def build_waterfall(summary: pd.DataFrame) -> pd.DataFrame:
    """Policy minus B1, per component, for every (platform, scenario, mode) and every policy but B1."""
    keys = ["platform", "scenario", "mode"]
    rows = []
    for (platform, scenario, mode), g in summary.groupby(keys, sort=False):
        base = g[g["policy"] == BASELINE]
        if base.empty:
            continue
        b = base.iloc[0]
        cb = energy_components(b)
        for _, r in g[g["policy"] != BASELINE].iterrows():
            cr = energy_components(r)
            delta = {k: cr[k] - cb[k] for k in cb}
            total = r["energy_J"] - b["energy_J"]
            resid = total - sum(delta.values())
            if abs(resid) > 1e-6 * max(1.0, b["energy_J"]):
                raise RuntimeError(f"waterfall does not add up for {platform}/{scenario}/{mode}/{r['policy']}: "
                                   f"residual {resid} J")
            for order, (k, _) in enumerate(WATERFALL_STEPS):
                rows.append({"platform": platform, "policy": r["policy"], "scenario": scenario, "mode": mode,
                             "order": order, "component": k, "delta_J": delta[k],
                             "delta_pct_of_B1": delta[k] / b["energy_J"] * 100,
                             "B1_energy_J": b["energy_J"], "policy_energy_J": r["energy_J"],
                             "B1_compute_s": (b["prefill_ms"] + b["decode_ms"]) / 1e3,
                             "policy_compute_s": (r["prefill_ms"] + r["decode_ms"]) / 1e3})
    return pd.DataFrame(rows)


def plot_waterfall(wf: pd.DataFrame, platform: str, mode: str, subtitle: str, path: Path,
                   policy: str = WATERFALL_POLICY) -> Path:
    """One panel per scenario. Bars start at 0 (= B1) and step through each component's change; the last bar is the
    net change. Blue = saves energy, orange = costs energy. All panels share the y-axis (J)."""
    g = wf[(wf["platform"] == platform) & (wf["mode"] == mode) & (wf["policy"] == policy)]
    scenarios = [sc for sc in SCENARIO_ORDER if (g["scenario"] == sc).any()]
    # drop components that are ~0 in every panel (compute, usually)
    keep = [k for k, _ in PLOT_BARS]
    labels = dict(PLOT_BARS)
    fig, axes = plt.subplots(1, len(scenarios), figsize=(4.6 * len(scenarios) + 0.8, 6.0), sharey=True,
                             squeeze=False)
    lo, hi = 0.0, 0.0
    for ax, sc in zip(axes[0], scenarios):
        _style(ax)
        r = g[g["scenario"] == sc].set_index("component")
        r.loc["other"] = r.loc[list(OTHER_PARTS)].sum(numeric_only=True)
        r.loc["other", ["B1_energy_J", "policy_energy_J", "B1_compute_s", "policy_compute_s"]] = \
            r.loc[OTHER_PARTS[0], ["B1_energy_J", "policy_energy_J", "B1_compute_s", "policy_compute_s"]]
        level, x = 0.0, 0
        width = 0.62
        for k in keep:
            d = r.loc[k, "delta_J"]
            bottom, top = sorted((level, level + d))
            ax.bar(x, top - bottom, width, bottom=bottom, color=COLOR_SAVE if d < 0 else COLOR_COST, zorder=3)
            ax.plot([x + width / 2, x + 1 - width / 2], [level + d] * 2, color="#9c9c9c", linewidth=0.8, zorder=2)
            ax.annotate(f"{d:+,.0f}", xy=(x, top if d >= 0 else bottom), xytext=(0, 3 if d >= 0 else -3),
                        textcoords="offset points", ha="center", va="bottom" if d >= 0 else "top", fontsize=8.5,
                        color=INK)
            level += d
            lo, hi = min(lo, level, bottom), max(hi, level, top)
            x += 1
        net = r.loc[[k for k, _ in WATERFALL_STEPS], "delta_J"].sum()
        b1, pe = r["B1_energy_J"].iloc[0], r["policy_energy_J"].iloc[0]
        ax.bar(x, net, width, color=COLOR_NET, zorder=3)
        ax.annotate(f"{net:+,.0f} J\n({net / b1 * 100:+.1f}%)", xy=(x, min(net, 0)), xytext=(0, -3),
                    textcoords="offset points", ha="center", va="top", fontsize=8.5, color=INK, fontweight="bold")
        ax.axhline(0, color=INK, linewidth=1, zorder=4)
        ax.set_xticks(range(len(keep) + 1))
        ax.set_xticklabels([labels[k] for k in keep] + [f"Net\n{policy} vs B1"], fontsize=9, color=INK)
        ax.tick_params(axis="x", length=0)
        t_b1, t_p = r["B1_compute_s"].iloc[0], r["policy_compute_s"].iloc[0]
        ax.set_title(f"{sc}\nB1 {b1:,.0f} J -> {policy} {pe:,.0f} J;  compute time {t_b1:,.0f} -> {t_p:,.0f} s",
                     fontsize=9.5, color=INK, loc="left", pad=8)
    span = hi - lo
    axes[0, 0].set_ylim(lo - 0.16 * span, hi + 0.12 * span)
    axes[0, 0].set_ylabel(f"Energy change vs B1 (J)", fontsize=10, color=INK)
    axes[0, 0].yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:+,.0f}" if v else "0"))
    handles = [Patch(color=COLOR_SAVE, label="saves energy"), Patch(color=COLOR_COST, label="costs energy"),
               Patch(color=COLOR_NET, label="net change")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.01, 0.895), ncol=3, frameon=False, fontsize=8.5,
               labelcolor=INK_2)
    fig.text(0.01, 0.015, "* chip static + DRAM background power x compute time: what finishing sooner saves.   "
             "** SRAM traffic + KV codec + compute + tool gaps and refills, merged (each component is in "
             "results/energy/energy_waterfall.csv).", ha="left", va="bottom", fontsize=8, color=INK_2)
    label = PLATFORM_LABELS.get(platform, platform)
    _titles(fig, f"Where {policy}'s energy saving comes from, {mode} DRAM in gaps: {label}", subtitle)
    fig.tight_layout(rect=(0, 0.04, 1, 0.86))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)
    return path


###################################################################################
#   CLI
###################################################################################
def main(argv: list[str] | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    ap = argparse.ArgumentParser(description="Rerun B1, P and the ablations under every energy scenario and DRAM gap "
                                             "mode, write results/energy/ and plot to analysis/plots/.")
    ap.add_argument("--traces", nargs="+", metavar="CSV", help="trace CSVs, one per platform (default: traces/raw)")
    ap.add_argument("--platforms", nargs="+", metavar="NAME", help="only these platforms (cpu, igpu, 4060/rtx4060)")
    ap.add_argument("--sp-mib", type=float, default=DEFAULT_SP_MIB,
                    help=f"scratchpad size in MiB for P, P-M2, P-M3 (default {DEFAULT_SP_MIB:g})")
    ap.add_argument("--sw-codec", action="store_true", help="software codec (default: hardware codec)")
    ap.add_argument("--no-fused", action="store_true", help="no fused kernel: new KV is re-read (llama.cpp)")
    ap.add_argument("--chunk", type=int, default=DEFAULT_N_UBATCH, help="prefill micro-batch size c")
    ap.add_argument("--out-dir", default=str(OUT_DIR), help="CSV output folder (default results/energy)")
    ap.add_argument("--plot-dir", default=str(PLOT_DIR), help="plot folder (default analysis/plots)")
    ap.add_argument("--no-plots", action="store_true", help="write the CSVs only")
    ap.add_argument("--waterfall-mode", choices=list(MODE_SIM), default="active",
                    help="DRAM mode shown in the waterfall plots (default active)")
    ap.add_argument("--quiet", action="store_true", help="no per-run progress lines")
    a = ap.parse_args(argv)

    if a.sp_mib < 0:
        raise SystemExit("error: --sp-mib must be >= 0")
    traces = find_traces(a.traces)
    if a.platforms:
        wanted = [canonical_platform(p) for p in a.platforms]
        absent = [p for p in wanted if p not in traces]
        if absent:
            raise SystemExit(f"error: no trace for platform(s) {absent}. Traces cover {list(traces)}")
        traces = {p: traces[p] for p in traces if p in wanted}

    rows, detail = run_matrix(traces, POLICIES, SCENARIO_ORDER, list(MODE_SIM), sp_bytes=int(round(a.sp_mib * MEBI)),
                              sw_codec=a.sw_codec, fused_kernel=not a.no_fused, chunk=a.chunk, quiet=a.quiet)
    summary, ranking = annotate(pd.DataFrame(rows))
    out_dir = Path(a.out_dir)
    written = write_outputs(summary, ranking, detail, out_dir)
    waterfall = build_waterfall(summary)
    waterfall.to_csv(out_dir / WATERFALL_CSV, index=False)
    written.append(out_dir / WATERFALL_CSV)
    print(f"\nWrote {len(written)} CSVs to {out_dir} (plot from {out_dir / SUMMARY_CSV})")
    for r in ranking.itertuples(index=False):
        print(f"  {r.platform:<5} {r.mode:<6} {r.scenario:<13} {r.order_least_to_most}")

    if not a.no_plots:
        p0 = Path(a.plot_dir)
        codec = "SW codec" if a.sw_codec else "HW codec"
        kernel = "no fused kernel" if a.no_fused else "fused kernel"
        made = []
        for platform in traces:
            label = PLATFORM_LABELS.get(platform, platform)
            sub = (f"{a.sp_mib:g} MiB scratchpad, {codec}, {kernel}  |  sums over all tasks  |  "
                   f"e_pessimistic hurts the tier (cheap DRAM, leaky SRAM), e_optimistic helps it")
            made.append(plot_bars(summary, platform, "energy_J", "Total energy, all tasks (J)",
                                  f"Total energy by policy, energy scenario and DRAM mode: {label}", sub,
                                  p0 / f"energy_total_{platform}.png", POLICIES))
            made.append(plot_ranking(summary, platform, sub, p0 / f"energy_ranking_{platform}.png", POLICIES))
            made.append(plot_bars(summary, platform, "saved_vs_B1_pct", "Energy saved vs B1 (%)",
                                  f"Energy saved vs B1, same scenario and DRAM mode: {label}", sub,
                                  p0 / f"energy_saved_{platform}.png", [p for p in POLICIES if p != BASELINE],
                                  fmt="{:.0f}%"))
            made.append(plot_waterfall(waterfall, platform, a.waterfall_mode, sub,
                                       p0 / f"energy_waterfall_{platform}.png"))
        plat, mode = PAPER_RANKING
        if plat in traces:
            made.append(plot_ranking_paper(summary, plat, mode, p0 / f"energy_ranking_{plat}_{mode}.pdf", POLICIES))
        print(f"Wrote {len(made)} plots to {p0}")
    return summary, ranking


if __name__ == "__main__":
    main(sys.argv[1:])
