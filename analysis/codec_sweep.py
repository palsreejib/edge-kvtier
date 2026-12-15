"""Codec-ratio sweep: DRAM KV traffic saved and energy saved by P vs B1 as the KV codec ratio r changes.

r comes from a bit width: g = 32 values per block, b bits per value, one 2-byte f16 scale per block (llama.cpp
block layout), so r = (b/8 * 32 + 2) / (2 * 32). The sweep covers b = 2, 3, 4, 5, 6, 8 (r = 0.156 ... 0.531) and
f16 (r = 1, codec bypassed). q4_0, our design point, is b = 4 (r = 0.281). Every run replays the same trace; only
P's KV format changes. B1 always keeps f16 KV in DRAM, so it is the same for every r.

    KV bytes saved  = DRAM KV GiB of B1 - DRAM KV GiB of P (prefill + decode + reload, whole trace)
    energy saved    = (E_B1 - E_P) / E_B1 * 100, whole trace including tool gaps

Settings (defaults match run_all.py): SP = 64 MiB, hardware codec, fused kernel, nominal energy, awake gap mode,
M3 with the EWMA predictor. At r = 1 the remaining savings come from M1 and M3 alone.

Run from the repo root:
    python analysis/codec_sweep.py
    python analysis/codec_sweep.py --mode pasr --scenario e_pessimistic --sp-mib 32

Outputs:
    results/codec_sweep/codec_sweep.csv              one row per (platform, r)
    analysis/plots/codec_sweep.pdf / .png             one panel per platform
    analysis/plots/codec_sweep_4060.pdf / .png        RTX 4060 only, single-column size (SINGLE_PLATFORM)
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
from matplotlib.lines import Line2D                                 # noqa: E402
from matplotlib.ticker import MaxNLocator                           # noqa: E402

from model.model import KV_FORMATS, CODEC_RATIO, KVFormat, MEBI    # noqa: E402
from model.simulator import TraceSimulator, make_policy, SCENARIOS  # noqa: E402
from analysis.run_all import MODES, find_traces                     # noqa: E402

OUT_DIR = REPO_ROOT / "results" / "codec_sweep"
PLOT_DIR = REPO_ROOT / "analysis" / "plots"
CSV_NAME = "codec_sweep.csv"
BITS = (2, 3, 4, 5, 6, 8)                    # quantized bit widths; f16 (r = 1) is added on top
GROUP, SCALE_BYTES = 32, 2.0                 # llama.cpp block: 32 values, one f16 scale
DESIGN_BITS = 4                              # q4_0, the format P uses elsewhere
DEFAULT_SP_MIB = 64.0
PLATFORM_LABELS = {"cpu": "CPU", "igpu": "iGPU", "4060": "RTX 4060"}
PLATFORM_ORDER = ("cpu", "igpu", "4060")
SINGLE_PLATFORM = "4060"                     # platform of the single-column figure
# Axis headroom: both axes start at 0. The energy axis gets more headroom so the red line sits below the blue one
# instead of on top of it (each line would otherwise be scaled to its own maximum and the markers would collide).
HEAD_BYTES, HEAD_ENERGY = 1.12, 1.55
BLUE, RED, INK, INK_2, GRID = "#1f77b4", "#d62728", "#1a1a1a", "#555555", "#e3e3e3"
LW, MS = 1.4, 4.5
XLABEL = "Codec ratio $r$ (KV bytes / f16 bytes)"


###################################################################################
#   FORMATS
###################################################################################
def format_name(bits: int) -> str:
    return "q4_0" if bits == 4 else f"q{bits}_g{GROUP}"


def register_formats() -> list[tuple[str, int]]:
    """Add the swept block formats to the model's format tables (q4_0 already exists). Returns
    [(format name, bits)] in ascending r, ending with f16."""
    out = []
    for b in BITS:
        name = format_name(b)
        if name not in KV_FORMATS:
            KV_FORMATS[name] = KVFormat(name, g=GROUP, b_q=b / 8, b_meta=SCALE_BYTES)
            CODEC_RATIO[name] = KV_FORMATS[name].codec_ratio()
        out.append((name, b))
    out.append(("f16", 16))
    return out


###################################################################################
#   RUNS
###################################################################################
def kv_dram_gib(tasks: pd.DataFrame) -> float:
    return float(tasks[["dram_kv_gib_prefill", "dram_kv_gib_decode", "dram_kv_gib_reload"]].sum().sum())


def run_policy(name: str, trace: pd.DataFrame, kv_format: str, sp_bytes: int, scenario: str, mode: str):
    t = trace.copy()
    t["kv_type"] = kv_format
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        pol = make_policy(name, sp_bytes=sp_bytes, sw_codec=False, fused_kernel=True)
        _, tasks = TraceSimulator(pol, scenario=scenario, overrides={"gap_dram_mode": MODES[mode]}).run(t)
    return tasks


def sweep(traces: dict, sp_bytes: int, scenario: str, mode: str) -> pd.DataFrame:
    formats = register_formats()
    rows = []
    for platform, (path, trace) in traces.items():
        b1 = run_policy("B1", trace, "f16", sp_bytes, scenario, mode)
        e_b1, kv_b1 = b1["energy_mJ"].sum() / 1e3, kv_dram_gib(b1)
        for name, bits in formats:
            p = run_policy("P", trace, name, sp_bytes, scenario, mode)
            e_p, kv_p = p["energy_mJ"].sum() / 1e3, kv_dram_gib(p)
            rows.append({"platform": platform, "trace": Path(path).stem, "kv_format": name, "bits": bits,
                         "r": CODEC_RATIO[name], "B1_kv_dram_GiB": kv_b1, "P_kv_dram_GiB": kv_p,
                         "kv_saved_GiB": kv_b1 - kv_p, "B1_energy_J": e_b1, "P_energy_J": e_p,
                         "energy_saved_pct": (e_b1 - e_p) / e_b1 * 100,
                         "sp_mib": sp_bytes / MEBI, "scenario": scenario, "mode": mode,
                         "codec": "hardware", "fused_kernel": True})
    return pd.DataFrame(rows)


###################################################################################
#   PLOT
###################################################################################
def _paper_style():
    plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
                         "legend.fontsize": 7.5, "pdf.fonttype": 42, "ps.fonttype": 42,
                         "axes.linewidth": 0.8, "xtick.major.width": 0.8, "ytick.major.width": 0.8})


def _top(v: float, head: float) -> float:
    return v * head if v > 0 else 1.0


def draw_panel(ax, d: pd.DataFrame, title: str | None, left_label: bool, right_label: bool,
               xlabel: bool = True):
    """Blue: KV GiB saved (left axis). Red: energy saved % (right axis). Dotted line at q4_0."""
    d = d.sort_values("r")
    ax2 = ax.twinx()
    ax.plot(d["r"], d["kv_saved_GiB"], color=BLUE, marker="o", ms=MS, lw=LW, zorder=3, clip_on=False)
    ax2.plot(d["r"], d["energy_saved_pct"], color=RED, marker="s", ms=MS - 0.5, lw=LW, zorder=3, clip_on=False)
    r_design = CODEC_RATIO[format_name(DESIGN_BITS)]
    ax.axvline(r_design, color=INK_2, lw=0.8, ls=(0, (2, 2)), zorder=1)
    ax.text(r_design + 0.015, 0.03, "q4_0", transform=ax.get_xaxis_transform(), fontsize=7, color=INK_2,
            ha="left", va="bottom")
    lo_b = min(0.0, d["kv_saved_GiB"].min() * 1.18)
    lo_e = min(0.0, d["energy_saved_pct"].min() * 1.18)
    top_b, top_e = _top(d["kv_saved_GiB"].max(), HEAD_BYTES), _top(d["energy_saved_pct"].max(), HEAD_ENERGY)
    ax.set_ylim(lo_b, top_b)
    ax2.set_ylim(lo_e, top_e)
    ax2.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
    ax.set_xlim(0.1, 1.04)
    ax.set_xticks([0.2, 0.4, 0.6, 0.8, 1.0])
    if xlabel:
        ax.set_xlabel(XLABEL)
    if left_label:
        ax.set_ylabel("DRAM KV traffic saved (GiB)", color=BLUE)
    if right_label:
        ax2.set_ylabel("Energy saved vs. B1 (%)", color=RED)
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
        ax.set_title(title, fontsize=8.5, color=INK, pad=4)
    return ax2


def _legend_handles():
    return [Line2D([], [], color=BLUE, marker="o", ms=MS, lw=LW, label="DRAM KV traffic saved"),
            Line2D([], [], color=RED, marker="s", ms=MS - 0.5, lw=LW, label="Energy saved vs. B1")]


def plot_all(df: pd.DataFrame, path: Path):
    _paper_style()
    present = list(dict.fromkeys(df["platform"]))
    platforms = [p for p in PLATFORM_ORDER if p in present] + [p for p in present if p not in PLATFORM_ORDER]
    fig, axes = plt.subplots(1, len(platforms), figsize=(7.0, 2.35))
    axes = [axes] if len(platforms) == 1 else list(axes)
    for i, (ax, p) in enumerate(zip(axes, platforms)):
        draw_panel(ax, df[df.platform == p], PLATFORM_LABELS.get(p, p), left_label=(i == 0),
                   right_label=(i == len(platforms) - 1), xlabel=False)
    fig.legend(handles=_legend_handles(), loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0.07, 1, 0.9), w_pad=1.6)
    fig.supxlabel(XLABEL, fontsize=8, y=0.03)
    for ext in ("pdf", "png"):
        fig.savefig(path.with_suffix(f".{ext}"), dpi=300)
    plt.close(fig)


def plot_one(df: pd.DataFrame, platform: str, path: Path):
    _paper_style()
    fig, ax = plt.subplots(figsize=(3.4, 2.35))
    draw_panel(ax, df[df.platform == platform], None, left_label=True, right_label=True)
    ax.legend(handles=_legend_handles(), loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False,
              handlelength=1.8, columnspacing=1.0)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(path.with_suffix(f".{ext}"), dpi=300)
    plt.close(fig)


###################################################################################
#   MAIN
###################################################################################
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Sweep the KV codec ratio: DRAM KV GiB saved and energy saved, P vs B1.")
    ap.add_argument("--traces", nargs="+", metavar="CSV", help="traces (default: every CSV in traces/raw)")
    ap.add_argument("--sp-mib", type=float, default=DEFAULT_SP_MIB, help="scratchpad size in MiB (default 64)")
    ap.add_argument("--scenario", default="e_nominal", choices=list(SCENARIOS), help="energy scenario")
    ap.add_argument("--mode", default="awake", choices=list(MODES), help="DRAM gap mode (default awake)")
    ap.add_argument("--out-dir", default=str(OUT_DIR))
    ap.add_argument("--plot-dir", default=str(PLOT_DIR))
    a = ap.parse_args(argv)

    df = sweep(find_traces(a.traces), int(round(a.sp_mib * MEBI)), a.scenario, a.mode)
    out, plots = Path(a.out_dir), Path(a.plot_dir)
    out.mkdir(parents=True, exist_ok=True)
    plots.mkdir(parents=True, exist_ok=True)
    df.round(6).to_csv(out / CSV_NAME, index=False)
    plot_all(df, plots / "codec_sweep")
    single = SINGLE_PLATFORM in set(df["platform"])
    if single:
        plot_one(df, SINGLE_PLATFORM, plots / f"codec_sweep_{SINGLE_PLATFORM}")
    print(f"Wrote {out / CSV_NAME} and codec_sweep[.pdf/.png]"
          f"{f', codec_sweep_{SINGLE_PLATFORM}[.pdf/.png]' if single else ''} in {plots}\n")
    print(df[["platform", "kv_format", "bits", "r", "kv_saved_GiB", "energy_saved_pct"]].round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
