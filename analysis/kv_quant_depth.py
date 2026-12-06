"""How software and hardware KV quantization compare with no quantization as the context grows.

One figure per platform, two panels side by side:
    Decode   ms per generated token   (llama-bench tg64 run on top of n_depth cached tokens)
    Prefill  ms per prompt token      (llama-bench pp512 run on top of n_depth cached tokens)
x axis: context depth (tokens already in the KV cache). Three lines per panel:
    f16 KV (no quantization)   measured (solid line through the llama-bench points)
    q4_0 KV, software codec    measured (llama.cpp today: dequantize in software)
    q4_0 KV, hardware codec    calibrated model, dashed (M2, an in-path codec; nothing to measure it on)
    q4_0 KV, software codec    also the calibrated model, dashed, so measured and modeled can be compared
The end of each line is labelled with its change vs f16 at the deepest point: measured lines vs measured f16,
modeled lines vs modeled f16 (so each label compares like with like). Solid = measured, dashed = modeled.

Why time per token on the y axis: it is additive (weights + KV + codec), so the KV cost shows up as the slope
against depth and the codec's cost as the gap between lines. Tokens/s would bend those straight lines into
curves. Per token (not per test) keeps decode and prefill in the same unit.

The model line uses the same per-chunk math as model/platform_fit.py (the fitted constants in
model/platform_constants.csv, the llama.cpp re-read of the new tokens' KV kept). The f16 and software-codec model
values are printed next to the measurements as a check; only the codec differs between the three:
    f16:   no codec (KV bypasses it)
    q4 SW: codec time = ops / C_eff, added to compute (fitted to the q4_0 benchmarks)
    q4 HW: codec time = values / T_codec with T_codec = T_codec_tuner * BW_kv / (b_og * r), overlapped with the
           memory traffic (the simulator's hardware-codec rule). M2's fused kernel is NOT applied, so this isolates
           the codec itself.

Outputs (overwritten on every run):
    analysis/plots/kv_quant_depth_<platform>.png

Run from the repo root:  python analysis/kv_quant_depth.py
"""
import math
import sys
from pathlib import Path

import pandas as pd
import matplotlib
matplotlib.use("Agg")                     # file output only, no display needed
import matplotlib.pyplot as plt          # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from model.model import LLAMA_3B, KV_FORMATS, CODEC_RATIO, DEFAULT_N_UBATCH          # noqa: E402
from model.simulator import (load_params, m1_cost_chunk, m2_cost_chunk, base_cost_chunk, combine_time,  # noqa: E402
                             codec_bypassed, codec_throughput, CODEC_OP_KEYS)

RAW_DIR = REPO_ROOT / "bench" / "results" / "raw"
PLOT_DIR = REPO_ROOT / "analysis" / "plots"

# The depth sweeps each platform's constants were fitted on (sources column of model/platform_constants.csv).
BENCH_FILES = {
    "igpu": ["2026-10-27_vulkan-igpu_depth_kvf16.csv", "2026-10-27_vulkan-igpu_depth_kvq4.csv"],
    "4060": ["2026-10-27_vulkan-rtx4060_depth_kvf16.csv", "2026-10-27_vulkan-rtx4060_depth_kvq4.csv"],
    "cpu":  ["2026-12-03_cpu_decode-depth_kvf16.csv", "2026-12-03_cpu_decode-depth_kvq4.csv",
             "2026-12-03_cpu_prefill-depth_kvf16.csv", "2026-12-03_cpu_prefill-depth_kvq4.csv"],
}
PLATFORM_LABELS = {"cpu": "CPU (Core Ultra 9 185H)", "igpu": "iGPU (Arc, shared DDR5)", "4060": "RTX 4060 (GDDR6)"}

# (key, kv_type, sw_codec)
SERIES = [("f16", "f16", None), ("sw", "q4_0", True), ("hw", "q4_0", False)]
# What is drawn: (line key, model series key, measured?). "sw" and "sw_model" share the software-codec model series.
LINES = [("f16", "f16", True), ("sw", "sw", True), ("sw_model", "sw", False), ("hw", "hw", False)]
SERIES_LABELS = {"f16": "f16 KV (no quantization), measured", "sw": "q4_0 KV, software codec, measured",
                 "sw_model": "q4_0 KV, software codec, modeled", "hw": "q4_0 KV, hardware codec, modeled"}
SHORT_LABELS = {"f16": "f16", "sw": "q4 SW", "hw": "q4 HW", "sw_model": "q4 SW model", "hw_model": "q4 HW model"}
END_LABELS = {"f16": "f16", "sw": "q4 SW", "sw_model": "q4 SW model", "hw": "q4 HW model"}
# Same palette as the other analysis plots: baseline in neutral grey, software in Jack's orange, hardware in blue
INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"
COLORS = {"f16": "#595959", "sw": "#f47230", "sw_model": "#f47230", "hw": "#2370cd"}

DECODE = {"name": "Decode", "n_prompt": 0, "n_gen": 64, "unit": "ms per generated token", "test": "tg64"}
PREFILL = {"name": "Prefill", "n_prompt": 512, "n_gen": 0, "unit": "ms per prompt token", "test": "pp512"}
ZERO_OPS = dict.fromkeys(CODEC_OP_KEYS, 0.0)   # codec energy is irrelevant for time


###################################################################################
#   MODEL
###################################################################################
def pass_time(T: int, n: int, kv_type: str, sw_codec: bool | None, prm, platform: str, model=LLAMA_3B) -> float:
    """Seconds for one forward pass of n new tokens on T cached, all KV in DRAM, llama.cpp re-read kept.
    Same math as model.platform_fit.bench_pass_time, with a hardware-codec option added."""
    r = CODEC_RATIO[kv_type]
    fmt = KV_FORMATS[kv_type]
    kv_tok = model.kv_tok_bytes_f16 * r
    m1 = m1_cost_chunk(T, 0, n, 0, kv_tok, 1, None, prm.BW_kv, None, 0.0)
    t_codec, sw = 0.0, bool(sw_codec)
    if not codec_bypassed(r):
        T_codec = None if sw else codec_throughput(prm.T_codec_tuner, prm.BW_kv, model.b_og, r)
        m2 = m2_cost_chunk(m1.b_kv_rd_SRAM, m1.b_kv_rd_DRAM, m1.b_kv_wr_SRAM, m1.b_kv_wr_DRAM, r=r, g=fmt.g,
                           b_og=model.b_og, sw_codec=sw, C_eff=prm.C_eff, T_codec=T_codec, op_energy=ZERO_OPS,
                           E_overhead=0.0, platform=platform, n=n, T=T, kv_tok_bytes_f16=model.kv_tok_bytes_f16)
        t_codec = m2.t_de + m2.t_en
    bc = base_cost_chunk(model, T, n, prm.compute_rate, prm.attn_rate, 0.0)
    # f16 bypasses the codec; its combine rule is the software one, as in the calibration
    return combine_time(bc.t_wc, bc.t_attn, model.weights_bytes / prm.BW_DRAM, m1.t_DRAM, 0.0, t_codec,
                        True if sw_codec is None else sw, platform)


def run_time(n_prompt: int, n_gen: int, depth: int, kv_type: str, sw_codec: bool | None, prm, platform: str,
             n_ubatch: int = DEFAULT_N_UBATCH) -> float:
    """Seconds for one llama-bench test (depth fill untimed, pp in ubatch chunks, tg one pass per token)."""
    t, T = 0.0, depth
    for i in range(math.ceil(n_prompt / n_ubatch)):
        n = min(n_ubatch, n_prompt - i * n_ubatch)
        t += pass_time(T, n, kv_type, sw_codec, prm, platform)
        T += n
    for _ in range(n_gen):
        t += pass_time(T, 1, kv_type, sw_codec, prm, platform)
        T += 1
    return t


def model_ms_per_token(test: dict, depth: int, kv_type: str, sw_codec: bool | None, prm, platform: str) -> float:
    n_tok = test["n_prompt"] + test["n_gen"]
    return 1000 * run_time(test["n_prompt"], test["n_gen"], depth, kv_type, sw_codec, prm, platform) / n_tok


###################################################################################
#   MEASUREMENTS
###################################################################################
def load_measured(platform: str, raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """Rows: kv_type, test ('tg64'/'pp512'), depth, ms_per_tok, ms_sd (from llama-bench's tokens/s +- sd)."""
    frames = []
    for name in BENCH_FILES[platform]:
        path = raw_dir / name
        if not path.exists():
            raise FileNotFoundError(f"benchmark file missing: {path}")
        frames.append(pd.read_csv(path, encoding="utf-8-sig"))
    df = pd.concat(frames, ignore_index=True)
    df = df[df.type_k.isin(["f16", "q4_0"])]
    df = df.assign(test=df.apply(lambda r: f"pp{r.n_prompt}" if r.n_gen == 0 else f"tg{r.n_gen}", axis=1))
    df = df[df.test.isin([DECODE["test"], PREFILL["test"]])]
    if df.duplicated(["type_k", "test", "n_depth"]).any():
        raise ValueError(f"{platform}: duplicate benchmark rows for the same kv/test/depth")
    out = pd.DataFrame({"kv_type": df.type_k, "test": df.test, "depth": df.n_depth.astype(int),
                        "ms_per_tok": 1000 / df.avg_ts,
                        # sd of 1/x ~ sd_x / x^2 (first order)
                        "ms_sd": 1000 * df.stddev_ts / df.avg_ts ** 2})
    return out.sort_values(["kv_type", "test", "depth"]).reset_index(drop=True)


###################################################################################
#   PLOT
###################################################################################
def _style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK_2)
    ax.tick_params(colors=INK_2, labelsize=9, length=3)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _place_labels(ys: list[float], min_gap: float, lo: float, hi: float) -> list[float]:
    """End-of-line label positions: each as close to its line's end as possible, at least min_gap apart, kept
    inside [lo, hi], order preserved. Push up from below, then back down from the top if that ran past hi."""
    order = sorted(range(len(ys)), key=lambda i: ys[i])
    placed = [0.0] * len(ys)
    last = -math.inf
    for i in order:
        placed[i] = max(ys[i], last + min_gap, lo)
        last = placed[i]
    nxt = math.inf
    for i in reversed(order):
        placed[i] = min(placed[i], nxt - min_gap, hi)
        nxt = placed[i]
    return placed


def _file_list(names: list[str], per_line: int = 2) -> str:
    """Benchmark file names for the footnote, at most per_line per line so long lists don't run off the page."""
    lines = [", ".join(names[i:i + per_line]) for i in range(0, len(names), per_line)]
    return ",\n    ".join(lines)


def curves(platform: str, prm, depths: list[int]) -> dict[str, dict[str, list[float]]]:
    """test name -> series key -> model ms/token at each depth."""
    return {test["test"]: {key: [model_ms_per_token(test, d, kv, sw, prm, platform) for d in depths]
                           for key, kv, sw in SERIES}
            for test in (DECODE, PREFILL)}


def plot_platform(platform: str, measured: pd.DataFrame, prm, path: Path, max_depth: int | None = None) -> Path:
    max_depth = max_depth or int(measured.depth.max())
    depths = list(range(0, max_depth + 1, max(1, max_depth // 64)))
    if depths[-1] != max_depth:
        depths.append(max_depth)
    model = curves(platform, prm, depths)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.6))
    fig.subplots_adjust(left=0.06, right=0.865, top=0.74, bottom=0.22, wspace=0.58)
    for ax, test in zip(axes, (DECODE, PREFILL)):
        ends, rel = {}, {}
        mod = model[test["test"]]
        f16_model_end = mod["f16"][-1]
        meas = measured[(measured.test == test["test"]) & (measured.depth <= max_depth)]
        kv_of = {key: kv for key, kv, _ in SERIES}
        for key, series, is_measured in LINES:
            if is_measured:                      # solid line through the llama-bench points
                m = meas[meas.kv_type == kv_of[series]]
                ax.plot(m.depth, m.ms_per_tok, color=COLORS[key], linewidth=2, zorder=3)
                ax.errorbar(m.depth, m.ms_per_tok, yerr=m.ms_sd, fmt="o", markersize=7, color=COLORS[key],
                            markeredgecolor="white", markeredgewidth=1.5, elinewidth=1, capsize=0, zorder=4)
                ends[key] = float(m.ms_per_tok.iloc[-1])
            else:                                # calibrated model: dashed line
                y = mod[series]
                ax.plot(depths, y, color=COLORS[key], linewidth=2, linestyle="--", zorder=3)
                ends[key] = y[-1]
                rel[key] = y[-1] / f16_model_end - 1
        rel["sw"] = ends["sw"] / ends["f16"] - 1
        top = max(max(max(mod["sw"]), max(mod["hw"])), meas.ms_per_tok.max())
        ymax = top * 1.1
        ax.set_ylim(0, ymax)
        ax.set_xlim(-max_depth * 0.02, max_depth * 1.02)
        texts = {k: END_LABELS[k] if k == "f16" else f"{END_LABELS[k]} {100 * rel[k]:+.0f}%" for k in ends}
        keys = [k for k, _, _ in LINES]
        pos = _place_labels([ends[k] for k in keys], min_gap=ymax * 0.065, lo=ymax * 0.04, hi=ymax * 0.98)
        for key, yp in zip(keys, pos):
            ax.annotate(texts[key], xy=(max_depth, ends[key]), xytext=(max_depth * 1.06, yp),
                        textcoords="data", va="center", ha="left", fontsize=9, color=INK, annotation_clip=False,
                        arrowprops={"arrowstyle": "-", "color": COLORS[key], "linewidth": 0.8,
                                    "shrinkA": 0, "shrinkB": 2})
        ax.set_title(f"{test['name']} ({test['test']})", loc="left", fontsize=11, color=INK)
        ax.set_ylabel(test["unit"], fontsize=9.5, color=INK_2)
        ax.set_xlabel("Context depth (tokens already in the KV cache)", fontsize=9.5, color=INK_2)
        ax.set_xticks([d for d in sorted(measured.depth.unique()) if d <= max_depth])
        ax.set_xticklabels([f"{d // 1024}k" if d else "0" for d in ax.get_xticks().astype(int)])
        _style(ax)

    handles = [plt.Line2D([], [], color=COLORS[k], linewidth=2, linestyle="-" if is_m else "--",
                          marker="o" if is_m else None, markersize=6, markeredgecolor="white",
                          label=SERIES_LABELS[k]) for k, _, is_m in LINES]
    # column-major: measured on the first row, modeled on the second
    order = [0, 2, 1, 3]
    fig.legend(handles=[handles[i] for i in order], loc="upper left", bbox_to_anchor=(0.055, 0.935), ncol=2,
               frameon=False, fontsize=9.5, handlelength=2.4, columnspacing=2.5)
    fig.suptitle(f"{PLATFORM_LABELS.get(platform, platform)}: KV quantization vs none, as the context grows",
                 x=0.01, ha="left", fontsize=13.5, color=INK, y=0.985)
    fig.text(0.01, 0.085,
             "Solid lines and dots: measured llama-bench (Llama-3.2-3B Q4_K_M), mean ± sd. Files in "
             "bench/results/raw: " + _file_list(BENCH_FILES[platform]) + ".\n"
             "Dashed: calibrated model (model/platform_constants.csv). Software codec: fitted C_eff, added to compute. "
             "Hardware codec: throughput matched to KV bandwidth, overlapped with memory traffic, no fused kernel.\n"
             "End labels: change vs f16 at the deepest point (measured lines vs measured f16, modeled lines vs modeled "
             "f16). Lower is better.",
             ha="left", va="top", fontsize=7.8, color=INK_2)

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)
    return path


def main(platforms: list[str] | None = None, raw_dir: Path = RAW_DIR, plot_dir: Path = PLOT_DIR) -> list[Path]:
    out = []
    for platform in platforms or ["igpu", "4060", "cpu"]:
        try:
            measured = load_measured(platform, raw_dir)
        except (FileNotFoundError, ValueError) as e:
            sys.exit(f"error: {e}")
        prm = load_params(platform)
        # print measured vs model so the plot can be checked against numbers
        for test in (DECODE, PREFILL):
            for key, kv, sw in SERIES:
                cells = []
                for d in sorted(measured.depth.unique()):
                    mod = model_ms_per_token(test, int(d), kv, sw, prm, platform)
                    m = measured[(measured.kv_type == kv) & (measured.test == test["test"]) & (measured.depth == d)]
                    meas = f"{m.ms_per_tok.iloc[0]:.3f}" if len(m) and key != "hw" else "  -  "
                    cells.append(f"{int(d)}: {meas}/{mod:.3f}")
                print(f"{platform:4s} {test['test']:5s} {SHORT_LABELS[key]:5s} meas/model ms/tok  " + "  ".join(cells))
        path = plot_platform(platform, measured, prm, plot_dir / f"kv_quant_depth_{platform}.png")
        print(f"wrote {path}")
        out.append(path)
    return out


if __name__ == "__main__":
    main()
