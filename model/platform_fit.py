"""Fit per-platform simulator constants from the llama-bench CSVs and write model/platform_constants.csv.
constants.py reads that CSV to fill SIM_PLATFORM.

Run from the repo root with either:
    python -m model.platform_fit                 # default: every *_depth_*, *_threadsweep, *_prefill-depth_*,
                                                 # *_decode-depth_* CSV, plus the newest slot save/restore run
    python -m model.platform_fit <csv> [<csv> ...]

What is fitted, per platform (rows filtered to the thread count the depth sweeps used), in this order
(Project Tracker, "Fitting compute rates for platform fit"). Every fit simulates benchmark rows with the Trace
Simulator's per-chunk cost, including its step 5 combine rule (overlapped on the iGPU and RTX 4060, one after
another on the CPU: simulator.combine_time).
    BW_DRAM, BW_kv     B/s     1. Starting values from the f16 decode line (fit_decode_time, the same fit
                                  calibration.py uses): BW_DRAM = W / intercept, BW_kv = kv_tok_bytes_f16 / slope.
    compute_rate       FLOP/s  2. Weight-matmul rate, fitted jointly with attn_rate: pinned so the simulated f16
                                  pp<n> time at depth 0 (full per-chunk cost) equals the measurement.
    attn_rate          FLOP/s  2. Attention rate, one for every pass (prefill and decode) on all platforms: least
                                  squares (relative error) on f16 pp rows at depth > 0, step 1 bandwidths. Set to
                                  the search ceiling and flagged if attention time is never visible.
    BW_DRAM, BW_kv     B/s     3. Least squares (relative error) on f16 decode rows at all depths, compute_rate and
                                  attn_rate fixed, starting from step 1. Step 2 is not repeated (prefill barely
                                  depends on the bandwidths).
    C_eff              ops/s   4. Software-codec rate: least squares (relative error), everything above fixed, in
                                  the CAL setup (SW codec, no fused kernel, all KV in DRAM). CPU: q4_0 pp rows at
                                  depth > 0 with the per-query-row decode count (simulator.SW_CODEC_PER_ROW_PLATFORMS).
                                  iGPU and RTX 4060: q4_0 decode rows at all depths with the once-per-chunk count.
                                  If no positive codec time improves the fit, C_eff is written as inf (codec time 0)
                                  and flagged.
    Held-out checks       Never used in a fit: CPU q4_0 and q8_0 decode rows; iGPU and RTX 4060 q4_0 pp rows.
                          The mean error per platform and row group is printed at the end of a run.
    a_wr, BW_flash_wr     From a llama-server slot save/restore run (*_slot-saverestore_*.csv): least squares
    a_rd, BW_flash_rd     t = a + B/BW on the server-side save_ms / restore_ms against bytes written / read.
                          Rep 1 at every size is dropped as warm-up (cold first write). A negative intercept is
                          clamped to 0 and BW refitted through the origin. Measured on one platform, written for
                          all three (an approximation for the RTX 4060, whose restore would also copy into VRAM).
    E_SW_OVERHEAD  -      NOT fitted: it is an energy factor and the benchmarks hold timing only.
                          Written as a blank row; the value used is the literature estimate in
                          constants.py (E_SW_OVERHEAD_BY_PLATFORM).

Also writes results/platform_fit_check.csv: every benchmark row with measured vs simulated time,
so the fit quality (and what the model still misses at depth) is visible.
"""

import csv
import math
import sys
from datetime import date
from pathlib import Path

import pandas as pd

try:
    from model.model import LLAMA_3B, ModelConfig, KV_FORMATS, CODEC_RATIO, DEFAULT_N_UBATCH, attn_flops, fit_decode_time
    from model.calibration import (load_benchmarks, add_sec_per_tok, f16_decode_samples, RAW_DIR, RESULTS_DIR,
                                   platform_from_filename)
    from model.simulator import (m1_cost_chunk, m2_cost_chunk, base_cost_chunk, combine_time, CODEC_OP_KEYS,
                                 codec_bypassed, SW_CODEC_PER_ROW_PLATFORMS, SERIAL_COMBINE_PLATFORMS)
    from model.constants import PLATFORM_CONSTANTS_CSV
except ModuleNotFoundError:   # run as a plain script: model/ is on sys.path, not the repo root
    from model import LLAMA_3B, ModelConfig, KV_FORMATS, CODEC_RATIO, DEFAULT_N_UBATCH, attn_flops, fit_decode_time
    from calibration import (load_benchmarks, add_sec_per_tok, f16_decode_samples, RAW_DIR, RESULTS_DIR,
                             platform_from_filename)
    from simulator import (m1_cost_chunk, m2_cost_chunk, base_cost_chunk, combine_time, CODEC_OP_KEYS,
                           codec_bypassed, SW_CODEC_PER_ROW_PLATFORMS, SERIAL_COMBINE_PLATFORMS)
    from constants import PLATFORM_CONSTANTS_CSV


CHECK_CSV = RESULTS_DIR / "platform_fit_check.csv"
# The 2026-10-25 t6 run is superseded. prefill-depth / decode-depth are the 2026-12-03 CPU reruns; they sort
# after the October files, so their rows replace October rows with the same settings in the dedupe.
DEFAULT_PATTERNS = ("*_depth_*.csv", "*_threadsweep.csv", "*_prefill-depth_*.csv", "*_decode-depth_*.csv")
SLOT_PATTERN = "*_slot-saverestore_*.csv"                    # llama-server slot save/restore runs (flash)
SLOT_DROP_REPS = {1}                                         # warm-up rep (cold first write) left out of the fit
FLASH_PLATFORMS = ("cpu", "igpu", "4060")                    # flash constants are written for every platform
C_EFF_FIT_KV = "q4_0"                 # the M2 op counts are for symmetric q4
C_EFF_RANGE = (1e6, 1e16)             # ops/s search range (log scale)
ATTN_RATE_MAX_X = 1e3                 # attention-rate search ceiling, as a multiple of compute_rate
# Step 3 coordinate descent for (BW_DRAM, BW_kv): search window per coordinate (decades), grid points, stop tolerance
BW_WINDOW_DEC, BW_GRID, BW_TOL_DEC, BW_MAX_ITERS = 0.5, 60, 1e-6, 40
ZERO_OPS = dict.fromkeys(CODEC_OP_KEYS, 0.0)   # codec energy is irrelevant for time
CSV_FIELDS = ["platform", "name", "value", "unit", "method", "n_points", "fit_mean_abs_err_pct",
              "sources", "llama_build", "fitted_on"]


###################################################################################
#   SIMULATED BENCHMARK TIME (same chunk math as simulator.TraceSimulator._chunk)
###################################################################################
def bench_pass_time(T: int, n: int, kv_type: str, BW_DRAM: float, BW_kv: float, compute_rate: float,
                    attn_rate: float, C_eff: float | None, model: ModelConfig = LLAMA_3B,
                    sw_codec: bool = True, fused_kernel: bool = False, platform: str | None = None) -> float:
    """Seconds for one forward pass of n tokens on T cached, with no scratchpad (all KV in DRAM).
    KV traffic moves at BW_kv, weight traffic at BW_DRAM. Defaults are the calibration setup: llama.cpp is a
    software codec with no fused kernel. platform picks the combine rule (serial on the CPU) and the software
    codec's decode count (per query row on the CPU, see simulator.SW_CODEC_PER_ROW_PLATFORMS)."""
    fmt = KV_FORMATS[kv_type]
    r = CODEC_RATIO[kv_type]
    kv_tok = model.kv_tok_bytes_f16 * r
    reread = 0 if fused_kernel else 1
    m1 = m1_cost_chunk(T, 0, n, 0, kv_tok, reread, None, BW_kv, None, 0.0)
    t_dram_w = model.weights_bytes / BW_DRAM
    t_codec = 0.0
    if not codec_bypassed(r):           # r == 1: codec bypassed (M2 rule)
        m2 = m2_cost_chunk(m1.b_kv_rd_SRAM, m1.b_kv_rd_DRAM, m1.b_kv_wr_SRAM, m1.b_kv_wr_DRAM, r=r, g=fmt.g,
                           b_og=model.b_og, sw_codec=sw_codec, C_eff=C_eff, T_codec=None, op_energy=ZERO_OPS,
                           E_overhead=0.0, platform=platform, n=n, T=T, kv_tok_bytes_f16=model.kv_tok_bytes_f16)
        t_codec = m2.t_de + m2.t_en
    bc = base_cost_chunk(model, T, n, compute_rate, attn_rate, 0.0)
    return combine_time(bc.t_wc, bc.t_attn, t_dram_w, m1.t_DRAM, 0.0, t_codec, sw_codec, platform)


def bench_run_time(n_prompt: int, n_gen: int, n_depth: int, kv_type: str, BW_DRAM: float, BW_kv: float,
                   compute_rate: float, attn_rate: float, C_eff: float | None,
                   n_ubatch: int = DEFAULT_N_UBATCH, model: ModelConfig = LLAMA_3B,
                   platform: str | None = None) -> float:
    """Simulated seconds for one llama-bench test: the depth fill is untimed, then pp<n_prompt> runs in
    ubatch chunks and tg<n_gen> runs one pass per generated token."""
    t, T = 0.0, n_depth
    for i in range(math.ceil(n_prompt / n_ubatch)):
        n = min(n_ubatch, n_prompt - i * n_ubatch)
        t += bench_pass_time(T, n, kv_type, BW_DRAM, BW_kv, compute_rate, attn_rate, C_eff, model,
                             platform=platform)
        T += n
    for _ in range(n_gen):
        t += bench_pass_time(T, 1, kv_type, BW_DRAM, BW_kv, compute_rate, attn_rate, C_eff, model,
                             platform=platform)
        T += 1
    return t


def _sim_rows(df: pd.DataFrame, BW_DRAM: float, BW_kv: float, compute_rate: float, attn_rate: float,
              C_eff: float | None, model: ModelConfig = LLAMA_3B, platform: str | None = None) -> list[float]:
    return [bench_run_time(int(r.n_prompt), int(r.n_gen), int(r.n_depth), r.type_k, BW_DRAM, BW_kv, compute_rate,
                           attn_rate, C_eff, int(r.n_ubatch), model, platform)
            for r in df.itertuples(index=False)]


def _sq_cost(df: pd.DataFrame, sim: list[float]) -> float:
    return sum(e * e for e in _rel_errors(df, sim))


def _fit_log1d(cost, lo: float, hi: float, n_grid: int = 400) -> tuple[float, bool]:
    """Minimise cost(log10 x) on [lo, hi] (log10 bounds): grid, then golden-section refine.
    Returns (log10 x, hit_upper_bound)."""
    grid = [lo + (hi - lo) * i / n_grid for i in range(n_grid + 1)]
    costs = [cost(x) for x in grid]
    i = min(range(len(grid)), key=costs.__getitem__)
    if i == len(grid) - 1:
        return grid[i], True
    a, b = grid[max(i - 1, 0)], grid[i + 1]
    phi = (math.sqrt(5) - 1) / 2
    c, d = b - phi * (b - a), a + phi * (b - a)
    for _ in range(80):
        if cost(c) < cost(d):
            b, d = d, c
            c = b - phi * (b - a)
        else:
            a, c = c, d
            d = a + phi * (b - a)
    return (a + b) / 2, False


def _rel_errors(df: pd.DataFrame, sim: list[float]) -> list[float]:
    meas = (df["avg_ns"] / 1e9).tolist()
    return [s / m - 1 for s, m in zip(sim, meas)]


def _mean_abs_err(df: pd.DataFrame, sim: list[float]) -> float:
    e = _rel_errors(df, sim)
    return sum(map(abs, e)) / len(e) if e else float("nan")


###################################################################################
#   FITS (Project Tracker, "Fitting compute rates for platform fit")
#     1. BW_DRAM, BW_kv starting values      f16 decode line
#     2. compute_rate + attn_rate (joint)    compute_rate pins simulated f16 pp512 at depth 0 (full chunk cost);
#                                            attn_rate: least squares on f16 pp at depth > 0
#     3. BW_DRAM, BW_kv                      least squares on f16 tg at all depths (compute_rate, attn_rate fixed)
#     4. C_eff                               CPU: q4_0 pp at depth > 0 with the per-row decode count;
#                                            GPUs: q4_0 tg at all depths with the once-per-chunk count
###################################################################################
def _usable_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Same K and V format, known format, and the thread count the depth sweeps used (CPU threadsweep
    has 4-16 threads; the depth runs use 16)."""
    df = df[(df["type_k"] == df["type_v"]) & df["type_k"].isin(list(KV_FORMATS))]
    depth_rows = df[df["n_depth"] > 0]
    if not depth_rows.empty:
        df = df[df["n_threads"] == depth_rows["n_threads"].mode().iloc[0]]
    return df


def _is_pp(df: pd.DataFrame) -> pd.Series:
    return (df["n_prompt"] > 0) & (df["n_gen"] == 0)


def _is_tg(df: pd.DataFrame) -> pd.Series:
    return (df["n_prompt"] == 0) & (df["n_gen"] > 0)


def fit_bw_dram(df: pd.DataFrame, model: ModelConfig = LLAMA_3B) -> tuple[float, float]:
    """Step 1. (BW_DRAM, BW_kv) starting values from the f16 decode line: W / intercept, kv_tok_bytes_f16 / slope."""
    dec = add_sec_per_tok(df[_is_tg(df)])
    samples = f16_decode_samples(dec)
    if len(samples) < 2:
        raise ValueError("need f16 decode rows at 2 or more depths to fit BW_DRAM and BW_kv")
    _, _, BW_kv, BW_w_eff = fit_decode_time(samples, model.kv_tok_bytes_f16, model.weights_bytes)
    return BW_w_eff, BW_kv


def _pp0_rows(df: pd.DataFrame) -> pd.DataFrame:
    return df[_is_pp(df) & (df["n_depth"] == 0) & (df["type_k"] == "f16")]


def compute_rate_given_attn(pp0: pd.DataFrame, BW_DRAM: float, BW_kv: float, attn_rate: float,
                            model: ModelConfig = LLAMA_3B, platform: str | None = None) -> float:
    """compute_rate that makes the simulated f16 pp time at depth 0 (full per-chunk cost, step 5 combine) equal the
    measurement; mean over rows. Simulated time falls monotonically as compute_rate rises, so bisection on log10.
    Raises ValueError if attention plus memory time alone already exceed the measurement."""
    if pp0.empty:
        raise ValueError("need an f16 pp row at depth 0 to fit compute_rate")
    rates = []
    for r in pp0.itertuples(index=False):
        n, t_meas = int(r.n_prompt), r.avg_ns / 1e9
        sim = lambda cr: bench_run_time(n, 0, 0, "f16", BW_DRAM, BW_kv, cr, attn_rate, None, int(r.n_ubatch),
                                        model, platform)
        lo, hi = 6.0, 18.0                     # log10 FLOP/s
        if sim(10 ** hi) >= t_meas:
            raise ValueError("attn_rate too small: attention and memory time alone exceed the measured pp time")
        for _ in range(200):
            mid = (lo + hi) / 2
            if sim(10 ** mid) > t_meas:
                lo = mid
            else:
                hi = mid
        rates.append(10 ** ((lo + hi) / 2))
    return sum(rates) / len(rates)


def fit_compute_attn(df: pd.DataFrame, BW_DRAM: float, BW_kv: float, model: ModelConfig = LLAMA_3B,
                     platform: str | None = None) -> tuple[float, float, bool, float, pd.DataFrame]:
    """Step 2. Joint fit of (compute_rate, attn_rate): for each trial attn_rate, compute_rate is pinned by f16 pp
    at depth 0; attn_rate is searched on a log scale to fit f16 pp at depth > 0 (step 1 bandwidths).
    Returns (compute_rate, attn_rate, hit_ceiling, mean |rel err| over the fit rows, fit rows).
    No f16 pp rows at depth > 0, or attention never visible: attn_rate = search ceiling, flagged."""
    pp0 = _pp0_rows(df)
    rows = df[_is_pp(df) & (df["type_k"] == "f16") & (df["n_depth"] > 0)]
    lo = max(attn_flops(model, int(r.n_prompt), 0) / (r.avg_ns / 1e9) for r in pp0.itertuples(index=False)) * 1.001
    hi = compute_rate_given_attn(pp0, BW_DRAM, BW_kv, float("inf"), model, platform) * ATTN_RATE_MAX_X
    if rows.empty:
        cr = compute_rate_given_attn(pp0, BW_DRAM, BW_kv, hi, model, platform)
        return cr, hi, True, float("nan"), rows

    def cost(log_ar: float) -> float:
        ar = 10 ** log_ar
        try:
            cr = compute_rate_given_attn(pp0, BW_DRAM, BW_kv, ar, model, platform)
        except ValueError:                     # this attn_rate cannot reproduce depth 0 at any compute_rate
            return float("inf")
        return _sq_cost(rows, _sim_rows(rows, BW_DRAM, BW_kv, cr, ar, None, model, platform))

    log_ar, at_ceiling = _fit_log1d(cost, math.log10(lo), math.log10(hi))
    ar = 10 ** log_ar
    cr = compute_rate_given_attn(pp0, BW_DRAM, BW_kv, ar, model, platform)
    return cr, ar, at_ceiling, _mean_abs_err(rows, _sim_rows(rows, BW_DRAM, BW_kv, cr, ar, None, model,
                                                             platform)), rows


def fit_bandwidths(df: pd.DataFrame, BW_DRAM0: float, BW_kv0: float, compute_rate: float, attn_rate: float,
                   model: ModelConfig = LLAMA_3B, platform: str | None = None,
                   ) -> tuple[float, float, float, pd.DataFrame]:
    """Step 3. (BW_DRAM, BW_kv) by least squares (relative error) on f16 tg rows at all depths, compute_rate and
    attn_rate fixed, starting from the step 1 values. Coordinate descent in log10, each coordinate searched within
    +-BW_WINDOW_DEC decades of its current value, until neither moves by more than BW_TOL_DEC.
    Returns (BW_DRAM, BW_kv, mean |rel err|, fit rows)."""
    rows = df[_is_tg(df) & (df["type_k"] == "f16")]
    x = [math.log10(BW_DRAM0), math.log10(BW_kv0)]

    def cost(xd: float, xk: float) -> float:
        return _sq_cost(rows, _sim_rows(rows, 10 ** xd, 10 ** xk, compute_rate, attn_rate, None, model, platform))

    for _ in range(BW_MAX_ITERS):
        old = list(x)
        x[1], _ = _fit_log1d(lambda v: cost(x[0], v), x[1] - BW_WINDOW_DEC, x[1] + BW_WINDOW_DEC, BW_GRID)
        x[0], _ = _fit_log1d(lambda v: cost(v, x[1]), x[0] - BW_WINDOW_DEC, x[0] + BW_WINDOW_DEC, BW_GRID)
        if max(abs(a - b) for a, b in zip(x, old)) < BW_TOL_DEC:
            break
    bw_dram, bw_kv = 10 ** x[0], 10 ** x[1]
    return bw_dram, bw_kv, _mean_abs_err(rows, _sim_rows(rows, bw_dram, bw_kv, compute_rate, attn_rate, None,
                                                         model, platform)), rows


def c_eff_rows(df: pd.DataFrame, platform: str) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """Step 4 row choice: (fit rows, held-out rows, description). CPU (per-row software decode): q4_0 pp at
    depth > 0; GPUs: q4_0 tg at all depths. Falls back to the other phase if the preferred rows are missing."""
    q = df[df["type_k"] == C_EFF_FIT_KV]
    pp_depth, tg = q[_is_pp(q) & (q["n_depth"] > 0)], q[_is_tg(q)]
    if platform in SW_CODEC_PER_ROW_PLATFORMS:
        fit, desc = (pp_depth, f"{C_EFF_FIT_KV} pp at depth > 0, per-query-row decode count") if not pp_depth.empty \
            else (tg, f"{C_EFF_FIT_KV} decode (no {C_EFF_FIT_KV} prefill-at-depth rows found)")
    else:
        fit, desc = (tg, f"{C_EFF_FIT_KV} decode at all depths, once-per-chunk decode count") if not tg.empty \
            else (pp_depth, f"{C_EFF_FIT_KV} pp at depth > 0 (no {C_EFF_FIT_KV} decode rows found)")
    return fit, q.drop(index=fit.index), desc


def fit_c_eff(df_q: pd.DataFrame, BW_DRAM: float, BW_kv: float, compute_rate: float, attn_rate: float,
              model: ModelConfig = LLAMA_3B, platform: str | None = None) -> tuple[float | None, float]:
    """Step 4. Least squares on relative error over log10(C_eff), everything else fixed, calibration setup.
    Returns (C_eff, mean |error|). C_eff is None when the codec time never helps (best fit = zero codec time)."""
    sim = lambda C: _sim_rows(df_q, BW_DRAM, BW_kv, compute_rate, attn_rate, C, model, platform)
    no_codec = _sq_cost(df_q, sim(float("inf")))
    log_c, at_top = _fit_log1d(lambda x: _sq_cost(df_q, sim(10 ** x)), *(math.log10(v) for v in C_EFF_RANGE))
    C = 10 ** log_c
    if at_top or _sq_cost(df_q, sim(C)) >= no_codec * (1 - 1e-9):
        C = None
    return C, _mean_abs_err(df_q, sim(C if C else float("inf")))


###################################################################################
#   DRIVER
###################################################################################
def fit_platform(platform: str, df: pd.DataFrame, model: ModelConfig = LLAMA_3B) -> tuple[list[dict], list[dict]]:
    """Fit one platform (steps 1-4 above). Returns (constant rows, check rows)."""
    df = _usable_rows(df)
    build = ",".join(sorted(df["build_commit"].astype(str).unique())) if "build_commit" in df else ""
    srcs = lambda d: ";".join(sorted(d["source_file"].unique())) if not d.empty else ""

    BW_DRAM0, BW_kv0 = fit_bw_dram(df, model)                                                       # step 1
    compute_rate, ar, ar_ceiling, ar_err, ar_rows = fit_compute_attn(df, BW_DRAM0, BW_kv0, model, platform)  # 2
    BW_DRAM, BW_kv, bw_err, bw_rows = fit_bandwidths(df, BW_DRAM0, BW_kv0, compute_rate, ar, model, platform)  # 3
    c_fit, c_held, c_desc = c_eff_rows(df, platform)                                               # step 4
    if not c_fit.empty:
        C_eff, c_err = fit_c_eff(c_fit, BW_DRAM, BW_kv, compute_rate, ar, model, platform)
    else:
        C_eff, c_err = None, float("nan")
    c_capped = C_eff is None and not c_fit.empty
    if c_capped:                 # best fit wants zero (or negative) codec time: cap at 0 with an infinite rate
        C_eff = float("inf")
    C_sim = C_eff if C_eff else float("inf")

    def mae(d):
        return 100 * _mean_abs_err(d, _sim_rows(d, BW_DRAM, BW_kv, compute_rate, ar, C_sim, model, platform))

    f16_pp0 = _pp0_rows(df)
    held_err = f"; held-out {C_EFF_FIT_KV}/q8_0 rows mean |err| {mae(c_held):.1f}%" if not c_held.empty else ""
    combine = "serial (CPU)" if platform in SERIAL_COMBINE_PLATFORMS else "overlapped"
    today = date.today().isoformat()
    base = {"platform": platform, "llama_build": build, "fitted_on": today}
    bw_method = (f"least squares (relative error) on f16 decode rows at all depths, fitted with the other bandwidth, "
                 f"compute_rate and attn_rate fixed, {combine} combine; start from the f16 decode line ")
    consts = [
        {**base, "name": "BW_DRAM", "value": BW_DRAM, "unit": "B/s",
         "method": bw_method + f"(W / intercept = {BW_DRAM0 / 1e9:.2f} GB/s)",
         "n_points": len(bw_rows), "fit_mean_abs_err_pct": 100 * bw_err, "sources": srcs(bw_rows)},
        {**base, "name": "BW_kv", "value": BW_kv, "unit": "B/s",
         "method": bw_method + f"(kv_tok_bytes_f16 / slope = {BW_kv0 / 1e9:.2f} GB/s)",
         "n_points": len(bw_rows), "fit_mean_abs_err_pct": 100 * bw_err, "sources": srcs(bw_rows)},
        {**base, "name": "compute_rate", "value": compute_rate, "unit": "FLOP/s",
         "method": "weight-matmul rate, pinned so the simulated f16 pp time at depth 0 (full per-chunk cost, "
                   f"{combine} combine, starting bandwidths) equals the measurement (fitted jointly with attn_rate); "
                   "error uses the final bandwidths",
         "n_points": len(f16_pp0), "fit_mean_abs_err_pct": mae(f16_pp0), "sources": srcs(f16_pp0)},
        {**base, "name": "attn_rate", "value": ar, "unit": "FLOP/s",
         "method": ("attention rate for every pass: least squares (relative error) on f16 pp rows at depth > 0, "
                    "compute_rate pinned at depth 0, starting bandwidths"
                    + ("; no f16 pp rows at depth > 0 or attention never visible: set to the search ceiling "
                       f"{ATTN_RATE_MAX_X:g} x compute_rate (flagged)" if ar_ceiling else "")),
         "n_points": len(ar_rows), "fit_mean_abs_err_pct": 100 * ar_err, "sources": srcs(ar_rows)},
        {**base, "name": "C_eff", "value": C_eff if C_eff is not None else "", "unit": "ops/s",
         "method": (f"least squares (relative error) on {c_desc}; calibration setup (SW codec, no fused kernel), "
                    f"BW_DRAM, BW_kv, compute_rate and attn_rate fixed{held_err}"
                    if not c_capped and C_eff is not None else
                    f"capped: {c_desc} is not slower than the no-codec model (best fit wants zero or negative "
                    f"codec time), so C_eff = inf and SW codec time is 0 (flagged){held_err}"
                    if c_capped else f"not fitted: no {C_EFF_FIT_KV} rows"),
         "n_points": len(c_fit), "fit_mean_abs_err_pct": 100 * c_err if not c_fit.empty else float("nan"),
         "sources": srcs(c_fit)},
        {**base, "name": "E_SW_OVERHEAD", "value": "", "unit": "dimensionless",
         "method": "not fitted: energy factor; the llama-bench CSVs have timing only. Literature estimate "
                   "used instead: constants.py E_SW_OVERHEAD_BY_PLATFORM",
         "n_points": 0, "fit_mean_abs_err_pct": float("nan"), "sources": ""},
    ]

    c_fit_idx = set(c_fit.index)
    checks = []
    sim = _sim_rows(df, BW_DRAM, BW_kv, compute_rate, ar, C_sim, model, platform)
    for idx, r, s in zip(df.index, df.itertuples(index=False), sim):
        test = f"pp{r.n_prompt}" if r.n_prompt > 0 else f"tg{r.n_gen}"
        if r.type_k == "f16" and r.n_gen > 0:
            used = "BW_DRAM+BW_kv"
        elif r.type_k == "f16" and r.n_prompt > 0 and r.n_depth == 0:
            used = "compute_rate"
        elif r.type_k == "f16" and r.n_prompt > 0:
            used = "attn_rate"
        elif idx in c_fit_idx:
            used = "C_eff"
        else:
            used = "held-out"
        meas = r.avg_ns / 1e9
        checks.append({"platform": platform, "kv": r.type_k, "test": test, "depth": int(r.n_depth),
                       "measured_s": meas, "simulated_s": s, "signed_err_pct": 100 * (s / meas - 1),
                       "used_for": used, "source_file": r.source_file})
    return consts, checks


def print_group_errors(checks: pd.DataFrame) -> None:
    """Mean |error| per platform and row group (fit groups and held-out), benchmark rows only."""
    bench = checks[checks["used_for"].isin(["BW_DRAM+BW_kv", "compute_rate", "attn_rate", "C_eff", "held-out"])]
    if bench.empty:
        return
    print("\nMean |error| per platform and row group:")
    for (platform, used), g in bench.groupby(["platform", "used_for"], sort=False):
        print(f"  {platform:5s} {used:14s} {g['signed_err_pct'].abs().mean():6.1f}%  over {len(g)} rows")


def _line_fit(xs: list[float], ys: list[float], clamp_intercept: bool = True) -> tuple[float, float, bool]:
    """Least squares y = a + b*x. If clamp_intercept and a < 0, refit through the origin (a = 0).
    Returns (a, b, clamped)."""
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
    a = my - b * mx
    if clamp_intercept and a < 0:
        return 0.0, sum(x * y for x, y in zip(xs, ys)) / sum(x * x for x in xs), True
    return a, b, False


def fit_flash(path: str) -> tuple[list[dict], list[dict]]:
    """Flash save/restore constants from a slot save/restore CSV (columns target_tokens, kv_type, rep,
    n_written, save_ms, n_read, restore_ms). Returns (constant rows for every platform, check rows)."""
    df = pd.read_csv(path, encoding="utf-8-sig")
    measured_on = platform_from_filename(path)
    used = df[~df["rep"].isin(SLOT_DROP_REPS)]
    name = Path(path).name
    today = date.today().isoformat()
    consts, checks = [], []
    for kind, b_col, t_col, a_name, bw_name in (("save", "n_written", "save_ms", "a_wr", "BW_flash_wr"),
                                                ("restore", "n_read", "restore_ms", "a_rd", "BW_flash_rd")):
        xs, ys = used[b_col].astype(float).tolist(), (used[t_col] / 1e3).tolist()
        a, slope, clamped = _line_fit(xs, ys)
        bw = 1.0 / slope
        err = 100 * sum(abs((a + x * slope) / y - 1) for x, y in zip(xs, ys)) / len(xs)
        base = (f"{kind}: least squares t = a + B/BW on server-side {t_col} vs {b_col}, reps "
                f"{sorted(set(used['rep']))} (rep {sorted(SLOT_DROP_REPS)} dropped as warm-up)"
                + ("; negative intercept clamped to 0, BW refitted through the origin" if clamped else "")
                + f"; measured on {measured_on}")
        for p in FLASH_PLATFORMS:
            note = ("" if p == measured_on else
                    "; applied to 4060 as an approximation (its save and restore would also copy KV out of and into VRAM)" if p == "4060"
                    else f"; applied to {p} (same SSD and host DRAM path)")
            common = {"platform": p, "method": base + note, "n_points": len(xs), "fit_mean_abs_err_pct": err,
                      "sources": name, "llama_build": "", "fitted_on": today}
            consts.append({**common, "name": a_name, "value": a, "unit": "s"})
            consts.append({**common, "name": bw_name, "value": bw, "unit": "B/s"})
        for r in df.itertuples(index=False):
            meas = getattr(r, t_col) / 1e3
            sim = a + getattr(r, b_col) * slope
            checks.append({"platform": measured_on, "kv": r.kv_type, "test": f"slot_{kind}",
                           "depth": int(r.target_tokens), "measured_s": meas, "simulated_s": sim,
                           "signed_err_pct": 100 * (sim / meas - 1),
                           "used_for": f"{a_name}+{bw_name}" if r.rep not in SLOT_DROP_REPS else "held-out (rep 1)",
                           "source_file": name})
    return consts, checks


def is_slot_csv(path: str) -> bool:
    return "slot-saverestore" in Path(path).name


def fit_all(csv_paths: list[str], model: ModelConfig = LLAMA_3B) -> tuple[list[dict], pd.DataFrame]:
    """csv_paths may mix llama-bench CSVs and slot save/restore CSVs (recognised by name)."""
    bench = [p for p in csv_paths if not is_slot_csv(p)]
    slots = [p for p in csv_paths if is_slot_csv(p)]
    consts, checks = [], []
    if bench:
        for platform, df in load_benchmarks(bench).groupby("platform", sort=False):
            c, k = fit_platform(platform, df, model)
            consts += c
            checks += k
    if len(slots) > 1:
        raise ValueError(f"expected at most one slot save/restore CSV, got {[Path(p).name for p in slots]}")
    for path in slots:
        c, k = fit_flash(path)
        consts += c
        checks += k
    return consts, pd.DataFrame(checks)


def write_constants(consts: list[dict], path: Path = PLATFORM_CONSTANTS_CSV) -> None:
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        w.writeheader()
        for row in consts:
            out = dict(row)
            if isinstance(out["value"], float):
                out["value"] = repr(float(out["value"]))   # plain float, not np.float64(...)
            if isinstance(out["fit_mean_abs_err_pct"], float):
                v = out["fit_mean_abs_err_pct"]
                out["fit_mean_abs_err_pct"] = "" if math.isnan(v) else f"{v:.3f}"
            w.writerow(out)


def order_csvs(paths: list[str]) -> list[str]:
    """Order for the dedupe (later files win): threadsweeps first, so a depth sweep's own depth-0 row
    replaces the threadsweep row with the same settings (matches calibration.py, which reads depth
    sweeps only); then sorted, so a *_rerun file comes after its original."""
    return sorted(paths, key=lambda p: ("threadsweep" not in Path(p).name, Path(p).name))


def default_csvs() -> list[str]:
    """Every depth sweep and threadsweep, plus the newest slot save/restore run (by file name)."""
    bench = order_csvs([str(p) for pat in DEFAULT_PATTERNS for p in RAW_DIR.glob(pat)])
    slots = sorted(str(p) for p in RAW_DIR.glob(SLOT_PATTERN))
    return bench + slots[-1:]


if __name__ == "__main__":
    csv_files = (order_csvs([p for p in sys.argv[1:] if not is_slot_csv(p)]) + [p for p in sys.argv[1:] if is_slot_csv(p)]
                 if sys.argv[1:] else default_csvs())
    print("Input files:", *(Path(f).name for f in csv_files), sep="\n  ")
    consts, checks = fit_all(csv_files)
    write_constants(consts)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    checks.round({"measured_s": 6, "simulated_s": 6, "signed_err_pct": 3}).to_csv(CHECK_CSV, index=False)
    print(f"\nWrote {PLATFORM_CONSTANTS_CSV} and {CHECK_CSV}\n")
    for c in consts:
        v = f"{c['value']:.4g}" if isinstance(c["value"], float) else "(blank)"
        err = c["fit_mean_abs_err_pct"]
        err = f"   mean |err| {err:.1f}% over {c['n_points']} pts" if isinstance(err, float) and not math.isnan(err) else ""
        print(f"  {c['platform']:5s} {c['name']:14s} {v:>12s} {c['unit']}{err}")
    print_group_errors(checks)
