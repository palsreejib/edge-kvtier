"""Fit per-platform simulator constants from the llama-bench CSVs and write model/platform_constants.csv.
constants.py reads that CSV to fill SIM_PLATFORM.

Run from the repo root with either:
    python -m model.platform_fit                 # default: every *_depth_* and *_threadsweep CSV
    python -m model.platform_fit <csv> [<csv> ...]

What is fitted, per platform (rows filtered to the thread count the depth sweeps used):
    BW_DRAM       B/s     Effective weight bandwidth W / intercept of the f16 decode line
                          (fit_decode_time, the same fit calibration.py uses).
    compute_rate  FLOP/s  Weight-matmul rate. Pinned by f16 pp<n> at depth 0 (compute-bound):
                          F_w / compute_rate + F_attn / attn_rate = measured seconds.
    attn_rate     FLOP/s  Attention rate (t_compute = F_w / compute_rate + F_attn / attn_rate). One rate for
                          prefill and decode, fitted jointly with compute_rate: least squares on the relative
                          error of every f16 row (pp and tg at every depth), BW_DRAM fixed. If attention time
                          is never visible (hidden behind DRAM), it is set to the search ceiling and flagged.
    C_eff         ops/s   Software-codec rate. Least squares on the relative error of q4_0 decode
                          (tg runs at every depth), with the simulator's own chunk math: CAL setup
                          (SW codec, no fused kernel, all KV in DRAM), BW_DRAM, compute_rate, attn_rate as above.
                          q8_0 rows (CPU only) are kept as a held-out check.
                          If no positive codec time improves the fit (CPU: quantized KV decode is not slower than
                          the no-codec model), C_eff is written as inf: codec time capped at 0, never negative.
    a_wr, BW_flash_wr     From a llama-server slot save/restore run (*_slot-saverestore_*.csv): least squares
    a_rd, BW_flash_rd     t = a + B/BW on the server-side save_ms / restore_ms against bytes written / read.
                          Rep 1 at every size is dropped as warm-up (cold first write). A negative intercept is
                          clamped to 0 and BW refitted through the origin. Measured on one platform, written for
                          all three (an approximation for the RTX 4060, whose restore would also copy into VRAM).
    E_SW_OVERHEAD  -      NOT fitted: it is an energy factor and the benchmarks hold timing only.
                          Written as a blank row; the value used is the literature estimate in
                          constants.py (E_SW_OVERHEAD_BY_PLATFORM).

Also writes results/platform_fit_check.csv: every benchmark row with measured vs simulated time,
so the fit quality (and what the single-BW_DRAM model misses at depth) is visible.
"""

import csv
import math
import sys
from datetime import date
from pathlib import Path

import pandas as pd

try:
    from model.model import LLAMA_3B, ModelConfig, KV_FORMATS, CODEC_RATIO, DEFAULT_N_UBATCH, weight_flops, attn_flops, fit_decode_time
    from model.calibration import (load_benchmarks, add_sec_per_tok, f16_decode_samples, RAW_DIR, RESULTS_DIR,
                                   platform_from_filename)
    from model.simulator import (m1_cost_chunk, m2_cost_chunk, base_cost_chunk, combine_time, CODEC_OP_KEYS,
                                 codec_bypassed)
    from model.constants import PLATFORM_CONSTANTS_CSV
except ModuleNotFoundError:   # run as a plain script: model/ is on sys.path, not the repo root
    from model import LLAMA_3B, ModelConfig, KV_FORMATS, CODEC_RATIO, DEFAULT_N_UBATCH, weight_flops, attn_flops, fit_decode_time
    from calibration import (load_benchmarks, add_sec_per_tok, f16_decode_samples, RAW_DIR, RESULTS_DIR,
                             platform_from_filename)
    from simulator import (m1_cost_chunk, m2_cost_chunk, base_cost_chunk, combine_time, CODEC_OP_KEYS,
                           codec_bypassed)
    from constants import PLATFORM_CONSTANTS_CSV


CHECK_CSV = RESULTS_DIR / "platform_fit_check.csv"
DEFAULT_PATTERNS = ("*_depth_*.csv", "*_threadsweep.csv")   # the 2026-10-25 t6 run is superseded
SLOT_PATTERN = "*_slot-saverestore_*.csv"                    # llama-server slot save/restore runs (flash)
SLOT_DROP_REPS = {1}                                         # warm-up rep (cold first write) left out of the fit
FLASH_PLATFORMS = ("cpu", "igpu", "4060")                    # flash constants are written for every platform
C_EFF_FIT_KV = "q4_0"                 # the M2 op counts are for symmetric q4
C_EFF_RANGE = (1e6, 1e16)             # ops/s search range (log scale)
ATTN_RATE_MAX_X = 1e3                 # attn_rate search ceiling, as a multiple of compute_rate
ZERO_OPS = dict.fromkeys(CODEC_OP_KEYS, 0.0)   # codec energy is irrelevant for time
CSV_FIELDS = ["platform", "name", "value", "unit", "method", "n_points", "fit_mean_abs_err_pct",
              "sources", "llama_build", "fitted_on"]


###################################################################################
#   SIMULATED BENCHMARK TIME (same chunk math as simulator.TraceSimulator._chunk)
###################################################################################
def bench_pass_time(T: int, n: int, kv_type: str, BW_DRAM: float, compute_rate: float, attn_rate: float,
                    C_eff: float | None, model: ModelConfig = LLAMA_3B, sw_codec: bool = True,
                    fused_kernel: bool = False) -> float:
    """Seconds for one forward pass of n tokens on T cached, with no scratchpad (all KV in DRAM).
    Defaults are the calibration setup: llama.cpp is a software codec with no fused kernel."""
    fmt = KV_FORMATS[kv_type]
    r = CODEC_RATIO[kv_type]
    kv_tok = model.kv_tok_bytes_f16 * r
    reread = 0 if fused_kernel else 1
    m1 = m1_cost_chunk(T, 0, n, 0, kv_tok, reread, None, BW_DRAM, None, 0.0)
    t_dram = m1.t_DRAM + model.weights_bytes / BW_DRAM
    t_codec = 0.0
    if not codec_bypassed(r):           # r == 1: codec bypassed (M2 rule)
        m2 = m2_cost_chunk(m1.b_kv_rd_SRAM, m1.b_kv_rd_DRAM, m1.b_kv_wr_SRAM, m1.b_kv_wr_DRAM, r=r, g=fmt.g,
                           b_og=model.b_og, sw_codec=sw_codec, C_eff=C_eff, T_codec=None, op_energy=ZERO_OPS,
                           E_overhead=0.0)
        t_codec = m2.t_de + m2.t_en
    _, t_comp, _ = base_cost_chunk(model, T, n, compute_rate, attn_rate, 0.0)
    return combine_time(t_comp, t_dram, 0.0, t_codec, sw_codec)


def bench_run_time(n_prompt: int, n_gen: int, n_depth: int, kv_type: str, BW_DRAM: float, compute_rate: float,
                   attn_rate: float, C_eff: float | None, n_ubatch: int = DEFAULT_N_UBATCH,
                   model: ModelConfig = LLAMA_3B) -> float:
    """Simulated seconds for one llama-bench test: the depth fill is untimed, then pp<n_prompt> runs in
    ubatch chunks and tg<n_gen> runs one pass per generated token."""
    t, T = 0.0, n_depth
    for i in range(math.ceil(n_prompt / n_ubatch)):
        n = min(n_ubatch, n_prompt - i * n_ubatch)
        t += bench_pass_time(T, n, kv_type, BW_DRAM, compute_rate, attn_rate, C_eff, model)
        T += n
    for _ in range(n_gen):
        t += bench_pass_time(T, 1, kv_type, BW_DRAM, compute_rate, attn_rate, C_eff, model)
        T += 1
    return t


def _sim_rows(df: pd.DataFrame, BW_DRAM: float, compute_rate: float, attn_rate: float, C_eff: float | None,
              model: ModelConfig = LLAMA_3B) -> list[float]:
    return [bench_run_time(int(r.n_prompt), int(r.n_gen), int(r.n_depth), r.type_k, BW_DRAM, compute_rate,
                           attn_rate, C_eff, int(r.n_ubatch), model) for r in df.itertuples(index=False)]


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


###################################################################################
#   FITS
###################################################################################
def _usable_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Same K and V format, known format, and the thread count the depth sweeps used (CPU threadsweep
    has 4-16 threads; the depth runs use 16)."""
    df = df[(df["type_k"] == df["type_v"]) & df["type_k"].isin(list(KV_FORMATS))]
    depth_rows = df[df["n_depth"] > 0]
    if not depth_rows.empty:
        df = df[df["n_threads"] == depth_rows["n_threads"].mode().iloc[0]]
    return df


def fit_bw_dram(df: pd.DataFrame, model: ModelConfig = LLAMA_3B) -> tuple[float, float]:
    """(BW_w_eff, BW_kv) from the f16 decode line fit. BW_DRAM = BW_w_eff."""
    dec = add_sec_per_tok(df[(df["n_prompt"] == 0) & (df["n_gen"] > 0)])
    samples = f16_decode_samples(dec)
    if len(samples) < 2:
        raise ValueError("need f16 decode rows at 2 or more depths to fit BW_DRAM")
    _, _, BW_kv, BW_w_eff = fit_decode_time(samples, model.kv_tok_bytes_f16, model.weights_bytes)
    return BW_w_eff, BW_kv


def _pp0_rows(df: pd.DataFrame) -> pd.DataFrame:
    return df[(df["n_prompt"] > 0) & (df["n_gen"] == 0) & (df["n_depth"] == 0) & (df["type_k"] == "f16")]


def compute_rate_given_attn(pp0: pd.DataFrame, attn_rate: float, model: ModelConfig = LLAMA_3B) -> float:
    """compute_rate that makes f16 pp at depth 0 exact: F_w / compute_rate + F_attn / attn_rate = t_meas
    (mean over rows). pp512 is compute-bound on every platform, so t_DRAM does not enter."""
    if pp0.empty:
        raise ValueError("need an f16 pp row at depth 0 to fit compute_rate")
    rates = []
    for r in pp0.itertuples(index=False):
        n, t = int(r.n_prompt), r.avg_ns / 1e9
        t_w = t - attn_flops(model, n, 0) / attn_rate
        if t_w <= 0:
            raise ValueError("attn_rate too small: attention alone exceeds the measured pp time")
        rates.append(weight_flops(model, n) / t_w)
    return sum(rates) / len(rates)


def fit_compute_attn(df: pd.DataFrame, BW_DRAM: float,
                     model: ModelConfig = LLAMA_3B) -> tuple[float, float, bool, float]:
    """Joint fit of (compute_rate, attn_rate) on every f16 row (pp and tg, all depths).
    For each trial attn_rate, compute_rate is pinned by pp at depth 0; attn_rate is searched on a log scale.
    Returns (compute_rate, attn_rate, attn_hit_ceiling, mean |rel err|)."""
    pp0 = _pp0_rows(df)
    rows = df[(df["type_k"] == "f16")]
    # attn_rate must leave time for the weight matmuls in the pp0 rows
    lo = max(attn_flops(model, int(r.n_prompt), 0) / (r.avg_ns / 1e9) for r in pp0.itertuples(index=False)) * 1.001
    cr_single = compute_rate_given_attn(pp0, float("inf"), model)
    hi = cr_single * ATTN_RATE_MAX_X

    def cost(log_ar: float) -> float:
        ar = 10 ** log_ar
        cr = compute_rate_given_attn(pp0, ar, model)
        return _sq_cost(rows, _sim_rows(rows, BW_DRAM, cr, ar, None, model))

    log_ar, at_ceiling = _fit_log1d(cost, math.log10(lo), math.log10(hi))
    ar = 10 ** log_ar
    cr = compute_rate_given_attn(pp0, ar, model)
    errs = _rel_errors(rows, _sim_rows(rows, BW_DRAM, cr, ar, None, model))
    return cr, ar, at_ceiling, sum(map(abs, errs)) / len(errs)


def fit_c_eff(df_q: pd.DataFrame, BW_DRAM: float, compute_rate: float, attn_rate: float,
              model: ModelConfig = LLAMA_3B) -> tuple[float | None, float]:
    """Least squares on relative error over log10(C_eff). Returns (C_eff, mean |error|).
    C_eff is None when the codec time never helps (the best fit is 'infinitely fast codec')."""
    sim = lambda C: _sim_rows(df_q, BW_DRAM, compute_rate, attn_rate, C, model)
    no_codec = _sq_cost(df_q, sim(float("inf")))
    log_c, at_top = _fit_log1d(lambda x: _sq_cost(df_q, sim(10 ** x)), *(math.log10(v) for v in C_EFF_RANGE))
    C = 10 ** log_c
    if at_top or _sq_cost(df_q, sim(C)) >= no_codec * (1 - 1e-9):
        C = None
    errs = _rel_errors(df_q, sim(C if C else float("inf")))
    return C, sum(map(abs, errs)) / len(errs)


###################################################################################
#   DRIVER
###################################################################################
def fit_platform(platform: str, df: pd.DataFrame, model: ModelConfig = LLAMA_3B) -> tuple[list[dict], list[dict]]:
    """Fit one platform. Returns (constant rows, check rows)."""
    df = _usable_rows(df)
    build = ",".join(sorted(df["build_commit"].astype(str).unique())) if "build_commit" in df else ""
    srcs = lambda d: ";".join(sorted(d["source_file"].unique()))
    is_dec = (df["n_prompt"] == 0) & (df["n_gen"] > 0)
    is_pp = (df["n_prompt"] > 0) & (df["n_gen"] == 0)
    f16_dec, q_dec = df[is_dec & (df["type_k"] == "f16")], df[is_dec & (df["type_k"] == C_EFF_FIT_KV)]
    f16_pp0 = df[is_pp & (df["n_depth"] == 0) & (df["type_k"] == "f16")]

    f16_all = df[df["type_k"] == "f16"]
    BW_DRAM, BW_kv = fit_bw_dram(df, model)
    compute_rate, attn_rate, attn_ceiling, attn_err = fit_compute_attn(df, BW_DRAM, model)
    C_eff, c_err = (fit_c_eff(q_dec, BW_DRAM, compute_rate, attn_rate, model) if not q_dec.empty
                    else (None, float("nan")))
    c_capped = C_eff is None and not q_dec.empty
    if c_capped:                 # best fit wants zero (or negative) codec time: cap at 0 with an infinite rate
        C_eff = float("inf")

    def mae(d):
        e = _rel_errors(d, _sim_rows(d, BW_DRAM, compute_rate, attn_rate, C_eff if C_eff else float("inf"), model))
        return 100 * sum(map(abs, e)) / len(e) if e else float("nan")

    today = date.today().isoformat()
    base = {"platform": platform, "llama_build": build, "fitted_on": today}
    consts = [
        {**base, "name": "BW_DRAM", "value": BW_DRAM, "unit": "B/s",
         "method": f"W / intercept of f16 decode line fit (fit_decode_time). BW_kv from the slope = {BW_kv / 1e9:.2f} GB/s, "
                   f"not used (the simulator has one DRAM bandwidth). Error = simulated f16 decode vs measured "
                   f"(with attn_rate)",
         "n_points": len(f16_dec), "fit_mean_abs_err_pct": mae(f16_dec), "sources": srcs(f16_dec)},
        {**base, "name": "compute_rate", "value": compute_rate, "unit": "FLOP/s",
         "method": "weight-matmul rate: F_w / compute_rate + F_attn / attn_rate = measured f16 pp time at depth 0",
         "n_points": len(f16_pp0), "fit_mean_abs_err_pct": mae(f16_pp0), "sources": srcs(f16_pp0)},
        {**base, "name": "attn_rate", "value": attn_rate, "unit": "FLOP/s",
         "method": ("attention rate, joint least squares (relative error) with compute_rate on all f16 pp and tg "
                    "rows, BW_DRAM fixed" + (f"; attention time never visible (hidden behind DRAM): set to the "
                    f"search ceiling {ATTN_RATE_MAX_X:g} x compute_rate" if attn_ceiling else "")),
         "n_points": len(f16_all), "fit_mean_abs_err_pct": 100 * attn_err, "sources": srcs(f16_all)},
        {**base, "name": "C_eff", "value": C_eff if C_eff is not None else "", "unit": "ops/s",
         "method": (f"least squares (relative error) on {C_EFF_FIT_KV} decode, simulator CAL setup "
                    f"(SW codec, no fused kernel), BW_DRAM, compute_rate and attn_rate above"
                    if not c_capped and C_eff is not None else
                    f"capped: {C_EFF_FIT_KV} decode is not slower than the no-codec model (best fit wants zero or "
                    f"negative codec time), so C_eff = inf and SW codec time is 0"
                    if c_capped else f"not fitted: no {C_EFF_FIT_KV} decode rows"),
         "n_points": len(q_dec), "fit_mean_abs_err_pct": 100 * c_err if not q_dec.empty else float("nan"),
         "sources": srcs(q_dec) if not q_dec.empty else ""},
        {**base, "name": "E_SW_OVERHEAD", "value": "", "unit": "dimensionless",
         "method": "not fitted: energy factor; the llama-bench CSVs have timing only. Literature estimate "
                   "used instead: constants.py E_SW_OVERHEAD_BY_PLATFORM",
         "n_points": 0, "fit_mean_abs_err_pct": float("nan"), "sources": ""},
    ]

    checks = []
    sim = _sim_rows(df, BW_DRAM, compute_rate, attn_rate, C_eff if C_eff else float("inf"), model)
    for r, s in zip(df.itertuples(index=False), sim):
        test = f"pp{r.n_prompt}" if r.n_prompt > 0 else f"tg{r.n_gen}"
        if r.type_k == "f16" and r.n_gen > 0:
            used = "BW_DRAM+attn_rate"
        elif r.type_k == "f16" and r.n_prompt > 0 and r.n_depth == 0:
            used = "compute_rate"
        elif r.type_k == "f16" and r.n_prompt > 0:
            used = "attn_rate"
        elif r.type_k == C_EFF_FIT_KV and r.n_gen > 0:
            used = "C_eff"
        else:
            used = "held-out"
        meas = r.avg_ns / 1e9
        checks.append({"platform": platform, "kv": r.type_k, "test": test, "depth": int(r.n_depth),
                       "measured_s": meas, "simulated_s": s, "signed_err_pct": 100 * (s / meas - 1),
                       "used_for": used, "source_file": r.source_file})
    return consts, checks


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
