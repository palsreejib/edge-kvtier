"""Calibration: everything that compares the model with measurements and knows about CSV files lives here.

1. Decode error table (llama-bench): read the benchmark CSVs, fit the time model per platform, and write
   results/decode_error_table.csv.
2. Trace calibration table (agent traces): replay every trace with the simulator's CAL policy (B1 reuse,
   the trace's KV codec, software codec, no fused kernel: the llama.cpp setup) and compare the simulated
   prefill and decode time of every step with the time the harness measured. Writes
   results/trace_calibration_table.csv (one row per platform and phase) and
   results/trace_calibration_steps.csv (every step, with why it was excluded, if it was).
   Excluded rows (warm-up and Vulkan shader effects, not the workload):
     * the first step of each platform's first task, and
     * any step whose measured prefill or decode time is over 5x the simulated time.

Run from the repo root with either:
    python -m model.calibration                    # both tables
    python model/calibration.py
    python -m model.calibration --skip-traces      # decode error table only (bench CSVs may be passed as args)
    python -m model.calibration --skip-bench       # trace calibration table only
"""

import argparse
import sys
from pathlib import Path
import pandas as pd

try:
    from model.model import LLAMA_3B, CODEC_RATIO, fit_decode_time, decode_run_time
    from model.simulator import TraceSimulator, load_trace, make_policy
except ModuleNotFoundError:   # run as a plain script: model/ is on sys.path, not the repo root
    from model import LLAMA_3B, CODEC_RATIO, fit_decode_time, decode_run_time
    from simulator import TraceSimulator, load_trace, make_policy


REPO_ROOT = Path(__file__).resolve().parent.parent   # adjust to your top-level directory
RAW_DIR = REPO_ROOT / "bench" / "results" / "raw"
RESULTS_DIR = REPO_ROOT / "results"
TRACE_DIR = REPO_ROOT / "traces" / "raw"

PLATFORMS = ("cpu", "igpu", "4060")   # substrings that appear in your CSV file names
DEDUPE_COLS = ["type_k", "type_v", "n_depth", "n_gen", "n_prompt", "n_threads"]

# decimal places per column in the written error table
CSV_DECIMALS = {
    "measured_tok_s": 3, "predicted_tok_s": 3,
    "signed_error": 4, "signed_error_pct": 4, "abs_error": 4,
    "BW_kv_GBps": 3, "BW_w_eff_GBps": 3,
}

# key columns: model_type, model_size, model_n_params, n_threads, type_k, type_v, n_prompt, n_gen, n_depth,
#              devices, avg_ns, avg_ts, stddev_ts


def add_sec_per_tok(df: pd.DataFrame) -> pd.DataFrame:
    df_new = df.copy()
    # Calculate seconds per token (st)
    df_new["avg_st"] = 1 / df_new["avg_ts"]
    return df_new


def platform_from_filename(csv_path: str) -> str:
    """Pick the platform from the benchmark file name. Raises if it's ambiguous."""
    stem = Path(csv_path).stem.lower()
    matches = [p for p in PLATFORMS if p in stem]
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one platform in '{Path(csv_path).name}', found {matches}")
    return matches[0]


def f16_decode_samples(df: pd.DataFrame) -> list[tuple[int, float]]:
    """(depth, avg_st) pairs from the f16 rows of one platform's decode rows.
    df must already be decode-only with avg_st added. q8/q4 stay held-out."""
    df_fit = df[(df["type_k"] == "f16") & (df["type_v"] == "f16")]
    return list(zip(df_fit["n_depth"], df_fit["avg_st"]))


def single_run_decode_error(df: pd.DataFrame, platform: str) -> pd.DataFrame:
    """Error table for ONE platform. df holds all of that platform's benchmark rows
    (f16 plus q8/q4). The fit uses f16 rows only; every row is then predicted."""
    llama = LLAMA_3B
    df_decode = add_sec_per_tok(df[(df["n_prompt"] == 0) & (df["n_gen"] != 0)])   # pure decode rows only

    _, _, BW_kv, BW_w_eff = fit_decode_time(samples=f16_decode_samples(df_decode),
                                            kv_tok_bytes_f16=llama.kv_tok_bytes_f16,
                                            weights_bytes=llama.weights_bytes)

    rows = []
    for row in df_decode.itertuples(index=False):
        k_format, v_format = row.type_k, row.type_v
        if k_format != v_format:
            codec_ratio = (CODEC_RATIO[k_format] + CODEC_RATIO[v_format]) / 2
            codec_label = f"{k_format}/{v_format}"
        else:
            codec_ratio = CODEC_RATIO[k_format]
            codec_label = k_format

        predicted_total_time = decode_run_time(depth_start_toks=row.n_depth, codec_ratio=codec_ratio,
                                               n_run_toks=row.n_gen, kv_tok_bytes_f16=llama.kv_tok_bytes_f16,
                                               weights_bytes=llama.weights_bytes, BW_kv=BW_kv, BW_w_eff=BW_w_eff)
        predicted_tok_p_sec = row.n_gen / predicted_total_time
        signed_error = (predicted_tok_p_sec - row.avg_ts) / row.avg_ts   # > 0: model too fast

        rows.append({
            "platform": platform,
            "codec": codec_label,
            "depth": row.n_depth,
            "n_gen": row.n_gen,
            "measured_tok_s": row.avg_ts,
            "predicted_tok_s": predicted_tok_p_sec,
            "signed_error": signed_error,
            "signed_error_pct": signed_error * 100,
            "abs_error": abs(signed_error),
            "fit_or_heldout": "fit" if codec_label == "f16" else "held-out",
            "BW_kv_GBps": BW_kv / 1e9,           # from this platform's f16 fit
            "BW_w_eff_GBps": BW_w_eff / 1e9,
        })
    return pd.DataFrame(rows)


def load_benchmarks(csv_paths: list[str]) -> pd.DataFrame:
    """Read every listed llama-bench CSV, label each row with its platform and source file, and drop
    repeated configurations per platform. Pass paths sorted, so a *_rerun file comes after its
    original and replaces it."""
    frames = []
    for path in csv_paths:
        df = pd.read_csv(path, encoding="utf-8-sig")
        df["platform"] = platform_from_filename(path)
        df["source_file"] = Path(path).name
        frames.append(df)
    all_data = pd.concat(frames, ignore_index=True)

    deduped = []
    for _, df_platform in all_data.groupby("platform", sort=False):
        keys = [c for c in DEDUPE_COLS if c in df_platform.columns]
        deduped.append(df_platform.drop_duplicates(subset=keys, keep="last"))
    return pd.concat(deduped, ignore_index=True)


def build_decode_error_table(csv_paths: list[str],
                             out_name: str = "decode_error_table.csv") -> pd.DataFrame:
    """Read every listed CSV, label each row with its platform, then run the
    per-platform baseline fit and prediction. Writes results/<out_name>."""
    tables = []
    for platform, df_platform in load_benchmarks(csv_paths).groupby("platform", sort=False):
        tables.append(single_run_decode_error(df_platform, platform))

    result = pd.concat(tables, ignore_index=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    result.round(CSV_DECIMALS).to_csv(RESULTS_DIR / out_name, index=False)
    return result


###################################################################################
#   TRACE CALIBRATION (CAL vs measured)
###################################################################################
TRACE_CAL_TABLE = "trace_calibration_table.csv"
TRACE_CAL_STEPS = "trace_calibration_steps.csv"
OUTLIER_RATIO = 5.0                     # measured > OUTLIER_RATIO x simulated -> excluded
PHASES = ("prefill", "decode")
PHASE_TOKENS = {"prefill": "prefill_tokens", "decode": "decode_passes"}   # tokens behind each phase's time
STEP_COLS = ["trace", "platform", "backend", "kv_type", "task_id", "step", "ctx_tokens", "cached_tokens",
             "prefill_tokens", "out_tokens", "decode_passes",
             "sim_prefill_ms", "meas_prefill_ms", "prefill_err_pct", "prefill_ratio",
             "sim_decode_ms", "meas_decode_ms", "decode_err_pct", "decode_ratio", "excluded", "exclude_reason"]
TRACE_CAL_DECIMALS = {"sim_ms": 1, "meas_ms": 1, "sim_tok_s": 2, "meas_tok_s": 2, "err_pct": 2,
                      "err_pct_all_rows": 2, "median_step_err_pct": 2, "mean_abs_step_err_pct": 2,
                      "sim_prefill_ms": 3, "sim_decode_ms": 3, "prefill_err_pct": 2, "decode_err_pct": 2,
                      "prefill_ratio": 3, "decode_ratio": 3}


def simulate_cal_steps(trace_paths: list[str | Path]) -> pd.DataFrame:
    """Replay every trace with the CAL policy. One row per step: simulated vs measured prefill and decode ms.
    err_pct = (simulated - measured) / measured * 100 (> 0: model too slow), the simulator's convention.
    ratio = measured / simulated."""
    frames = []
    for path in trace_paths:
        steps, _ = TraceSimulator(make_policy("CAL")).run(load_trace(path))
        steps = steps.rename(columns={"prefill_ms": "sim_prefill_ms", "decode_ms": "sim_decode_ms"})
        steps["trace"] = Path(path).stem
        for ph in PHASES:
            sim, meas = steps[f"sim_{ph}_ms"], steps[f"meas_{ph}_ms"]
            steps[f"{ph}_ratio"] = (meas / sim).where(sim > 0)
        frames.append(steps)
    return pd.concat(frames, ignore_index=True)


def mark_excluded(steps: pd.DataFrame, outlier_ratio: float = OUTLIER_RATIO) -> pd.DataFrame:
    """Add excluded / exclude_reason. A step is excluded if it is the first step of its platform's first task
    (warm-up), or if its measured prefill or decode time is over outlier_ratio x the simulated time.
    "First task" is the first task in trace order. Excluded steps leave both phases' totals."""
    out = steps.copy()
    first_task = out.groupby("platform", sort=False)["task_id"].transform("first")
    in_first_task = out["task_id"] == first_task
    first_step = out.loc[in_first_task].groupby("platform", sort=False)["step"].transform("min")
    warmup = in_first_task & (out["step"] == first_step.reindex(out.index))

    reasons = [warmup.map({True: "warm-up (first step of first task)", False: ""})]
    for ph in PHASES:
        slow = out[f"{ph}_ratio"] > outlier_ratio
        reasons.append(slow.map({True: f"{ph} measured > {outlier_ratio:g}x simulated", False: ""}))
    out["exclude_reason"] = ["; ".join(r for r in rs if r) for rs in zip(*reasons)]
    out["excluded"] = out["exclude_reason"] != ""
    return out[STEP_COLS]


def _err_pct(sim: float, meas: float) -> float:
    return (sim - meas) / meas * 100 if meas > 0 else float("nan")


def trace_calibration_table(steps: pd.DataFrame) -> pd.DataFrame:
    """One row per (platform, phase), from mark_excluded() output. Totals over the steps that are kept and
    have a measurement (a phase with no simulated work, e.g. a 1-token reply's decode, is left out of that
    phase). err_pct_all_rows is the same total error with nothing excluded, for comparison."""
    rows = []
    for (trace, platform), g in steps.groupby(["trace", "platform"], sort=False):
        for ph in PHASES:
            sim, meas, toks = g[f"sim_{ph}_ms"], g[f"meas_{ph}_ms"], g[PHASE_TOKENS[ph]]
            measurable = (sim > 0) & meas.notna() & (meas > 0)
            used = measurable & ~g["excluded"]
            sim_ms, meas_ms, n_tok = sim[used].sum(), meas[used].sum(), toks[used].sum()
            step_err = g.loc[used, f"{ph}_err_pct"]
            rows.append({
                "platform": platform,
                "phase": ph,
                "trace": trace,
                "backend": g["backend"].iloc[0],
                "kv_type": g["kv_type"].iloc[0],
                "n_steps": len(g),
                "n_used": int(used.sum()),
                "n_excluded": int((measurable & g["excluded"]).sum()),
                "tokens": int(n_tok),
                "sim_ms": sim_ms,
                "meas_ms": meas_ms,
                "sim_tok_s": n_tok / sim_ms * 1e3 if sim_ms > 0 else float("nan"),
                "meas_tok_s": n_tok / meas_ms * 1e3 if meas_ms > 0 else float("nan"),
                "err_pct": _err_pct(sim_ms, meas_ms),
                "err_pct_all_rows": _err_pct(sim[measurable].sum(), meas[measurable].sum()),
                "median_step_err_pct": step_err.median(),
                "mean_abs_step_err_pct": step_err.abs().mean(),
            })
    return pd.DataFrame(rows)


def build_trace_calibration_table(trace_paths: list[str | Path], outlier_ratio: float = OUTLIER_RATIO,
                                  out_dir: str | Path = RESULTS_DIR) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run CAL on every trace, mark excluded steps, and write out_dir/trace_calibration_table.csv and
    out_dir/trace_calibration_steps.csv. Returns (table, steps)."""
    if not trace_paths:
        raise ValueError(f"no trace CSVs given (default location: {TRACE_DIR})")
    steps = mark_excluded(simulate_cal_steps(trace_paths), outlier_ratio)
    table = trace_calibration_table(steps)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    table.round(TRACE_CAL_DECIMALS).to_csv(out_dir / TRACE_CAL_TABLE, index=False)
    steps.round(TRACE_CAL_DECIMALS).to_csv(out_dir / TRACE_CAL_STEPS, index=False)
    return table, steps


###################################################################################
#   CLI
###################################################################################
def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Decode error table (llama-bench) and trace calibration table "
                                             "(CAL vs measured agent traces).")
    ap.add_argument("bench_csvs", nargs="*", help="llama-bench CSVs (default: every *_depth_* CSV in bench/results/raw)")
    ap.add_argument("--traces", nargs="+", metavar="CSV", help="agent traces (default: every CSV in traces/raw)")
    ap.add_argument("--outlier-ratio", type=float, default=OUTLIER_RATIO,
                    help=f"exclude steps whose measured time is over this x simulated (default {OUTLIER_RATIO:g})")
    ap.add_argument("--skip-bench", action="store_true", help="skip the decode error table")
    ap.add_argument("--skip-traces", action="store_true", help="skip the trace calibration table")
    a = ap.parse_args(argv)

    if not a.skip_bench:
        # Sorted so a *_rerun file comes after its original and wins the dedupe.
        csv_files = sorted(a.bench_csvs or (str(p) for p in RAW_DIR.glob("*_depth_*.csv")))
        print("Input files:", *(Path(f).name for f in csv_files), sep="\n  ")

        table = build_decode_error_table(csv_files)
        print(f"Wrote {len(table)} rows to {RESULTS_DIR / 'decode_error_table.csv'}\n")

        held_out = table[table["fit_or_heldout"] == "held-out"]
        print("Held-out mean signed error (> 0: model too fast):")
        print(held_out.groupby(["platform", "codec", "depth"])["signed_error"].mean().unstack("depth").round(3))

    if not a.skip_traces:
        traces = a.traces or sorted(str(p) for p in TRACE_DIR.glob("*.csv"))
        print("\nTrace files:", *(Path(f).name for f in traces), sep="\n  ")
        table, steps = build_trace_calibration_table(traces, a.outlier_ratio)
        print(f"Wrote {len(table)} rows to {RESULTS_DIR / TRACE_CAL_TABLE} and {len(steps)} rows to "
              f"{RESULTS_DIR / TRACE_CAL_STEPS}\n")
        print("Trace calibration, CAL vs measured (err > 0: model too slow):")
        cols = ["platform", "phase", "n_used", "n_excluded", "sim_ms", "meas_ms", "err_pct", "err_pct_all_rows"]
        print(table[cols].round(1).to_string(index=False))
        dropped = steps[steps["excluded"]]
        print(f"\nExcluded steps ({len(dropped)}):")
        print(dropped[["platform", "task_id", "step", "prefill_tokens", "sim_prefill_ms", "meas_prefill_ms",
                       "exclude_reason"]].round(1).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1:])
