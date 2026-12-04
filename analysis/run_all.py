"""Run the full policy matrix through the trace simulator and write one combined summary CSV.

For every agent trace (one per platform) and both DRAM gap modes it runs:
    B0, B1, P, P-M1, P-M2, P-M3, and P with the m3_oracle gap policy (labelled "P-oracle").
With the three traces in traces/raw/ that is 7 policies x 3 platforms x 2 modes = 42 simulator runs.

Modes (DRAM state during tool gaps, the simulator's gap_dram_mode):
    awake  every policy pays P_precharge_static_DRAM through the idle part of the gap (gap_dram_mode = 0)
    pasr   idealised partial-array self-refresh, p_ret_DRAM per GB of KV held (gap_dram_mode = 1)

Outputs (default results/sim/):
    <trace>_steps.csv, <trace>_tasks.csv   per-step and per-task rows in the simulator's own format.
                                           Rows are replaced by run_id, so a rerun does not duplicate them
                                           and other runs already in the files (e.g. an SP sweep) are kept.
    run_all_summary.csv                    one row per (platform, policy, mode), summed over all tasks,
                                           for the runs made by this invocation.

Shared settings: 64 MiB scratchpad, hardware codec, fused kernel, chunk 512, e_nominal.
The scratchpad size only applies to policies that have one (P, P-M2, P-M3, P-oracle).

Run from the repo root:
    uv run python analysis/run_all.py
    uv run python analysis/run_all.py --sp-mib 32 --scenario e_pessimistic
    uv run python analysis/run_all.py --platforms igpu --modes pasr --policies B1 P   # subset
"""

import argparse
import sys
import warnings
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:          # so `python analysis/run_all.py` finds the model package
    sys.path.insert(0, str(REPO_ROOT))

from model.model import DEFAULT_N_UBATCH, MEBI                       # noqa: E402
from model.constants import SCENARIOS                               # noqa: E402
from model.simulator import (PLATFORM_ALIASES, RESULTS_DIR, MissingConstantError, TraceSimulator,  # noqa: E402
                             load_trace, make_policy, write_results)

TRACE_DIR = REPO_ROOT / "traces" / "raw"
SUMMARY_NAME = "run_all_summary.csv"
DEFAULT_SP_MIB = 64.0

# label -> (simulator policy, gap policy override; None = the policy's own gap policy)
VARIANTS = {
    "B0": ("B0", None),
    "B1": ("B1", None),
    "P": ("P", None),
    "P-M1": ("P-M1", None),
    "P-M2": ("P-M2", None),
    "P-M3": ("P-M3", None),
    "P-oracle": ("P", "m3_oracle"),
}
MODES = {"awake": 0.0, "pasr": 1.0}          # -> gap_dram_mode
BASELINE = "B1"                              # the *_vs_B1_pct columns compare against this policy

# Columns of the simulator's tasks table that are summed over tasks.
TASK_SUM_COLS = [
    "n_steps", "prefill_tokens", "out_tokens", "decode_passes", "sum_ctx_tokens",
    "prefill_ms", "decode_ms", "t_exposed_ms", "t_refill_ms", "total_ms", "tool_gap_total_ms",
    "energy_mJ", "e_prefill_mJ", "e_decode_mJ", "e_refill_mJ", "e_compute_mJ", "e_mem_mJ", "e_codec_mJ",
    "e_leak_mJ", "gap_energy_mJ", "flops",
    "dram_gib_prefill", "dram_gib_decode", "dram_gib_reload",
    "dram_kv_gib_prefill", "dram_kv_gib_decode", "dram_kv_gib_reload",
    "sram_kv_gib_prefill", "sram_kv_gib_decode", "sram_kv_gib_reload",
    "flash_rd_gib", "flash_wr_gib", "saved_dram_gib", "saved_sram_gib", "kv_gib_s_compute", "gap_kv_gib_s",
]
VS_BASELINE_COLS = ["total_s", "energy_J", "dram_gib", "dram_kv_gib"]


###################################################################################
#   TRACES
###################################################################################
def canonical_platform(name: str) -> str:
    key = str(name).strip().lower()
    if key not in PLATFORM_ALIASES:
        raise SystemExit(f"error: unknown platform '{name}'. Known: {', '.join(sorted(PLATFORM_ALIASES))}")
    return PLATFORM_ALIASES[key]


def find_traces(paths: list[str] | None) -> dict[str, tuple[Path, pd.DataFrame]]:
    """platform -> (trace path, loaded trace). Every trace must hold exactly one platform, and each
    platform may come from only one trace (otherwise its rows in the summary would be ambiguous)."""
    files = [Path(p) for p in paths] if paths else sorted(TRACE_DIR.glob("*.csv"))
    if not files:
        raise SystemExit(f"error: no trace CSVs found in {TRACE_DIR}")
    traces: dict[str, tuple[Path, pd.DataFrame]] = {}
    for path in files:
        if not path.is_file():
            raise SystemExit(f"error: trace not found: {path}")
        try:
            trace = load_trace(path)
        except ValueError as e:
            raise SystemExit(f"error: {e}")
        platforms = list(trace["platform"].unique())
        if len(platforms) != 1:
            raise SystemExit(f"error: {path} holds several platforms {platforms}; run_all expects one per trace")
        platform = platforms[0]
        if platform in traces:
            raise SystemExit(f"error: two traces for platform '{platform}': {traces[platform][0]} and {path}. "
                             f"Pick one per platform with --traces.")
        traces[platform] = (path, trace)
    return traces


###################################################################################
#   RUNS
###################################################################################
def build_policy(label: str, sp_bytes: int, sw_codec: bool, fused_kernel: bool, chunk: int):
    sim_policy, gap = VARIANTS[label]
    with warnings.catch_warnings():     # policies without a scratchpad warn that sp_bytes is forced to 0
        warnings.simplefilter("ignore", UserWarning)
        return make_policy(sim_policy, sp_bytes=sp_bytes, sw_codec=sw_codec, fused_kernel=fused_kernel,
                           chunk=chunk, gap_policy=gap)


def summarize_run(label: str, mode: str, trace_path: Path, steps: pd.DataFrame, tasks: pd.DataFrame) -> dict:
    """One summary row for one (platform, policy, mode) run: sums over every task in the trace."""
    missing = [c for c in TASK_SUM_COLS if c not in tasks.columns]
    if missing:
        raise RuntimeError(f"simulator tasks table is missing columns {missing}; update TASK_SUM_COLS")
    first = steps.iloc[0]
    sums = {c: tasks[c].sum() for c in TASK_SUM_COLS}
    dram_gib = sums["dram_gib_prefill"] + sums["dram_gib_decode"] + sums["dram_gib_reload"]
    dram_kv_gib = sums["dram_kv_gib_prefill"] + sums["dram_kv_gib_decode"] + sums["dram_kv_gib_reload"]
    sram_kv_gib = sums["sram_kv_gib_prefill"] + sums["sram_kv_gib_decode"] + sums["sram_kv_gib_reload"]
    gaps = steps.loc[steps["prev_gap_decision"].astype(str).str.len() > 0, "prev_gap_decision"]
    decisions = ";".join(f"{k}:{v}" for k, v in gaps.value_counts().sort_index().items())
    success = tasks["success"].astype(str).str.strip().str.lower()
    row = {
        "platform": first["platform"],
        "policy": label,
        "mode": mode,
        "sim_policy": first["policy"],
        "gap_policy": first["gap_policy"],
        "sp_mib": first["sp_bytes"] / MEBI,
        "kv_sim": first["kv_sim"],
        "scenario": first["scenario"],
        "sw_codec": first["sw_codec"],
        "fused_kernel": first["fused_kernel"],
        "chunk": first["chunk"],
        "trace": trace_path.stem,
        "run_id": first["run_id"],
        "n_tasks": len(tasks),
        "n_success": int(success.isin(("1", "true", "yes")).sum()),
        # headline numbers
        "total_s": sums["total_ms"] / 1e3,
        "energy_J": sums["energy_mJ"] / 1e3,
        "dram_gib": dram_gib,
        "dram_kv_gib": dram_kv_gib,
        "dram_weights_gib": dram_gib - dram_kv_gib,
        "sram_kv_gib": sram_kv_gib,
        "ttft_avg_ms": steps["ttft_ms"].mean(),
        "ttft_max_ms": steps["ttft_ms"].max(),
        "gap_energy_J": sums["gap_energy_mJ"] / 1e3,
        "n_gaps": len(gaps),
        "gap_decisions": decisions,
    }
    row.update(sums)
    return row


def add_baseline_comparison(summary: pd.DataFrame) -> pd.DataFrame:
    """<col>_vs_B1_pct = (value - B1 value) / B1 value * 100, within the same platform and mode.
    NaN when B1 was not part of this invocation."""
    base = summary[summary["policy"] == BASELINE].set_index(["platform", "mode"])
    for col in VS_BASELINE_COLS:
        ref = summary.apply(lambda r: base[col].get((r["platform"], r["mode"]), float("nan")), axis=1)
        summary[f"{col}_vs_{BASELINE}_pct"] = (summary[col] - ref) / ref * 100
    # keep the comparison next to the headline numbers
    cols = list(summary.columns)
    new = [f"{c}_vs_{BASELINE}_pct" for c in VS_BASELINE_COLS]
    rest = [c for c in cols if c not in new]
    at = rest.index("sram_kv_gib") + 1
    return summary[rest[:at] + new + rest[at:]]


def run_all(traces: dict[str, tuple[Path, pd.DataFrame]], policies: list[str], modes: list[str], *,
            sp_bytes: int, scenario: str, sw_codec: bool, fused_kernel: bool, chunk: int,
            out_dir: Path, tag: str = "", quiet: bool = False) -> pd.DataFrame:
    """Run every (platform, mode, policy), write the per-trace CSVs into out_dir, return the summary."""
    rows = []
    n_runs, i = len(traces) * len(modes) * len(policies), 0
    for platform, (path, trace) in traces.items():
        all_steps, all_tasks, seen_ids = [], [], set()   # run_ids only need to be unique within one trace's files
        for mode in modes:
            for label in policies:
                i += 1
                policy = build_policy(label, sp_bytes, sw_codec, fused_kernel, chunk)
                sim = TraceSimulator(policy, scenario=scenario, overrides={"gap_dram_mode": MODES[mode]}, tag=tag)
                try:
                    steps, tasks = sim.run(trace)
                except MissingConstantError as e:
                    raise SystemExit(f"error: {e}")
                if sim.run_id in seen_ids:
                    raise RuntimeError(f"duplicate run_id {sim.run_id} in {path.name}: two runs would overwrite each other")
                seen_ids.add(sim.run_id)
                all_steps.append(steps)
                all_tasks.append(tasks)
                row = summarize_run(label, mode, path, steps, tasks)
                rows.append(row)
                if not quiet:
                    print(f"[{i:2d}/{n_runs}] {platform:<5} {mode:<5} {label:<8}  time {row['total_s']:9.1f} s  "
                          f"energy {row['energy_J']:9.1f} J  DRAM {row['dram_gib']:9.1f} GiB  "
                          f"KV DRAM {row['dram_kv_gib']:8.1f} GiB", flush=True)
        steps_path, tasks_path = write_results(pd.concat(all_steps, ignore_index=True),
                                               pd.concat(all_tasks, ignore_index=True), path, out_dir)
        if not quiet:
            print(f"        wrote {steps_path} and {tasks_path}", flush=True)
    return add_baseline_comparison(pd.DataFrame(rows))


###################################################################################
#   CLI
###################################################################################
def main(argv: list[str] | None = None) -> pd.DataFrame:
    ap = argparse.ArgumentParser(
        description="Run B0, B1, P, P-M1, P-M2, P-M3 and P-oracle (P with the m3_oracle gap policy) on every "
                    "platform trace in awake and pasr mode, and write a combined summary CSV.")
    ap.add_argument("--traces", nargs="+", metavar="CSV",
                    help=f"trace CSVs, one per platform (default: every CSV in {TRACE_DIR.relative_to(REPO_ROOT)})")
    ap.add_argument("--platforms", nargs="+", metavar="NAME", help="only these platforms (cpu, igpu, 4060/rtx4060)")
    ap.add_argument("--policies", nargs="+", choices=list(VARIANTS), default=list(VARIANTS), metavar="POLICY",
                    help=f"only these policies (default: all of {', '.join(VARIANTS)})")
    ap.add_argument("--modes", nargs="+", choices=list(MODES), default=list(MODES), help="DRAM gap modes")
    ap.add_argument("--sp-mib", type=float, default=DEFAULT_SP_MIB,
                    help=f"scratchpad size in MiB for P, P-M2, P-M3, P-oracle (default {DEFAULT_SP_MIB:g})")
    ap.add_argument("--scenario", default="e_nominal", choices=list(SCENARIOS), help="energy scenario")
    ap.add_argument("--sw-codec", action="store_true", help="software codec (default: hardware codec)")
    ap.add_argument("--no-fused", action="store_true", help="no fused kernel: new KV is re-read (llama.cpp)")
    ap.add_argument("--chunk", type=int, default=DEFAULT_N_UBATCH, help="prefill micro-batch size c")
    ap.add_argument("--out-dir", default=str(RESULTS_DIR), help="where the per-trace CSVs go (default results/sim)")
    ap.add_argument("--summary", default=None,
                    help=f"summary CSV path (default <out-dir>/{SUMMARY_NAME})")
    ap.add_argument("--tag", default="", help="free text added to every run_id (to keep variants apart)")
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
    policies = list(dict.fromkeys(a.policies))
    modes = list(dict.fromkeys(a.modes))
    out_dir = Path(a.out_dir)

    summary = run_all(traces, policies, modes, sp_bytes=int(round(a.sp_mib * MEBI)), scenario=a.scenario,
                      sw_codec=a.sw_codec, fused_kernel=not a.no_fused, chunk=a.chunk, out_dir=out_dir,
                      tag=a.tag, quiet=a.quiet)
    summary_path = Path(a.summary) if a.summary else out_dir / SUMMARY_NAME
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(summary_path, index=False)
    print(f"Wrote {len(summary)} summary rows ({len(traces)} platforms x {len(policies)} policies x "
          f"{len(modes)} modes) to {summary_path}")
    return summary


if __name__ == "__main__":
    main(sys.argv[1:])
