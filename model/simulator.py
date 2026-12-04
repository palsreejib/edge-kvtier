"""Trace-driven memory-hierarchy simulator for the agent-aware KV tier (Project Tracker spec).

Replays an agent trace (one CSV row per agent step) through:
    M1  SRAM prefix scratchpad      m1_cost_chunk()   where KV lives, bytes per level, KV movement energy
    M2  KV codec                    m2_cost_chunk()   encode/decode time and energy, bytes saved
    base model                      base_cost_chunk() FLOPs, compute time and energy
    M3  tool-gap tier controller    TierController    per gap: RETAIN/GATE the SRAM, KEEP/EVICT/DROP the DRAM KV
The coordinator (TraceSimulator) owns the trace loop, the chunk loop, the T and S state, combining
times, leakage, energy totals and the outputs. The per-step M1/M2 functions (m1_step_cost,
m2_step_cost) are for standalone testing only; the coordinator calls only the per-chunk functions.

One policy per run. Outputs go to results/sim/<trace>_steps.csv and results/sim/<trace>_tasks.csv.
Every row carries a run_id built from the run's config. A new run replaces only the rows with its
own run_id, so different policies / SP sizes collect side by side in the same two files.

Run from the repo root:
    python -m model.simulator traces/raw/<trace>.csv --policy P --sp-mib 16
    python -m model.simulator traces/raw/<trace>.csv --policy P --sp-mib 16 --gap-dram-mode pasr
Blank constants in constants.py (SIM_GLOBAL, SIM_PLATFORM) must be filled in or
passed with --set before a policy that needs them will run.

Conventions (shared by M1, M2, M3):
    R = (first step of task (except CAL, which uses the trace on every step), R_mode == "zero" or the gap policy dropped the KV) ? 0 : cached_tokens
    P_new = max(1, ctx_tokens - R),  T = ctx_tokens - P_new,  S = min(T, S_start)
    prefill chunks n = min(c, P_new - i*c); decode runs max(0, out_tokens - 1) passes of n = 1
    kv_tok_bytes = kv_tok_bytes_f16 * r. Every b_kv_* is compressed KV bytes only (never weights).
    Within a chunk, writes happen before reads. reads = T + reread_hot_kv * n.
    Gap k (after step k) is decided at the end of step k and applied (charged) on step k+1, so the
    prev_gap_* columns on row k+1 describe the gap that came before it.
"""

import argparse
import math
import sys
import warnings
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Callable

import pandas as pd

try:
    from model.model import (LLAMA_3B, ModelConfig, KVFormat, KV_FORMATS, CODEC_RATIO, DEFAULT_N_UBATCH,
                             MEBI, weight_flops, attn_flops)
    from model.constants import (energy_const, e_per_flop, p_static, e_sram_per_byte, SCENARIOS,
                                 SIM_GLOBAL, SIM_PLATFORM, codec_op_energy, PLATFORM_DRAM)
except ModuleNotFoundError:   # run as a plain script: model/ is on sys.path, not the repo root
    from model import (LLAMA_3B, ModelConfig, KVFormat, KV_FORMATS, CODEC_RATIO, DEFAULT_N_UBATCH,
                       MEBI, weight_flops, attn_flops)
    from constants import (energy_const, e_per_flop, p_static, e_sram_per_byte, SCENARIOS,
                           SIM_GLOBAL, SIM_PLATFORM, codec_op_energy, PLATFORM_DRAM)


REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "results" / "sim"
GIBI = 2**30

# Trace values -> names used in constants.py / KV_FORMATS. The harness writes "rtx4060".
PLATFORM_ALIASES = {"cpu": "cpu", "igpu": "igpu", "4060": "4060", "rtx4060": "4060"}
KV_ALIASES = {"f16": "f16", "q8_0": "q8_0", "q8": "q8_0", "q4_0": "q4_0", "q4": "q4_0"}
FINAL_TOOLS = {"finish", "abort"}    # no gap after these rows (harness writes "abort" on a failed parse)

TRACE_REQUIRED = ["task_id", "step", "platform", "kv_type", "ctx_tokens", "cached_tokens", "out_tokens",
                  "tool_name", "tool_gap_ms"]
TRACE_OPTIONAL = ["backend", "new_tokens", "prefill_ms", "decode_ms", "success"]


###################################################################################
#   PARAMETERS
###################################################################################
class MissingConstantError(ValueError):
    """A policy needs a constant that is still blank (None) in constants.py."""


@dataclass(frozen=True)
class SimParams:
    """Every platform / technology number the simulator uses, resolved for one platform and scenario.
    None = blank in constants.py. Units: B/s, J/byte, FLOP/s, ops/s, values/s, J/FLOP, J/op, W."""
    # memory
    BW_DRAM: float | None = None            # B/s, weight traffic (W / intercept of the f16 decode line)
    BW_kv: float | None = None              # B/s, KV traffic (GPUs: slope of the f16 decode line; CPU: = BW_DRAM)
    BW_SRAM: float | None = None
    e_per_b_moved_DRAM: float | None = None
    e_per_b_moved_SRAM: float | None = None
    # compute
    compute_rate: float | None = None       # FLOP/s for weight matmuls (F_w)
    attn_rate: float | None = None          # FLOP/s, attention over the context (F_attn), every pass
    C_eff: float | None = None
    e_per_flop: float | None = None
    # static / leakage power
    P_static: float | None = None
    P_active_static_DRAM: float | None = None     # W, whole DRAM (standby + refresh) while it is active:
                                                  # compute, refill / write-back, flash transfers, exposed reload
    P_precharge_static_DRAM: float | None = None  # W, whole DRAM (standby + refresh) idle in a gap, awake mode only
    P_leak_per_MB_SRAM: float | None = None
    # codec
    T_codec_tuner: float | None = None      # HW codec: T_codec = T_codec_tuner * BW_kv / (b_og * r)
    E_HW_OVERHEAD: float | None = None
    E_SW_OVERHEAD: float | None = None
    e_bit_op: float | None = None
    e_f_cmp: float | None = None
    e_f_mul: float | None = None
    e_f_add: float | None = None
    e_f_div: float | None = None
    e_f2int: float | None = None
    e_int2fp: float | None = None
    e_intdq_cmp: float | None = None
    e_intq_add: float | None = None
    # M3: tool-gap tier (retention, flash)
    p_ret_DRAM: float | None = None         # W per GB of DRAM holding KV during a gap (self-refresh)
    gap_dram_mode: float | None = None      # 0 = awake (P_precharge_static_DRAM in gaps), 1 = pasr (p_ret_DRAM per GB)
    BW_flash_rd: float | None = None        # B/s
    BW_flash_wr: float | None = None        # B/s
    a_rd: float | None = None               # s, fixed latency per flash reload
    a_wr: float | None = None               # s, fixed latency per flash save
    e_flash_rd: float | None = None         # J/byte (default: e_ssd under the scenario)
    e_flash_wr: float | None = None         # J/byte (default: e_ssd under the scenario)
    P_flash_active: float | None = None     # W while flash reads/writes (0 = folded into e_flash)
    DRAM_KV_budget: float | None = None     # bytes of DRAM the KV may use (inf = unbounded)

    def codec_op_energy(self) -> dict[str, float]:
        return {k: getattr(self, k) for k in CODEC_OP_KEYS}


CODEC_OP_KEYS = ("e_bit_op", "e_f_cmp", "e_f_mul", "e_f_add", "e_f_div", "e_f2int", "e_int2fp",
                 "e_intdq_cmp", "e_intq_add")
PARAM_NAMES = tuple(f.name for f in fields(SimParams))


def load_params(platform: str, sp_bytes: int = 0, scenario: str = "e_nominal",
                overrides: dict[str, float] | None = None) -> SimParams:
    """Collect the constants for one platform. Existing energy constants (DRAM/SRAM per byte, per FLOP,
    static power, SRAM leakage, codec op energies) come from E_CONST under the scenario; the rest from the SIM_* tables.
    overrides (name -> value) replace anything, e.g. from --set on the command line."""
    if platform not in SIM_PLATFORM:
        raise ValueError(f"Unknown platform '{platform}'. Known: {list(SIM_PLATFORM)}")
    if scenario not in SCENARIOS:
        raise ValueError(f"Unknown energy scenario '{scenario}'. Known: {list(SCENARIOS)}")
    vals: dict[str, float | None] = {}
    vals.update(SIM_GLOBAL)
    vals.update(SIM_PLATFORM[platform])
    vals.update(codec_op_energy(platform, scenario))   # stand-ins, see CODEC_OP_ENERGY in constants.py
    vals["e_per_b_moved_DRAM"] = energy_const("e_dram", scenario)   # known limitation - one value for all platforms
    vals["e_per_b_moved_SRAM"] = e_sram_per_byte(sp_bytes, scenario) if sp_bytes > 0 else None
    vals["e_per_flop"] = e_per_flop(platform, scenario)
    vals["P_static"] = p_static(platform, scenario)
    vals["P_leak_per_MB_SRAM"] = energy_const("p_leak_sram_per_MB", scenario)   # W per MB (10^6 B)
    dram = PLATFORM_DRAM[platform]                                              # ddr5 / gddr6
    vals["P_active_static_DRAM"] = energy_const(f"p_active_static_dram_{dram}", scenario)        # W, whole memory
    vals["P_precharge_static_DRAM"] = energy_const(f"p_precharge_static_dram_{dram}", scenario)  # W, whole memory
    vals["p_ret_DRAM"] = energy_const(f"p_ret_dram_{dram}", scenario)           # W per GB (10^9 B)
    vals["e_flash_rd"] = vals["e_flash_wr"] = energy_const("e_ssd", scenario)   # pure assumption; override with --set
    for name, value in (overrides or {}).items():
        if name not in PARAM_NAMES:
            raise ValueError(f"Unknown constant '{name}'. Settable names: {', '.join(PARAM_NAMES)}")
        vals[name] = float(value)
    if vals.get("BW_kv") is None:          # no fitted or set KV bandwidth: one DRAM bandwidth (spec: CPU rule)
        vals["BW_kv"] = vals.get("BW_DRAM")
    unknown = set(vals) - set(PARAM_NAMES)
    if unknown:
        raise ValueError(f"constants.py has simulator constants SimParams does not know: {sorted(unknown)}")
    if vals.get("gap_dram_mode") not in (0, 1):
        raise ValueError(f"gap_dram_mode must be 0 (awake) or 1 (pasr), got {vals.get('gap_dram_mode')}")
    return SimParams(**vals)


def p_ret_eff(prm: SimParams) -> float:
    """DRAM retention power per GB actually charged in gaps: p_ret_DRAM * gap_dram_mode.
    Computed per call; the p_ret_DRAM constant itself is never changed.
    0 in awake mode (holding KV costs nothing beyond P_precharge_static_DRAM); p_ret_DRAM in pasr mode."""
    return prm.p_ret_DRAM * prm.gap_dram_mode


def gap_background_power(prm: SimParams) -> float:
    """DRAM background power while the DRAM sits idle in a tool gap, paid by every policy:
    P_precharge_static_DRAM in awake mode, 0 in pasr. Charged for g - t_move (time with no DRAM transfers);
    transfers inside the gap are charged at active_background_power() by the gap policy."""
    return prm.P_precharge_static_DRAM * (1 - prm.gap_dram_mode)


def active_background_power(prm: SimParams) -> float:
    """Background power while the DRAM is active outside the chunk loop (GATE write-back / refill,
    EVICT transfers, exposed reload): P_active_static_DRAM + P_static (SRAM leakage is added separately)."""
    return prm.P_active_static_DRAM + prm.P_static


###################################################################################
#   POLICIES
###################################################################################
POLICY_NAMES = ("B0", "B1", "P", "P-M1", "P-M2", "P-M3", "CAL")
P_GAP_POLICY = "m3"     # M3 tier controller (TierController); P-M3 uses "keep"


@dataclass(frozen=True)
class PolicyConfig:
    name: str
    R_mode: str            # "trace": reuse cached_tokens, 0 on step 1 (B1, P); "zero": R = 0 every step (B0);
                           # "trace_all": cached_tokens on every step incl. step 1 (CAL)
    sp_bytes: int          # scratchpad size. 0 for B0, B1, P-M1, CAL
    use_codec: bool        # True: r from the trace's kv_type. False: f16 KV, r = 1 (B0, B1, P-M2)
    gap_policy: str        # key into GAP_POLICIES
    sw_codec: bool         # software (True) or hardware (False) codec
    fused_kernel: bool     # True: new KV kept on chip (no reread). False: reread (llama.cpp)
    chunk: int = DEFAULT_N_UBATCH

    @property
    def reread_hot_kv(self) -> int:
        return 0 if self.fused_kernel else 1


def make_policy(name: str, sp_bytes: int = 0, sw_codec: bool = False, fused_kernel: bool = True,
                chunk: int = DEFAULT_N_UBATCH, gap_policy: str | None = None, use_codec: bool | None = None) -> PolicyConfig:
    """Build one of the spec's policies. sp_bytes is ignored (forced to 0) for policies without a
    scratchpad. sw_codec / fused_kernel / chunk are global settings shared by every policy, except CAL,
    which is fixed to the calibration setup (B1 + trace codec, SW codec, no fused kernel)."""
    #           R_mode   has_SP  codec  gap
    table = {
        "B0":   ("zero",  False, False, "drop"),
        "B1":   ("trace", False, False, "keep"),
        "P":    ("trace", True,  True,  P_GAP_POLICY),
        "P-M1": ("trace", False, True,  P_GAP_POLICY),
        "P-M2": ("trace", True,  False, P_GAP_POLICY),
        "P-M3": ("trace", True,  True,  "keep"),
        "CAL":  ("trace_all", False, True, "keep"),
    }
    if name not in table:
        raise ValueError(f"Unknown policy '{name}'. Choose from {POLICY_NAMES}")
    R_mode, has_sp, codec, gap = table[name]
    if use_codec is not None:
        codec = use_codec
    if sp_bytes < 0:
        raise ValueError("sp_bytes must be >= 0")
    if not has_sp and sp_bytes > 0:
        warnings.warn(f"{name} has no scratchpad: SP_bytes forced to 0 (got {sp_bytes})")
    if name == "CAL":
        sw_codec, fused_kernel, codec = True, False, True
    if chunk < 1:
        raise ValueError("chunk must be >= 1")
    return PolicyConfig(name=name, R_mode=R_mode, sp_bytes=sp_bytes if has_sp else 0, use_codec=codec,
                        gap_policy=gap_policy or gap, sw_codec=sw_codec, fused_kernel=fused_kernel, chunk=chunk)


def required_params(policy: PolicyConfig, uses_codec: bool, holds_kv: bool = True,
                    uses_m3: bool = False) -> list[str]:
    """Constants this policy actually touches. uses_codec: some step runs with r != 1.
    holds_kv: KV survives tool gaps (any gap policy but drop) -> DRAM retention. uses_m3: TierController."""
    need = ["BW_DRAM", "BW_kv", "e_per_b_moved_DRAM", "compute_rate", "attn_rate",
            "e_per_flop", "P_static",
            "P_active_static_DRAM", "P_precharge_static_DRAM", "gap_dram_mode"]
    if holds_kv:
        need += ["p_ret_DRAM"]
    if uses_m3:
        need += list(M3_PARAMS)
    if policy.sp_bytes > 0:
        need += ["BW_SRAM", "e_per_b_moved_SRAM", "P_leak_per_MB_SRAM"]
    if uses_codec:
        need += list(CODEC_OP_KEYS)
        need += ["E_SW_OVERHEAD", "C_eff"] if policy.sw_codec else ["E_HW_OVERHEAD", "T_codec_tuner"]
    return need


def check_params(params: SimParams, policy: PolicyConfig, platform: str, uses_codec: bool,
                 holds_kv: bool = True, uses_m3: bool = False) -> None:
    missing = [n for n in required_params(policy, uses_codec, holds_kv, uses_m3) if getattr(params, n) is None]
    if missing:
        raise MissingConstantError(
            f"Policy {policy.name} on platform '{platform}' needs constants that are blank in "
            f"model/constants.py: {', '.join(missing)}. Fill them in, or pass --set NAME=VALUE.")


def check_kv_format(fmt: KVFormat, model: ModelConfig) -> float:
    """Load-time checks on a KV format; returns r. r must match (b_q*g + b_meta)/(b_og*g)."""
    r = CODEC_RATIO[fmt.name]
    assert abs(r - (fmt.b_q * fmt.g + fmt.b_meta) / (model.b_og * fmt.g)) < 1e-6, f"r mismatch for {fmt.name}"
    assert fmt.g > 0 and (fmt.g & (fmt.g - 1)) == 0, f"group size {fmt.g} is not a power of 2"
    assert model.d_head % fmt.g == 0, f"group size {fmt.g} does not divide d_head {model.d_head}"
    return r


###################################################################################
#   M1: SRAM PREFIX SCRATCHPAD (per chunk)
###################################################################################
@dataclass(frozen=True)
class M1Chunk:
    t_SRAM: float
    t_DRAM: float
    energy: float          # KV movement energy only (J)
    b_kv_DRAM: float
    b_kv_SRAM: float
    b_kv_rd_SRAM: float
    b_kv_rd_DRAM: float
    b_kv_wr_SRAM: float
    b_kv_wr_DRAM: float


def m1_cost_chunk(T: int, S: int, n: int, M: int, kv_tok_bytes: float, reread_hot_kv: int,
                  BW_SRAM: float | None, BW_kv: float, e_SRAM: float | None, e_DRAM: float) -> M1Chunk:
    """KV traffic for one chunk of n new tokens on top of T cached tokens, S of them pinned in SRAM.
    KV DRAM time uses BW_kv (the KV bandwidth); weight traffic is added by the caller at BW_DRAM.
    The first min(T, M) tokens' KV lives in SRAM; the rest in DRAM. Writes happen before reads.
    BW_SRAM / e_SRAM may be None when M == 0 (no SRAM traffic)."""
    wr_sram_toks = min(n, M - S)
    b_kv_wr_SRAM = kv_tok_bytes * wr_sram_toks
    b_kv_wr_DRAM = kv_tok_bytes * (n - wr_sram_toks)
    reads = T + reread_hot_kv * n
    rd_sram_toks = min(reads, M)
    b_kv_rd_SRAM = kv_tok_bytes * rd_sram_toks
    b_kv_rd_DRAM = kv_tok_bytes * (reads - rd_sram_toks)

    b_kv_SRAM = b_kv_rd_SRAM + b_kv_wr_SRAM
    b_kv_DRAM = b_kv_rd_DRAM + b_kv_wr_DRAM
    t_SRAM = b_kv_SRAM / BW_SRAM if b_kv_SRAM > 0 else 0.0
    t_DRAM = b_kv_DRAM / BW_kv if b_kv_DRAM > 0 else 0.0
    e_SRAM_moved = b_kv_SRAM * e_SRAM if b_kv_SRAM > 0 else 0.0
    e_DRAM_moved = b_kv_DRAM * e_DRAM if b_kv_DRAM > 0 else 0.0
    return M1Chunk(t_SRAM, t_DRAM, e_SRAM_moved + e_DRAM_moved, b_kv_DRAM, b_kv_SRAM,
                   b_kv_rd_SRAM, b_kv_rd_DRAM, b_kv_wr_SRAM, b_kv_wr_DRAM)


###################################################################################
#   M2: KV CODEC (per chunk)
###################################################################################
@dataclass(frozen=True)
class M2Chunk:
    t_de: float
    t_en: float
    e_codec: float
    b_saved_sram: float
    b_saved_dram: float


M2_ZERO = M2Chunk(0.0, 0.0, 0.0, 0.0, 0.0)


def codec_bypassed(r: float) -> bool:
    """M2 rule: KV that is not quantized (r == 1) bypasses the codec, so none of its costs apply."""
    return abs(r - 1.0) < 1e-12


def codec_throughput(T_codec_tuner: float, BW_kv: float, b_og: float, r: float) -> float:
    """Hardware codec throughput T_codec (values/s) = T_codec_tuner * BW_kv / (b_og * r).
    b_og * r is compressed bytes per value (metadata included), so at T_codec_tuner = 1 the codec
    processes values exactly as fast as DRAM delivers compressed KV."""
    return T_codec_tuner * BW_kv / (b_og * r)


def encode_ops_per_value(g: int) -> float:
    """abs (bit) x2, compare, multiply (1 + 1/g), add, divide (1/g), FP->int, clamp. See M2 spec."""
    return 2 + 1 + (1 + 1 / g) + 1 + (1 / g) + 1 + 1


def decode_ops_per_value() -> float:
    """bit op (unpack), int add (offset), int->FP, FP multiply (scale)."""
    return 1 + 1 + 1 + 1


def codec_energy_per_value(g: int, op: dict[str, float]) -> tuple[float, float]:
    """(e_enc, e_dec) in J per value, before the HW/SW overhead factor."""
    e_enc = (2 * op["e_bit_op"] + op["e_f_cmp"] + (1 + 1 / g) * op["e_f_mul"] + op["e_f_add"]
             + (1 / g) * op["e_f_div"] + op["e_f2int"] + op["e_intdq_cmp"])
    e_dec = op["e_bit_op"] + op["e_intq_add"] + op["e_int2fp"] + op["e_f_mul"]
    return e_enc, e_dec


# Platforms whose software codec (llama.cpp) decodes the cached KV again for every query row of a pass,
# so values decoded per chunk = values_per_token * sum(L) instead of values read (M2 spec, Assumptions).
SW_CODEC_PER_ROW_PLATFORMS = frozenset({"cpu"})


def per_row_decode_values(vals_per_token: float, n: int, T: int) -> float:
    """Values the software codec decodes when every query row re-decodes the cache it attends to:
    vals_per_token * (n*T + n(n+1)/2), the same sum(L) as F_attn. n = 1 gives (T + 1) * vals_per_token."""
    return vals_per_token * (n * T + n * (n + 1) / 2)


def m2_cost_chunk(b_kv_rd_SRAM: float, b_kv_rd_DRAM: float, b_kv_wr_SRAM: float, b_kv_wr_DRAM: float, *,
                  r: float, g: int, b_og: float, sw_codec: bool, C_eff: float | None, T_codec: float | None,
                  op_energy: dict[str, float], E_overhead: float, platform: str | None = None,
                  n: int | None = None, T: int | None = None,
                  kv_tok_bytes_f16: float | None = None) -> M2Chunk:
    """Codec work for one chunk, from M1's compressed KV byte counts (pass 0 for SRAM without M1).
    Values = bytes / (b_og * r): r already includes the metadata. Encode on every write, decode on
    every read. SW time = ops / C_eff; HW time = values / T_codec.
    Software codec on a platform in SW_CODEC_PER_ROW_PLATFORMS (the CPU): the cache is decoded again for
    every query row, so val_de = (kv_tok_bytes_f16 / b_og) * (n*T + n(n+1)/2); needs platform, n, T (tokens
    cached before the chunk) and kv_tok_bytes_f16. DRAM bytes are unchanged (re-reads hit the CPU caches).
    Not quantized (r == 1): the data bypasses the codec and every cost is zero (M2 rule)."""
    if codec_bypassed(r):
        return M2_ZERO
    to_vals = 1 / (b_og * r)
    val_rd_sram, val_rd_dram = b_kv_rd_SRAM * to_vals, b_kv_rd_DRAM * to_vals
    val_wr_sram, val_wr_dram = b_kv_wr_SRAM * to_vals, b_kv_wr_DRAM * to_vals
    val_en = val_wr_sram + val_wr_dram
    val_de = val_rd_sram + val_rd_dram
    if sw_codec and platform in SW_CODEC_PER_ROW_PLATFORMS:
        if n is None or T is None or kv_tok_bytes_f16 is None:
            raise ValueError(f"software codec on '{platform}' needs n, T and kv_tok_bytes_f16 (per-row decode count)")
        val_de = per_row_decode_values(kv_tok_bytes_f16 / b_og, n, T)

    if sw_codec:
        t_de = decode_ops_per_value() * val_de / C_eff
        t_en = encode_ops_per_value(g) * val_en / C_eff
    else:
        t_de = val_de / T_codec
        t_en = val_en / T_codec

    e_enc, e_dec = codec_energy_per_value(g, op_energy)
    e_codec = E_overhead * (val_en * e_enc + val_de * e_dec)

    b_sram = b_kv_rd_SRAM + b_kv_wr_SRAM
    b_dram = b_kv_rd_DRAM + b_kv_wr_DRAM
    return M2Chunk(t_de, t_en, e_codec, b_sram / r - b_sram, b_dram / r - b_dram)


###################################################################################
#   BASE MODEL (per chunk)
###################################################################################
@dataclass(frozen=True)
class BaseChunk:
    flops: float
    t_wc: float          # weight matmuls: F_w / compute_rate
    t_attn: float        # attention over the context: F_attn / attn_rate
    e_compute: float

    @property
    def t_compute(self) -> float:
        return self.t_wc + self.t_attn


def base_cost_chunk(model: ModelConfig, T: int, n: int, compute_rate: float, attn_rate: float,
                    e_flop: float) -> BaseChunk:
    """Base model for n new tokens on top of T cached.
    F_w = 2*P*n;  F_attn = n_layers*n_h*4*d_head * sum(L for L = T+1 .. T+n)
    t_wc = F_w / compute_rate;  t_attn = F_attn / attn_rate;  t_compute = t_wc + t_attn
    e_compute = (F_w + F_attn) * e_per_flop."""
    f_w, f_attn = weight_flops(model, n), attn_flops(model, n, T)
    return BaseChunk(f_w + f_attn, f_w / compute_rate, f_attn / attn_rate, (f_w + f_attn) * e_flop)


# Platforms whose kernels run one after another (Trace Simulator step 5): the weight matmuls, then attention
# (KV reads, dequant, attention math), so their times add. Everywhere else the chunk's work overlaps (max).
SERIAL_COMBINE_PLATFORMS = frozenset({"cpu"})


def combine_time(t_wc: float, t_attn: float, t_dram_w: float, t_dram_kv: float, t_sram: float,
                 t_codec: float, sw_codec: bool, platform: str | None = None) -> float:
    """Chunk time (Trace Simulator step 5). t_codec = t_de + t_en.
    Overlapped (iGPU, RTX 4060), t_compute = t_wc + t_attn, t_DRAM = t_DRAM_w + t_DRAM_kv:
        HW codec: max(t_compute, t_DRAM, t_SRAM, t_codec)
        SW codec: max(t_compute + t_codec, t_DRAM, t_SRAM)
    Serial (CPU): t_w = max(t_wc, t_DRAM_w), t_kv = max(t_DRAM_kv, t_SRAM)
        HW codec: t_w + t_attn + max(t_kv, t_codec)
        SW codec: t_w + t_attn + t_kv + t_codec
    platform None is treated as overlapped."""
    if platform in SERIAL_COMBINE_PLATFORMS:
        t_w, t_kv = max(t_wc, t_dram_w), max(t_dram_kv, t_sram)
        if sw_codec:
            return t_w + t_attn + t_kv + t_codec
        return t_w + t_attn + max(t_kv, t_codec)
    t_compute, t_dram = t_wc + t_attn, t_dram_w + t_dram_kv
    if sw_codec:
        return max(t_compute + t_codec, t_dram, t_sram)
    return max(t_compute, t_dram, t_sram, t_codec)


###################################################################################
#   SHARED STEP HELPERS
###################################################################################
def reuse_point(step: int, cached_tokens: int, R_mode: str = "trace", first_of_task: bool = False,
                dropped: bool = False) -> int:
    """R: tokens whose KV is reused this step.
    "trace": the trace's cached_tokens, except 0 on a task's first step (each task starts cold: B1, P).
    "zero": 0 every step (B0).
    "trace_all": the trace's cached_tokens on every step, step 1 included (CAL only: llama-server keeps the
    system prompt cached between tasks, so calibration must reuse what the server actually reused)."""
    if R_mode == "zero" or dropped:
        return 0
    if R_mode == "trace_all":
        return int(cached_tokens)
    if step == 1 or first_of_task:
        return 0
    return int(cached_tokens)


def step_chunks(P_new: int, out_tokens: int, c: int):
    """Yield (n, tag) for every forward pass of one agent step: prefill chunks, then G_tok - 1 decodes."""
    for i in range(math.ceil(P_new / c)):
        yield min(c, P_new - i * c), "prefill"
    for _ in range(max(0, out_tokens - 1)):
        yield 1, "decode"


def scratchpad_tokens(sp_bytes: int, kv_tok_bytes: float) -> int:
    """M = floor(SP_bytes / kv_tok_bytes)."""
    return math.floor(sp_bytes / kv_tok_bytes) if sp_bytes > 0 else 0


###################################################################################
#   STANDALONE PER-STEP FUNCTIONS (testing only; the coordinator uses the per-chunk functions)
###################################################################################
def m1_step_cost(step: int, ctx_tokens: int, cached_tokens: int, out_tokens: int, S_start: int, *,
                 model: ModelConfig, r: float, c: int, sp_bytes: int, fused_kernel: bool,
                 BW_SRAM: float | None, BW_DRAM: float, e_SRAM: float | None, e_DRAM: float,
                 BW_kv: float | None = None) -> tuple[dict, int]:
    """M1 on its own for one step, with weight traffic per forward pass. Returns (totals, S_start for next step).
    KV DRAM traffic uses BW_kv (None: BW_DRAM); weights use BW_DRAM."""
    BW_kv = BW_DRAM if BW_kv is None else BW_kv
    kv_tok = model.kv_tok_bytes_f16 * r
    M = scratchpad_tokens(sp_bytes, kv_tok)
    reread = 0 if fused_kernel else 1
    R = reuse_point(step, cached_tokens)
    P_new = max(1, ctx_tokens - R)
    T = ctx_tokens - P_new
    S = min(T, S_start)
    tot = dict.fromkeys(("t_SRAM", "t_DRAM", "energy", "b_DRAM", "b_SRAM", "b_kv_rd_SRAM", "b_kv_rd_DRAM",
                         "b_kv_wr_SRAM", "b_kv_wr_DRAM"), 0.0)
    for n, _tag in step_chunks(P_new, out_tokens, c):
        ch = m1_cost_chunk(T, S, n, M, kv_tok, reread, BW_SRAM, BW_kv, e_SRAM, e_DRAM)
        tot["t_SRAM"] += ch.t_SRAM
        tot["t_DRAM"] += ch.t_DRAM + model.weights_bytes / BW_DRAM
        tot["energy"] += ch.energy + model.weights_bytes * e_DRAM
        tot["b_DRAM"] += ch.b_kv_DRAM + model.weights_bytes
        tot["b_SRAM"] += ch.b_kv_SRAM
        for k in ("b_kv_rd_SRAM", "b_kv_rd_DRAM", "b_kv_wr_SRAM", "b_kv_wr_DRAM"):
            tot[k] += getattr(ch, k)
        T += n
        S = min(T, M)
    return tot, S


def m2_step_cost(step: int, ctx_tokens: int, cached_tokens: int, out_tokens: int, *,
                 model: ModelConfig, fmt: KVFormat, c: int, fused_kernel: bool, sw_codec: bool,
                 C_eff: float | None, T_codec_tuner: float | None, BW_kv: float | None,
                 op_energy: dict[str, float], E_overhead: float, platform: str | None = None) -> dict:
    """M2 on its own for one step (no M1: all KV in DRAM).
    HW codec: T_codec = T_codec_tuner * BW_kv / (b_og * r). SW codec: T_codec_tuner, BW_kv unused.
    Not quantized (r == 1): the codec is bypassed and every total is zero (M2 rule)."""
    r = fmt.codec_ratio(model.b_og)
    tot = dict.fromkeys(("t_de", "t_en", "e_codec", "b_saved_sram", "b_saved_dram"), 0.0)
    if codec_bypassed(r):
        return tot
    T_codec = None if sw_codec else codec_throughput(T_codec_tuner, BW_kv, model.b_og, r)
    kv_tok = model.kv_tok_bytes_f16 * r
    reread = 0 if fused_kernel else 1
    R = reuse_point(step, cached_tokens)
    P_new = max(1, ctx_tokens - R)
    T = ctx_tokens - P_new
    for n, _tag in step_chunks(P_new, out_tokens, c):
        ch = m2_cost_chunk(0.0, (T + reread * n) * kv_tok, 0.0, n * kv_tok, r=r, g=fmt.g, b_og=model.b_og,
                           sw_codec=sw_codec, C_eff=C_eff, T_codec=T_codec, op_energy=op_energy,
                           E_overhead=E_overhead, platform=platform, n=n, T=T,
                           kv_tok_bytes_f16=model.kv_tok_bytes_f16)
        for k in tot:
            tot[k] += getattr(ch, k)
        T += n
    return tot


###################################################################################
#   M3 HOOK: GAP POLICIES
###################################################################################
@dataclass
class GapContext:
    """State at the end of step k, handed to the gap policy (before gap k starts)."""
    task_id: str
    step: int
    tool_name: str
    tool_gap_ms: float           # actual gap (an oracle predictor may read it; a real one must not)
    T_end: int                   # tokens with KV after step k (= ctx_tokens + out_tokens - 1)
    S: int                       # pinned tokens in SRAM (no DRAM copy)
    M: int                       # scratchpad capacity in tokens
    kv_tok_bytes: float          # compressed KV bytes per token
    sp_bytes: int
    platform: str
    params: SimParams
    cold_prefill_cost: Callable[[int], tuple[float, float]]   # n tokens -> (seconds, joules) from empty cache


@dataclass
class GapOutcome:
    """What gap k did, charged on step k+1. Energies in J, times in s, bytes in B."""
    e_gap_kv: float = 0.0             # KV-dependent gap energy (SRAM leakage if retained, DRAM retention,
                                      # write-back, flash moves and the active DRAM background during them).
                                      # The coordinator adds the idle gap background
                                      # P_precharge_static_DRAM * (g - t_move) * (1 - gap_dram_mode) on top.
    t_move: float = 0.0               # time inside the gap with DRAM transfers (GATE write-back, EVICT
                                      # write / reload); excluded from the precharge background
    kv_bytes_held_dram: float = 0.0   # KV bytes resident in DRAM during the gap
    kv_byte_s: float | None = None    # KV byte-seconds of the gap; None -> kv_bytes_held_dram * g
    drop_kv: bool = False             # next step re-prefills everything (R = 0, S_start = 0)
    s_start: int | None = None        # override pinned tokens for the next step (e.g. SRAM gated -> 0).
                                      # The coordinator then refills SRAM up to min(T, M) before the first
                                      # chunk (DRAM read + SRAM write, tallied as reload, time on TTFT).
    t_exposed: float = 0.0            # reload latency not hidden by the gap; lands on TTFT
    b_reload_dram: float = 0.0        # write-back / refill / prefetch traffic, tallied as "reload"
    b_reload_sram: float = 0.0
    b_flash_rd: float = 0.0
    b_flash_wr: float = 0.0
    decision: str = ""                # short label for the CSV, e.g. "KEEP", "DROP", "RETAIN+EVICT"
    log: dict = field(default_factory=dict)   # extra per-gap columns (g_hat, D1, D2, ...): written as gap_<key>


class GapPolicy:
    """Interface for M3. decide() runs at the end of step k with only what is known then;
    apply() runs when step k+1 is costed, with the actual gap and step k+1's cached_tokens."""
    name = "base"

    def reset_task(self) -> None:
        """Called at the start of every task (e.g. to clear per-task state; keep cross-task predictors)."""

    def decide(self, ctx: GapContext):
        raise NotImplementedError

    def apply(self, decision, ctx: GapContext, g_s: float, next_cached_tokens: int) -> GapOutcome:
        raise NotImplementedError


def sram_leak_power(params: SimParams, sp_bytes: int) -> float:
    """Scratchpad leakage power (W): P_leak_per_MB_SRAM * SP_bytes / 10^6."""
    return params.P_leak_per_MB_SRAM * sp_bytes / 1e6 if sp_bytes > 0 else 0.0


class KeepGap(GapPolicy):
    """B1 gap behaviour (and P-M3): KV stays put through the gap. Pinned SRAM keeps leaking; DRAM KV pays
    retention p_ret_DRAM per GB held, pasr mode only (spec: B1 must pay retention too, or the comparison
    with P is unfair). In awake mode the KV costs nothing extra; the coordinator charges P_precharge_static_DRAM."""
    name = "keep"

    def decide(self, ctx: GapContext):
        return "KEEP"

    def apply(self, decision, ctx: GapContext, g_s: float, next_cached_tokens: int) -> GapOutcome:
        held = ctx.kv_tok_bytes * (ctx.T_end - ctx.S)
        e = sram_leak_power(ctx.params, ctx.sp_bytes) * g_s + p_ret_eff(ctx.params) * (held / 1e9) * g_s
        return GapOutcome(e_gap_kv=e, kv_bytes_held_dram=held, decision="KEEP")


class DropGap(GapPolicy):
    """B0 gap behaviour: all KV discarded at the end of every step; the next step re-prefills everything.
    Nothing is held, so no KV gap energy (an empty scratchpad is assumed gated). In awake mode the
    coordinator still charges the gap background P_precharge_static_DRAM * g (spec: B0 gap energy)."""
    name = "drop"

    def decide(self, ctx: GapContext):
        return "DROP"

    def apply(self, decision, ctx: GapContext, g_s: float, next_cached_tokens: int) -> GapOutcome:
        return GapOutcome(drop_kv=True, s_start=0, decision="DROP")


GAP_POLICIES: dict[str, Callable[[], GapPolicy]] = {"keep": KeepGap, "drop": DropGap}


def register_gap_policy(name: str, factory: Callable[[], GapPolicy]) -> None:
    GAP_POLICIES[name] = factory


###################################################################################
#   M3: TOOL-GAP TIER CONTROLLER
###################################################################################
M3_POLICY_NAMES = ("m3", "m3_oracle")
M3_PARAMS = ("p_ret_DRAM", "BW_flash_rd", "BW_flash_wr", "a_rd", "a_wr", "e_flash_rd", "e_flash_wr",
             "P_flash_active", "DRAM_KV_budget")
D1_CHOICES = ("RETAIN", "GATE")
D2_CHOICES = ("KEEP", "EVICT", "DROP")


@dataclass
class M3Plan:
    """What decide() chose for gap k, plus the numbers apply() needs. Built at the end of step k."""
    d1: str                 # "RETAIN", "GATE" or "NONE" (no pinned tokens / no scratchpad)
    d2: str                 # "KEEP", "EVICT" or "DROP"
    g_hat: float            # predicted gap (s)
    B_sram: float           # pinned KV bytes (no DRAM copy, M1 assumption)
    B: float                # KV bytes D2 decides about (DRAM part, + SRAM part if gated)
    t_w: float = 0.0        # EVICT: DRAM -> flash time (s)
    t_r: float = 0.0        # EVICT: flash -> DRAM time (s)
    margin: float = 0.0     # EVICT: safety margin on reload start (s)
    est: dict = field(default_factory=dict)   # estimated energy / penalty of every option (logged)


class TierController(GapPolicy):
    """M3: per gap, decide where the idle KV waits (spec 'M3 (Tier controller)').

    D1 (SRAM tier): RETAIN the S pinned tokens (leaks) or GATE (write back to DRAM, power the
                    scratchpad off, the coordinator refills it before step k+1's first chunk).
    D2 (DRAM tier): KEEP (DRAM retention energy), EVICT to flash and prefetch back before step k+1,
                    or DROP (step k+1 re-prefills everything).

    Gap length is predicted per tool with an EWMA (or the actual gap, predictor="oracle").
    Estimates in decide() use the same cost formulas the coordinator / apply() charge, so the
    controller chooses on the numbers it is billed with.

    DRAM power: while data moves (GATE write-back / refill, EVICT write / reload, exposed reload) the DRAM is
    active and pays P_active_static_DRAM + P_static; retention p_ret_DRAM applies only while the KV sits idle in
    DRAM; the coordinator charges P_precharge_static_DRAM (awake mode) for the idle rest of the gap, g - t_move.
    EVICT reload start: t_s_eff = min(t_s, g), so a request that arrives early starts the reload at once.
    Predictor: the first gap seen for a tool sets gap_pred = g; the EWMA applies from the second gap on.

    Implementation notes:
      * DROP discards both tiers, so it overrides D1 (no write-back, no leakage).
      * Tool names are lower-cased for the predictor (the harness writes the model's spelling).
      * Aborted EVICT also charges P_flash_active * g (0 by default), the same as a completed one.
    """

    def __init__(self, predictor: str = "ewma", alpha: float = 0.5, g0: float = 0.0,
                 margin_frac: float = 0.1, slack: float = 0.0,
                 force_d1: str | None = None, force_d2: str | None = None):
        if predictor not in ("ewma", "oracle"):
            raise ValueError("predictor must be 'ewma' or 'oracle'")
        if not 0 < alpha <= 1:
            raise ValueError("alpha must be in (0, 1]")
        if force_d1 not in (None, *D1_CHOICES) or force_d2 not in (None, *D2_CHOICES):
            raise ValueError(f"force_d1 in {D1_CHOICES}, force_d2 in {D2_CHOICES}")
        self.predictor, self.alpha, self.g0 = predictor, alpha, g0
        self.margin_frac, self.slack = margin_frac, slack
        self.force_d1, self.force_d2 = force_d1, force_d2
        self.gap_pred: dict[str, float] = {}
        self.n_seen: dict[str, int] = {}

    @property
    def name(self) -> str:
        n = "m3_oracle" if self.predictor == "oracle" else "m3"
        knobs = []
        if self.predictor == "ewma" and self.alpha != 0.5:
            knobs.append(f"a={self.alpha:g}")
        if self.predictor == "ewma" and self.g0 != 0.0:
            knobs.append(f"g0={self.g0:g}")
        if self.margin_frac != 0.1:
            knobs.append(f"m={self.margin_frac:g}")
        if self.slack != 0.0:
            knobs.append(f"slack={self.slack:g}")
        if self.force_d1 or self.force_d2:
            knobs.append(f"force={self.force_d1 or '*'}+{self.force_d2 or '*'}")
        return n + (f"({','.join(knobs)})" if knobs else "")

    def reset_task(self) -> None:
        """The gap predictor is kept across tasks (tools behave the same in every task)."""

    # ---- predictor -----------------------------------------------------------------
    @staticmethod
    def _key(tool: str) -> str:
        return str(tool).strip().lower()

    def predict(self, ctx: GapContext) -> float:
        if self.predictor == "oracle":
            return ctx.tool_gap_ms / 1000
        return self.gap_pred.get(self._key(ctx.tool_name), self.g0)

    def update(self, tool: str, g: float) -> None:
        k = self._key(tool)
        if self.n_seen.get(k, 0) == 0:
            self.gap_pred[k] = g                 # first observation: no prior to average with
        else:
            self.gap_pred[k] = self.alpha * g + (1 - self.alpha) * self.gap_pred[k]
        self.n_seen[k] = self.n_seen.get(k, 0) + 1

    # ---- shared cost pieces (used by decide() for estimates and apply() for charges) ----
    @staticmethod
    def _leak(ctx: GapContext) -> float:
        return sram_leak_power(ctx.params, ctx.sp_bytes)

    @staticmethod
    def _retain_dram(prm: SimParams, B: float, t: float) -> float:
        return p_ret_eff(prm) * (B / 1e9) * t        # 0 in awake mode (spec: p_ret_DRAM * gap_dram_mode)

    @staticmethod
    def _sram_move_time(prm: SimParams, B_sram: float) -> float:
        """Time to move B_sram between SRAM and DRAM; reads and writes overlap, so the slower sets it.
        Same for the GATE write-back (t_wb) and the refill (t_refill). KV traffic: DRAM side at BW_kv."""
        return max(B_sram / prm.BW_kv, B_sram / prm.BW_SRAM) if B_sram > 0 else 0.0

    def _writeback_energy(self, ctx: GapContext, B_sram: float) -> float:
        """GATE now: read the pinned KV out of SRAM, write it to DRAM, plus background power during t_wb."""
        prm = ctx.params
        t_wb = self._sram_move_time(prm, B_sram)
        P_bg = self._leak(ctx) + active_background_power(prm)
        return B_sram * (prm.e_per_b_moved_SRAM + prm.e_per_b_moved_DRAM) + P_bg * t_wb

    def _refill_estimate(self, ctx: GapContext, B_sram: float) -> float:
        """GATE at step k+1: mirrors TraceSimulator._refill (DRAM read + SRAM write + background power)."""
        prm = ctx.params
        t = self._sram_move_time(prm, B_sram)
        P_bg = self._leak(ctx) + active_background_power(prm)
        return B_sram * (prm.e_per_b_moved_DRAM + prm.e_per_b_moved_SRAM) + P_bg * t

    @staticmethod
    def _evict_times(prm: SimParams, B: float) -> tuple[float, float]:
        return prm.a_wr + B / prm.BW_flash_wr, prm.a_rd + B / prm.BW_flash_rd

    @staticmethod
    def _evict_move_energy(prm: SimParams, B: float) -> float:
        """DRAM -> flash and flash -> DRAM, per byte."""
        return B * (prm.e_per_b_moved_DRAM + prm.e_flash_wr) + B * (prm.e_flash_rd + prm.e_per_b_moved_DRAM)

    # ---- decide: end of step k, only what is known then ------------------------------
    def decide(self, ctx: GapContext) -> M3Plan:
        prm = ctx.params
        g_hat = self.predict(ctx)
        B_sram = ctx.kv_tok_bytes * ctx.S
        B_dram = ctx.kv_tok_bytes * (ctx.T_end - ctx.S)
        est: dict[str, float] = {}

        # D1: SRAM tier
        if ctx.S <= 0 or ctx.sp_bytes <= 0:
            d1 = "NONE"
        else:
            E_retain = self._leak(ctx) * g_hat
            E_gate = self._writeback_energy(ctx, B_sram) + self._refill_estimate(ctx, B_sram)
            est.update(E_retain=E_retain, E_gate=E_gate)
            d1 = self.force_d1 or ("GATE" if E_gate < E_retain else "RETAIN")
        B = B_dram + (B_sram if d1 == "GATE" else 0.0)

        # D2: DRAM tier. Each option -> (energy, penalty) or None if infeasible.
        opts: dict[str, tuple[float, float] | None] = {}
        keep_ok = B <= prm.DRAM_KV_budget
        opts["KEEP"] = (self._retain_dram(prm, B, g_hat), 0.0) if keep_ok else None

        margin = self.margin_frac * g_hat
        t_w, t_r = self._evict_times(prm, B) if B > 0 else (0.0, 0.0)
        E_evict = (self._evict_move_energy(prm, B) + active_background_power(prm) * (t_w + t_r)
                   + prm.P_flash_active * (t_w + t_r))     # DRAM active during transfers
        evict_fits = B > 0 and t_w + t_r + margin <= g_hat
        opts["EVICT"] = (E_evict, 0.0) if evict_fits else None

        t_pf, E_pf = ctx.cold_prefill_cost(ctx.T_end)
        opts["DROP"] = (E_pf, t_pf)
        est.update(E_keep=opts["KEEP"][0] if opts["KEEP"] else float("nan"), E_evict=E_evict,
                   E_drop=E_pf, t_drop=t_pf, t_w=t_w, t_r=t_r)

        if self.force_d2:
            d2 = self.force_d2
        else:
            ok = {k: v for k, v in opts.items() if v is not None and v[1] <= self.slack}
            if ok:
                d2 = min(ok, key=lambda k: ok[k][0])
            else:   # only when KEEP is over budget: least latency between EVICT (late reload) and DROP
                pen_evict = max(0.0, t_w + t_r + margin - g_hat) if B > 0 else float("inf")
                d2 = "EVICT" if pen_evict <= t_pf else "DROP"
        if d2 == "DROP":
            d1 = "NONE" if d1 == "NONE" else "GATE"   # everything is discarded; nothing stays powered
        return M3Plan(d1=d1, d2=d2, g_hat=g_hat, B_sram=B_sram, B=B, t_w=t_w, t_r=t_r, margin=margin, est=est)

    # ---- apply: when step k+1 is costed, with the actual gap ---------------------------
    def apply(self, plan: M3Plan, ctx: GapContext, g_s: float, next_cached_tokens: int) -> GapOutcome:
        prm, o = ctx.params, GapOutcome()
        e = 0.0
        t_exposed = 0.0
        t_move = 0.0

        if plan.d2 == "DROP":
            o.drop_kv, o.s_start = True, 0
            o.kv_bytes_held_dram, o.kv_byte_s = 0.0, 0.0
        else:
            # D1
            if plan.d1 == "RETAIN":
                e += self._leak(ctx) * g_s
            elif plan.d1 == "GATE":
                e += self._writeback_energy(ctx, plan.B_sram)
                t_move += self._sram_move_time(prm, plan.B_sram)   # t_wb
                o.b_reload_sram += plan.B_sram          # read out of SRAM
                o.b_reload_dram += plan.B_sram          # written to DRAM
                o.s_start = 0                           # coordinator refills SRAM before step k+1
            B = plan.B
            # D2
            if plan.d2 == "KEEP" or B <= 0:
                e += self._retain_dram(prm, B, g_s)
                o.kv_bytes_held_dram, o.kv_byte_s = B, B * g_s
            elif g_s < plan.t_w:                        # EVICT aborted: gap ended mid-write
                partial = min(B, prm.BW_flash_wr * max(0.0, g_s - prm.a_wr))
                # DRAM is read for the whole gap: active background, no retention
                e += (partial * (prm.e_per_b_moved_DRAM + prm.e_flash_wr) + active_background_power(prm) * g_s
                      + prm.P_flash_active * g_s)
                t_move += g_s
                o.b_flash_wr, o.b_reload_dram = partial, partial
                o.kv_bytes_held_dram, o.kv_byte_s = B, B * g_s
            else:                                       # EVICT completed
                t_s = max(plan.t_w, plan.g_hat - plan.t_r - plan.margin)   # planned reload start
                t_s_eff = min(t_s, g_s)                 # next request arrived early -> start now
                t_exposed = max(0.0, t_s_eff + plan.t_r - g_s)
                idle_in_dram = max(0.0, g_s - t_s_eff - plan.t_r)          # reloaded, waiting for step k+1
                resident = plan.t_w + (g_s - t_s_eff)                      # KV bytes in DRAM (for KV byte-s)
                e += (self._evict_move_energy(prm, B)
                      + active_background_power(prm) * (plan.t_w + plan.t_r)   # DRAM active during transfers
                      + prm.P_flash_active * (plan.t_w + plan.t_r)
                      + self._retain_dram(prm, B, idle_in_dram))
                if plan.d1 == "RETAIN":                 # scratchpad still powered while the reload finishes
                    e += self._leak(ctx) * t_exposed
                t_move += plan.t_w + min(plan.t_r, g_s - t_s_eff)
                o.b_flash_wr, o.b_flash_rd = B, B
                o.b_reload_dram = o.b_reload_dram + 2 * B   # DRAM read on the way out, write on the way back
                o.kv_bytes_held_dram, o.kv_byte_s = B, B * resident

        o.e_gap_kv, o.t_exposed, o.t_move = e, t_exposed, t_move
        o.decision = f"{plan.d1}+{plan.d2}"
        wasted = max(0, ctx.T_end - next_cached_tokens) * ctx.kv_tok_bytes if plan.d2 != "DROP" else 0.0
        o.log = {"g_hat_ms": plan.g_hat * 1e3, "d1": plan.d1, "d2": plan.d2, "B_sram": plan.B_sram,
                 "B": plan.B, "t_exposed_ms": t_exposed * 1e3, "t_move_ms": t_move * 1e3, "e_kv_mJ": e * 1e3, "wasted_bytes": wasted,
                 **{f"est_{k}": v for k, v in plan.est.items()}}
        if self.predictor == "ewma":
            self.update(ctx.tool_name, g_s)
        return o


def make_gap_policy(name: str, **knobs) -> GapPolicy:
    """Build a gap policy by name. knobs go to TierController (ignored by keep / drop)."""
    if name == "m3":
        return TierController(**knobs)
    if name == "m3_oracle":
        return TierController(predictor="oracle", **{k: v for k, v in knobs.items() if k not in ("alpha", "g0")})
    if name not in GAP_POLICIES:
        raise ValueError(f"Unknown gap policy '{name}'. Registered: {list(GAP_POLICIES)}")
    return GAP_POLICIES[name]()


GAP_POLICIES["m3"] = TierController
GAP_POLICIES["m3_oracle"] = lambda: TierController(predictor="oracle")


###################################################################################
#   COORDINATOR
###################################################################################
ACC_KEYS = ("t", "e", "e_compute", "e_mem", "e_codec", "e_leak", "b_dram_total", "b_dram_kv", "b_sram_kv",
            "kv_byte_s", "t_compute", "t_dram", "t_sram", "t_codec", "b_saved_dram", "b_saved_sram", "flops")


def _zero_acc() -> dict[str, float]:
    return dict.fromkeys(ACC_KEYS, 0.0)


@dataclass
class _StepFormat:
    fmt: KVFormat
    r: float
    kv_tok_bytes: float
    M: int


class TraceSimulator:
    """Runs one policy over a trace. run() returns (steps_df, tasks_df)."""

    def __init__(self, policy: PolicyConfig, scenario: str = "e_nominal",
                 overrides: dict[str, float] | None = None, model: ModelConfig = LLAMA_3B,
                 gap_policy: GapPolicy | None = None, check: bool = True, tag: str = ""):
        self.policy = policy
        self.scenario = scenario
        self.overrides = dict(overrides or {})
        self.model = model
        if gap_policy is None:
            if policy.gap_policy not in GAP_POLICIES:
                raise ValueError(f"Unknown gap policy '{policy.gap_policy}'. Registered: {list(GAP_POLICIES)}")
            gap_policy = GAP_POLICIES[policy.gap_policy]()
        self.gap = gap_policy
        self.check = check
        self.tag = tag
        self._params: dict[str, SimParams] = {}

    # ---- setup -------------------------------------------------------------------
    @property
    def run_id(self) -> str:
        p = self.policy
        parts = [p.name, f"gap={self.gap.name}", f"sp={p.sp_bytes}", "sw" if p.sw_codec else "hw",
                 "fused" if p.fused_kernel else "reread", f"c={p.chunk}", self.scenario]
        parts += [f"{k}={v:g}" for k, v in sorted(self.overrides.items())]
        if self.tag:
            parts.append(self.tag)
        return "|".join(parts)

    def params_for(self, platform: str) -> SimParams:
        if platform not in self._params:
            self._params[platform] = load_params(platform, self.policy.sp_bytes, self.scenario, self.overrides)
        return self._params[platform]

    def step_format(self, kv_type: str) -> _StepFormat:
        fmt = KV_FORMATS[kv_type] if self.policy.use_codec else KV_FORMATS["f16"]
        r = check_kv_format(fmt, self.model)
        kv_tok = self.model.kv_tok_bytes_f16 * r
        return _StepFormat(fmt, r, kv_tok, scratchpad_tokens(self.policy.sp_bytes, kv_tok))

    def validate(self, trace: pd.DataFrame) -> None:
        """Fail early, naming every blank constant the run will need."""
        for platform, rows in trace.groupby("platform", sort=False):
            uses_codec = any(not codec_bypassed(self.step_format(k).r) for k in rows["kv_type"].unique())
            check_params(self.params_for(platform), self.policy, platform, uses_codec,
                         holds_kv=not isinstance(self.gap, DropGap), uses_m3=isinstance(self.gap, TierController))

    # ---- one forward pass ------------------------------------------------------------
    def _chunk(self, T: int, S: int, n: int, sf: _StepFormat, prm: SimParams,
               acc: dict[str, float], platform: str | None = None) -> tuple[int, int]:
        pol, W = self.policy, self.model.weights_bytes
        if self.check:
            assert S == min(T, sf.M), f"S invariant broken: S={S}, T={T}, M={sf.M}"

        # 1. M1: KV bytes per level
        m1 = m1_cost_chunk(T, S, n, sf.M, sf.kv_tok_bytes, pol.reread_hot_kv,
                           prm.BW_SRAM, prm.BW_kv, prm.e_per_b_moved_SRAM, prm.e_per_b_moved_DRAM)
        # 2. weights: streamed from DRAM once per forward pass (kept apart from M1's KV time for step 5)
        t_dram_w = W / prm.BW_DRAM
        t_dram = m1.t_DRAM + t_dram_w        # total DRAM time, reported in t_dram_ms
        e_mem = m1.energy + W * prm.e_per_b_moved_DRAM
        # 3. M2: codec work on M1's byte counts (skipped when r = 1)
        if not codec_bypassed(sf.r):          # r == 1: codec bypassed, no M2 costs (M2 rule)
            T_codec = None if pol.sw_codec else codec_throughput(prm.T_codec_tuner, prm.BW_kv,
                                                                  self.model.b_og, sf.r)
            m2 = m2_cost_chunk(m1.b_kv_rd_SRAM, m1.b_kv_rd_DRAM, m1.b_kv_wr_SRAM, m1.b_kv_wr_DRAM,
                               r=sf.r, g=sf.fmt.g, b_og=self.model.b_og, sw_codec=pol.sw_codec,
                               C_eff=prm.C_eff, T_codec=T_codec, op_energy=prm.codec_op_energy(),
                               E_overhead=prm.E_SW_OVERHEAD if pol.sw_codec else prm.E_HW_OVERHEAD,
                               platform=platform, n=n, T=T, kv_tok_bytes_f16=self.model.kv_tok_bytes_f16)
        else:
            m2 = M2_ZERO
        # 4. base model
        bc = base_cost_chunk(self.model, T, n, prm.compute_rate, prm.attn_rate, prm.e_per_flop)
        flops, t_comp, e_comp = bc.flops, bc.t_compute, bc.e_compute
        # 5. combine (overlapped on the GPUs, serial on the CPU)
        t_codec = m2.t_de + m2.t_en
        t = combine_time(bc.t_wc, bc.t_attn, t_dram_w, m1.t_DRAM, m1.t_SRAM, t_codec, pol.sw_codec, platform)
        # 6. leakage / static
        e_leak = (sram_leak_power(prm, pol.sp_bytes) + prm.P_active_static_DRAM + prm.P_static) * t
        # 7. chunk energy
        e = e_comp + e_mem + m2.e_codec + e_leak
        # 8. accumulate under the chunk's tag
        acc["t"] += t
        acc["e"] += e
        acc["e_compute"] += e_comp
        acc["e_mem"] += e_mem
        acc["e_codec"] += m2.e_codec
        acc["e_leak"] += e_leak
        acc["b_dram_total"] += m1.b_kv_DRAM + W
        acc["b_dram_kv"] += m1.b_kv_DRAM
        acc["b_sram_kv"] += m1.b_kv_SRAM
        acc["kv_byte_s"] += sf.kv_tok_bytes * (T - S) * t
        acc["t_compute"] += t_comp
        acc["t_dram"] += t_dram
        acc["t_sram"] += m1.t_SRAM
        acc["t_codec"] += t_codec
        acc["b_saved_dram"] += m2.b_saved_dram
        acc["b_saved_sram"] += m2.b_saved_sram
        acc["flops"] += flops
        # 9. advance state
        T += n
        return T, min(T, sf.M)

    def cold_prefill_cost(self, n_tokens: int, sf: _StepFormat, prm: SimParams,
                          platform: str | None = None) -> tuple[float, float]:
        """(seconds, joules) to prefill n_tokens from an empty cache. For M3's DROP estimate; no side effects."""
        acc, T, S = _zero_acc(), 0, 0
        for n, _tag in step_chunks(max(1, n_tokens), 1, self.policy.chunk):
            T, S = self._chunk(T, S, n, sf, prm, acc, platform)
        return acc["t"], acc["e"]

    def _refill(self, T: int, S: int, sf: _StepFormat, prm: SimParams) -> tuple[int, dict[str, float]]:
        """Refill the scratchpad before the first chunk when fewer than min(T, M) reused tokens are pinned
        (M3 gated or evicted the SRAM, or the trace reused more than the previous step left behind).
        The refill is its own step: read the missing pinned tokens' KV from DRAM, write it to SRAM,
        then S = min(T, M). Charged as reload traffic; its time lands on TTFT."""
        refill_toks = min(T, sf.M) - S
        z = {"t": 0.0, "e": 0.0, "b_dram": 0.0, "b_sram": 0.0}
        if refill_toks <= 0:
            return S, z
        b = sf.kv_tok_bytes * refill_toks
        t = max(b / prm.BW_kv, b / prm.BW_SRAM)
        P_bg = sram_leak_power(prm, self.policy.sp_bytes) + active_background_power(prm)
        e = b * prm.e_per_b_moved_DRAM + b * prm.e_per_b_moved_SRAM + P_bg * t
        return S + refill_toks, {"t": t, "e": e, "b_dram": b, "b_sram": b}

    # ---- trace loop --------------------------------------------------------------
    def run(self, trace: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        self.validate(trace)
        step_rows: list[dict] = []
        for task_id, rows in trace.groupby("task_id", sort=False):
            rows = rows.sort_values("step", kind="stable")
            if rows["step"].duplicated().any():
                raise ValueError(f"task {task_id}: duplicate step numbers")
            step_rows += self._run_task(str(task_id), list(rows.itertuples(index=False)))
        steps = pd.DataFrame(step_rows)
        return steps, summarize_tasks(steps)

    def _run_task(self, task_id: str, rows: list) -> list[dict]:
        pol, out = self.policy, []
        self.gap.reset_task()
        S_start = 0
        pending = None      # (GapContext, decision, g_s) for the gap after the previous step
        prev_T_end = None
        for i, row in enumerate(rows):
            prm = self.params_for(row.platform)
            sf = self.step_format(row.kv_type)
            ctx, out_toks = int(row.ctx_tokens), int(row.out_tokens)

            # ---- apply the previous gap's decision with the actual gap
            outcome, gap_bg_e, g_prev = None, 0.0, 0.0
            if pending is not None:
                gctx, decision, g_prev = pending
                outcome = self.gap.apply(decision, gctx, g_prev, int(row.cached_tokens))
                # idle part of the gap only (transfers are charged at active power by the gap policy)
                gap_bg_e = gap_background_power(prm) * max(0.0, g_prev - outcome.t_move)   # awake: whole DRAM; pasr: 0
                if outcome.s_start is not None:
                    S_start = outcome.s_start
                if outcome.drop_kv:
                    S_start = 0
            dropped = bool(outcome and outcome.drop_kv)

            if self.check and prev_T_end is not None and pol.R_mode in ("trace", "trace_all") and int(row.cached_tokens) > prev_T_end:
                warnings.warn(f"task {task_id} step {row.step}: cached_tokens {row.cached_tokens} > previous "
                              f"ctx_tokens + out_tokens - 1 = {prev_T_end}")

            # ---- this step
            R = reuse_point(int(row.step), int(row.cached_tokens), pol.R_mode, first_of_task=(i == 0),
                            dropped=dropped)
            P_new = max(1, ctx - R)
            T = ctx - P_new
            S = min(T, S_start)
            S_first = S
            S, refill = self._refill(T, S, sf, prm)
            acc = {"prefill": _zero_acc(), "decode": _zero_acc()}
            for n, tag in step_chunks(P_new, out_toks, pol.chunk):
                T, S = self._chunk(T, S, n, sf, prm, acc[tag], row.platform)
            S_start = S
            T_end = T
            prev_T_end = ctx + out_toks - 1

            # ---- decide the gap after this step
            tool = str(row.tool_name)
            g_s = float(row.tool_gap_ms) / 1000
            if tool in FINAL_TOOLS or i == len(rows) - 1:
                pending = None
            else:
                gctx = GapContext(task_id=task_id, step=int(row.step), tool_name=tool,
                                  tool_gap_ms=float(row.tool_gap_ms), T_end=T_end, S=S, M=sf.M,
                                  kv_tok_bytes=sf.kv_tok_bytes, sp_bytes=pol.sp_bytes, platform=row.platform,
                                  params=prm,
                                  cold_prefill_cost=lambda n, _sf=sf, _p=prm, _pl=row.platform:
                                      self.cold_prefill_cost(n, _sf, _p, _pl))
                pending = (gctx, self.gap.decide(gctx), g_s)

            out.append(self._step_row(task_id, row, sf, R, P_new, out_toks, S_first, S, T_end, acc, refill,
                                      outcome, gap_bg_e, g_prev))
        return out

    def _step_row(self, task_id, row, sf, R, P_new, out_toks, S_first, S_end, T_end, acc, refill, outcome,
                  gap_bg_e, g_prev) -> dict:
        pol, pre, dec = self.policy, acc["prefill"], acc["decode"]
        o = outcome or GapOutcome()
        t_exposed = o.t_exposed + refill["t"]     # unhidden reload + scratchpad refill, both before the first chunk
        e_gap = (o.e_gap_kv + gap_bg_e) if outcome else 0.0
        gap_kv_byte_s = (o.kv_byte_s if o.kv_byte_s is not None else o.kv_bytes_held_dram * g_prev) if outcome else 0.0
        prefill_ms, decode_ms = pre["t"] * 1e3, dec["t"] * 1e3
        both = {k: pre[k] + dec[k] for k in ACC_KEYS}

        r = {
            "run_id": self.run_id, "policy": pol.name, "gap_policy": self.gap.name,
            "platform": row.platform, "backend": getattr(row, "backend", ""), "kv_type": row.kv_type,
            "kv_sim": sf.fmt.name, "r": sf.r, "sp_bytes": pol.sp_bytes, "M_tokens": sf.M,
            "sw_codec": pol.sw_codec, "fused_kernel": pol.fused_kernel, "chunk": pol.chunk,
            "scenario": self.scenario,
            "overrides": ";".join(f"{k}={v:g}" for k, v in sorted(self.overrides.items())),
            "task_id": task_id, "step": int(row.step), "tool_name": row.tool_name,
            "tool_gap_ms": float(row.tool_gap_ms), "success": getattr(row, "success", ""),
            # tokens
            "ctx_tokens": int(row.ctx_tokens), "cached_tokens": int(row.cached_tokens), "R_used": R,
            "prefill_tokens": P_new, "out_tokens": out_toks, "decode_passes": max(0, out_toks - 1),
            "T_end": T_end, "S_start": S_first, "S_end": S_end,
            # time (ms)
            "prefill_ms": prefill_ms, "decode_ms": decode_ms, "t_exposed_ms": t_exposed * 1e3,
            "t_refill_ms": refill["t"] * 1e3,
            "ttft_ms": prefill_ms + t_exposed * 1e3, "step_ms": prefill_ms + decode_ms + t_exposed * 1e3,
            # component times summed over chunks (ms): each chunk takes the max, so these do not add up
            "t_compute_ms": both["t_compute"] * 1e3, "t_dram_ms": both["t_dram"] * 1e3,
            "t_sram_ms": both["t_sram"] * 1e3, "t_codec_ms": both["t_codec"] * 1e3,
            # energy (mJ). energy_mJ = prefill + decode + scratchpad refill + the gap before this step
            "energy_mJ": (pre["e"] + dec["e"] + refill["e"] + e_gap) * 1e3,
            "e_prefill_mJ": pre["e"] * 1e3, "e_decode_mJ": dec["e"] * 1e3, "e_refill_mJ": refill["e"] * 1e3,
            "e_compute_mJ": both["e_compute"] * 1e3, "e_mem_mJ": both["e_mem"] * 1e3,
            "e_codec_mJ": both["e_codec"] * 1e3, "e_leak_mJ": both["e_leak"] * 1e3,
            "prev_gap_energy_mJ": e_gap * 1e3,
            # bytes
            "dram_bytes_prefill": pre["b_dram_total"], "dram_bytes_decode": dec["b_dram_total"],
            "dram_bytes_reload": o.b_reload_dram + refill["b_dram"],
            "dram_kv_bytes_prefill": pre["b_dram_kv"], "dram_kv_bytes_decode": dec["b_dram_kv"],
            "dram_kv_bytes_reload": o.b_reload_dram + refill["b_dram"],
            "sram_kv_bytes_prefill": pre["b_sram_kv"], "sram_kv_bytes_decode": dec["b_sram_kv"],
            "sram_kv_bytes_reload": o.b_reload_sram + refill["b_sram"],
            "flash_rd_bytes": o.b_flash_rd, "flash_wr_bytes": o.b_flash_wr,
            "saved_dram_bytes": both["b_saved_dram"], "saved_sram_bytes": both["b_saved_sram"],
            "flops": both["flops"],
            # KV residency
            "kv_byte_s_compute": both["kv_byte_s"],
            "prev_gap_ms": g_prev * 1e3 if outcome else 0.0,
            "prev_gap_decision": o.decision if outcome else "",
            "prev_gap_kv_bytes_held": o.kv_bytes_held_dram, "prev_gap_kv_byte_s": gap_kv_byte_s,
        }
        for k, v in o.log.items():
            r[f"gap_{k}"] = v
        # calibration: measured vs simulated
        for name, sim in (("prefill", prefill_ms), ("decode", decode_ms)):
            meas = getattr(row, f"{name}_ms", float("nan"))
            meas = float(meas) if pd.notna(meas) else float("nan")
            r[f"meas_{name}_ms"] = meas
            r[f"{name}_err_pct"] = (sim - meas) / meas * 100 if meas > 0 else float("nan")
        return r


###################################################################################
#   TASK SUMMARY
###################################################################################
TAG_COLS = ["run_id", "policy", "gap_policy", "platform", "backend", "kv_type", "kv_sim", "r", "sp_bytes",
            "M_tokens", "sw_codec", "fused_kernel", "chunk", "scenario", "overrides", "task_id"]
GIB_COLS = ["dram_bytes_prefill", "dram_bytes_decode", "dram_bytes_reload", "dram_kv_bytes_prefill",
            "dram_kv_bytes_decode", "dram_kv_bytes_reload", "sram_kv_bytes_prefill", "sram_kv_bytes_decode",
            "sram_kv_bytes_reload", "flash_rd_bytes", "flash_wr_bytes", "saved_dram_bytes", "saved_sram_bytes",
            "kv_byte_s_compute", "prev_gap_kv_byte_s"]
SUM_COLS = ["prefill_tokens", "out_tokens", "decode_passes", "prefill_ms", "decode_ms", "t_exposed_ms",
            "t_refill_ms", "step_ms", "tool_gap_ms", "energy_mJ", "e_prefill_mJ", "e_decode_mJ", "e_refill_mJ", "e_compute_mJ", "e_mem_mJ",
            "e_codec_mJ", "e_leak_mJ", "prev_gap_energy_mJ", "flops", "meas_prefill_ms", "meas_decode_ms"]


def _gib_name(col: str) -> str:
    return col.replace("_bytes", "_gib").replace("byte_s", "gib_s")


def summarize_tasks(steps: pd.DataFrame) -> pd.DataFrame:
    """One row per task: sums (bytes in GiB), TTFT avg/min/max, KV GiB*s in tool gaps."""
    if steps.empty:
        return pd.DataFrame()
    rows = []
    for _, g in steps.groupby(TAG_COLS, sort=False, dropna=False):
        first, last = g.iloc[0], g.iloc[-1]
        r = {c: first[c] for c in TAG_COLS}
        r["n_steps"] = len(g)
        r["success"] = last["success"]
        for c in SUM_COLS:
            r[c] = g[c].sum(min_count=1)
        r = {("gap_energy_mJ" if k == "prev_gap_energy_mJ" else "total_ms" if k == "step_ms"
              else "tool_gap_total_ms" if k == "tool_gap_ms" else k): v for k, v in r.items()}
        r["ttft_avg_ms"] = g["ttft_ms"].mean()
        r["ttft_min_ms"] = g["ttft_ms"].min()
        r["ttft_max_ms"] = g["ttft_ms"].max()
        for c in GIB_COLS:
            r[_gib_name(c).replace("prev_gap_", "gap_")] = g[c].sum() / GIBI
        r["sum_ctx_tokens"] = g["ctx_tokens"].sum()
        for name in ("prefill", "decode"):
            meas, sim = r[f"meas_{name}_ms"], r[f"{name}_ms"]
            r[f"{name}_err_pct"] = (sim - meas) / meas * 100 if pd.notna(meas) and meas > 0 else float("nan")
        rows.append(r)
    return pd.DataFrame(rows)


###################################################################################
#   I/O
###################################################################################
def load_trace(path: str | Path) -> pd.DataFrame:
    """Read a harness trace CSV. Accepts kv_type (harness) or type_kv (spec), and rtx4060 for 4060."""
    df = pd.read_csv(path, encoding="utf-8-sig", dtype={"task_id": str, "tool_name": str, "success": str})
    df.columns = [c.strip() for c in df.columns]
    if "kv_type" not in df.columns and "type_kv" in df.columns:
        df = df.rename(columns={"type_kv": "kv_type"})
    missing = [c for c in TRACE_REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"{path}: missing trace columns {missing}")
    if df.empty:
        raise ValueError(f"{path}: trace has a header but no data rows")
    for c in TRACE_OPTIONAL:
        if c not in df.columns:
            df[c] = float("nan") if c.endswith("_ms") else ""

    def mapped(col, table):
        vals = df[col].astype(str).str.strip().str.lower()
        bad = sorted(set(vals) - set(table))
        if bad:
            raise ValueError(f"{path}: unknown {col} values {bad}. Known: {sorted(table)}")
        return vals.map(table)

    df["platform"] = mapped("platform", PLATFORM_ALIASES)
    df["kv_type"] = mapped("kv_type", KV_ALIASES)
    for c in ("step", "ctx_tokens", "cached_tokens", "out_tokens"):
        df[c] = pd.to_numeric(df[c], errors="raise").astype(int)
    if (df[["ctx_tokens", "cached_tokens", "out_tokens"]] < 0).any().any() or (df["ctx_tokens"] < 1).any():
        raise ValueError(f"{path}: token counts must be >= 0 and ctx_tokens >= 1")
    df["tool_gap_ms"] = pd.to_numeric(df["tool_gap_ms"]).fillna(0.0)
    df["tool_name"] = df["tool_name"].fillna("").astype(str).str.strip()
    df["success"] = df["success"].fillna("").astype(str).str.strip()
    df["task_id"] = df["task_id"].astype(str).str.strip()
    return df


def write_results(steps: pd.DataFrame, tasks: pd.DataFrame, trace_path: str | Path,
                  out_dir: str | Path = RESULTS_DIR) -> tuple[Path, Path]:
    """Write <trace>_steps.csv and <trace>_tasks.csv, replacing earlier rows with the same run_id."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(trace_path).stem
    paths = []
    for df, suffix in ((steps, "steps"), (tasks, "tasks")):
        path = out_dir / f"{stem}_{suffix}.csv"
        if path.exists() and path.stat().st_size > 0:
            old = pd.read_csv(path, dtype={"task_id": str})
            old = old[~old["run_id"].isin(df["run_id"].unique())]
            if not old.empty:
                df = pd.concat([old, df], ignore_index=True)
        df.to_csv(path, index=False)
        paths.append(path)
    return paths[0], paths[1]


def simulate(trace_path: str | Path, policy: PolicyConfig, scenario: str = "e_nominal",
             overrides: dict[str, float] | None = None, out_dir: str | Path | None = RESULTS_DIR,
             tag: str = "", model: ModelConfig = LLAMA_3B,
             gap_policy: GapPolicy | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load a trace, run one policy, and (if out_dir is not None) write the two CSVs."""
    trace = load_trace(trace_path)
    sim = TraceSimulator(policy, scenario=scenario, overrides=overrides, model=model, gap_policy=gap_policy, tag=tag)
    steps, tasks = sim.run(trace)
    if out_dir is not None:
        write_results(steps, tasks, trace_path, out_dir)
    return steps, tasks


def _parse_overrides(items: list[str]) -> dict[str, float]:
    out = {}
    for item in items:
        if "=" not in item:
            raise SystemExit(f"--set expects NAME=VALUE, got '{item}'")
        k, v = item.split("=", 1)
        out[k.strip()] = float(v)
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Trace-driven simulator for the agent-aware KV tier (one policy per run).")
    ap.add_argument("trace", help="trace CSV from the harness (traces/raw/...)")
    ap.add_argument("--policy", required=True, choices=POLICY_NAMES)
    sp = ap.add_mutually_exclusive_group()
    sp.add_argument("--sp-mib", type=float, default=0.0, help="scratchpad size in MiB (P, P-M2, P-M3)")
    sp.add_argument("--sp-bytes", type=int, help="scratchpad size in bytes")
    ap.add_argument("--sw-codec", action="store_true", help="software codec (default: hardware codec)")
    ap.add_argument("--no-fused", action="store_true", help="no fused kernel: new KV is re-read (llama.cpp)")
    ap.add_argument("--chunk", type=int, default=DEFAULT_N_UBATCH, help="prefill micro-batch size c")
    ap.add_argument("--gap-dram-mode", choices=("awake", "pasr"), default=None,
                    help="DRAM state in tool gaps: awake (default: P_precharge_static_DRAM for every policy) or pasr "
                         "(idealised partial-array self-refresh: p_ret_DRAM per GB of KV held). Recorded in run_id")
    ap.add_argument("--t-codec-tuner", type=float, default=None,
                    help="HW codec throughput factor: T_codec = tuner * BW_kv / (b_og * r) "
                         "(default: constants.py SIM_GLOBAL, 1.0). Recorded in run_id")
    ap.add_argument("--scenario", default="e_nominal", choices=list(SCENARIOS))
    ap.add_argument("--gap-policy", default=None, help=f"override the gap policy ({', '.join(GAP_POLICIES)})")
    ap.add_argument("--set", action="append", default=[], metavar="NAME=VALUE",
                    help="set a constant (SI units), e.g. --set BW_DRAM=44.2e9. Repeatable.")
    ap.add_argument("--out-dir", default=str(RESULTS_DIR))
    ap.add_argument("--tag", default="", help="free text added to run_id (to keep variants apart)")
    m3 = ap.add_argument_group("M3 tier controller knobs (gap policy m3 / m3_oracle)")
    m3.add_argument("--m3-alpha", type=float, default=0.5, help="EWMA weight of the newest gap")
    m3.add_argument("--m3-g0", type=float, default=0.0, help="prior gap (s) for an unseen tool; 0 forces KEEP")
    m3.add_argument("--m3-margin", type=float, default=0.1, help="reload safety margin, fraction of g_hat")
    m3.add_argument("--m3-slack", type=float, default=0.0, help="added latency allowed per step (s)")
    m3.add_argument("--m3-force", default=None, metavar="D1+D2",
                    help="force decisions, e.g. RETAIN+KEEP or GATE+DROP (use * to leave one free)")
    a = ap.parse_args(argv)

    sp_bytes = a.sp_bytes if a.sp_bytes is not None else int(round(a.sp_mib * MEBI))
    policy = make_policy(a.policy, sp_bytes=sp_bytes, sw_codec=a.sw_codec, fused_kernel=not a.no_fused,
                         chunk=a.chunk, gap_policy=a.gap_policy)
    gap = None
    if policy.gap_policy in M3_POLICY_NAMES:
        f1, f2 = (a.m3_force.split("+") + ["*"])[:2] if a.m3_force else ("*", "*")
        gap = make_gap_policy(policy.gap_policy, alpha=a.m3_alpha, g0=a.m3_g0, margin_frac=a.m3_margin,
                              slack=a.m3_slack, force_d1=None if f1 == "*" else f1.upper(),
                              force_d2=None if f2 == "*" else f2.upper())
    overrides = _parse_overrides(a.set)
    if a.gap_dram_mode is not None:
        overrides["gap_dram_mode"] = 1.0 if a.gap_dram_mode == "pasr" else 0.0
    if a.t_codec_tuner is not None:
        overrides["T_codec_tuner"] = a.t_codec_tuner
    try:
        steps, tasks = simulate(a.trace, policy, scenario=a.scenario, overrides=overrides,
                                out_dir=a.out_dir, tag=a.tag, gap_policy=gap)
    except (MissingConstantError, ValueError) as e:
        raise SystemExit(f"error: {e}")
    stem = Path(a.trace).stem
    print(f"run_id: {steps['run_id'].iloc[0]}")
    print(f"Wrote {len(steps)} step rows and {len(tasks)} task rows to "
          f"{Path(a.out_dir) / (stem + '_steps.csv')} and {Path(a.out_dir) / (stem + '_tasks.csv')}")


if __name__ == "__main__":
    main(sys.argv[1:])
