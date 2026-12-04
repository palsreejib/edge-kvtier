"""Energy constants for the energy model, plus the helpers that look them up.

Every constant is a plain dict with the same keys:
    unit   : string label of the unit (all values are SI: J/byte, J/op, W)
    raw    : the source value (a published number converted to the unit, or our guess)
    low, nom, high : dimensionless scale factors. The value actually used is raw * scale.
    source : where raw came from
    label  : "published", "scaled from published", or "pure assumption"
    group  : which scenario column applies ("op", "sram", "dram", "ssd", "static")

Arithmetic and SRAM: 7 nm values from Jouppi et al. (ISCA 2021) Table 2, Google's 7 nm update of the
Horowitz 45 nm table. Intel 4 is Intel's former "7nm" process, so raw is used as-is (nom = 1.0); the
low/high columns only cover the node and voltage differences (see N7_SCALE).
DRAM and SSD: still Horowitz-era / assumed values with large scale factors.
All scale factors are assumptions.
"""

import csv
import math
import warnings
from pathlib import Path

KIB = 1024
MIB = 1024 ** 2

HOROWITZ = "Horowitz, 'Computing's Energy Problem', ISSCC 2014, energy table (45 nm, 0.9 V). fig 1.1.9"
JOUPPI = ("Jouppi et al., 'Ten Lessons From Three Generations Shaped Google's TPUv4i', ISCA 2021, "
          "Table 2 (7 nm)")

# Shared scale columns. value used = raw * scale.
# 7 nm published values (arithmetic, SRAM) applied to Intel 4. nom = 1.0: no node scaling.
#   low  0.7: Intel 4's density is nearer TSMC 5/4 nm than the TSMC 7 nm measured, so energy is likely lower.
#   high 1.5: dynamic energy ~ V^2; boosting at ~0.9-1.0 V instead of ~0.75 V costs ~1.4-1.8x.
N7_SCALE = {"low": 0.7, "nom": 1.0, "high": 1.5}
# DRAM: raw is ~30 pJ/bit. LPDDR5 / GDDR6 are roughly 4 to 12 pJ/bit.
DRAM_SCALE = {"low": 0.12, "nom": 0.2, "high": 0.4}
# Pure assumptions: a factor of 2 either way.
GUESS_SCALE = {"low": 0.5, "nom": 1.0, "high": 2.0}
# SRAM leakage: no Intel 4 SRAM leakage data, so raw is a TSMC node's measured leakage and the
# columns span best to worst case for Intel 4: Base / 2, Base, Base * 3.
SRAM_LEAK_SCALE = {"low": 0.5, "nom": 1.0, "high": 3.0}
# DRAM background power: raw = standby power + average refresh power P_refresh (IDD2N/IDD3N are measured
# with no refresh commands, so refresh is added). high = raw x 1.15 for assumed voltage-regulator loss.
# low = power-down current + P_refresh, as a ratio of raw (refresh still runs in power-down), except
# GDDR6 active: 0.9 assumed (the GPU streams from memory during compute, so active power-down is unrealistic).
DDR5_ACTIVE_STATIC_SCALE = {"low": 0.94, "nom": 1.0, "high": 1.15}
DDR5_PRECHARGE_STATIC_SCALE = {"low": 0.875, "nom": 1.0, "high": 1.15}
GDDR6_ACTIVE_STATIC_SCALE = {"low": 0.9, "nom": 1.0, "high": 1.15}
GDDR6_PRECHARGE_STATIC_SCALE = {"low": 0.79, "nom": 1.0, "high": 1.15}
# DRAM self-refresh retention: raw = datasheet max self-refresh, so it is the high column; nominal and low
# are pure assumptions. DDR5 raw is the 85-95 C extended-temperature current (0.7x nom, 0.5x low); GDDR6 raw
# is the 0-85 C max, with no extended-temperature margin to remove (0.8x nom, 0.6x low).
DDR5_RET_SCALE = {"low": 0.5, "nom": 0.7, "high": 1.0}
GDDR6_RET_SCALE = {"low": 0.6, "nom": 0.8, "high": 1.0}

ADVANTECH_DDR5 = ("Advantech SQR-SD5N16G5K6HNAG DDR5-5600 16GB SODIMM datasheet (SK hynix dies; stand-in for our "
                  "SK hynix 2x8GB hmcg66agbsa092n). VDD=VDDQ=1.1 V, VPP=1.8 V; currents assumed per module (per die would give unrealistic power)")
SAMSUNG_GDDR6 = ("Samsung K4Z80325BC GDDR6 8Gb datasheet, 1.35 V (16 Gbps), VPP=1.8 V with IPP 10 mA; x4 chips "
                 "(RTX 4060 laptop: 4 x 2GB, 32-bit each). 8Gb part vs likely 16Gb chips: probably slightly low")


E_CONST = {
    # ---- Arithmetic (per op), 7 nm. Adds and multiplies are separate; e_per_flop() combines them.
    #      45 nm Horowitz value in each source string for reference.
    "int8_add":  {"unit": "J/op", "raw": 0.007e-12, **N7_SCALE, "source": JOUPPI + ", + Int 8 (45 nm: 0.03 pJ)",
                  "label": "published", "group": "op"},
    "int32_add": {"unit": "J/op", "raw": 0.03e-12,  **N7_SCALE, "source": JOUPPI + ", + Int 32 (45 nm: 0.1 pJ)",
                  "label": "published", "group": "op"},
    "bf16_add":  {"unit": "J/op", "raw": 0.11e-12,  **N7_SCALE, "source": JOUPPI + ", + BFloat 16 (no 45 nm value)",
                  "label": "published", "group": "op"},
    "f16_add":   {"unit": "J/op", "raw": 0.16e-12,  **N7_SCALE, "source": JOUPPI + ", + IEEE FP 16 (45 nm: 0.4 pJ)",
                  "label": "published", "group": "op"},
    "f32_add":   {"unit": "J/op", "raw": 0.38e-12,  **N7_SCALE, "source": JOUPPI + ", + IEEE FP 32 (45 nm: 0.9 pJ)",
                  "label": "published", "group": "op"},
    "int8_mul":  {"unit": "J/op", "raw": 0.07e-12,  **N7_SCALE, "source": JOUPPI + ", x Int 8 (45 nm: 0.2 pJ)",
                  "label": "published", "group": "op"},
    "int32_mul": {"unit": "J/op", "raw": 1.48e-12,  **N7_SCALE, "source": JOUPPI + ", x Int 32 (45 nm: 3.1 pJ)",
                  "label": "published", "group": "op"},
    "bf16_mul":  {"unit": "J/op", "raw": 0.21e-12,  **N7_SCALE, "source": JOUPPI + ", x BFloat 16 (no 45 nm value)",
                  "label": "published", "group": "op"},
    "f16_mul":   {"unit": "J/op", "raw": 0.34e-12,  **N7_SCALE, "source": JOUPPI + ", x IEEE FP 16 (45 nm: 1.1 pJ)",
                  "label": "published", "group": "op"},
    "f32_mul":   {"unit": "J/op", "raw": 1.31e-12,  **N7_SCALE, "source": JOUPPI + ", x IEEE FP 32 (45 nm: 3.7 pJ)",
                  "label": "published", "group": "op"},

    # ---- SRAM (per byte), 7 nm. The table gives pJ per 64-bit (8-byte) access, so divide by 8.
    #      The 7 nm 1 MB point is a multi-bank SRAM. Horowitz's 45 nm 1 MB value was single-bank
    #      (Table 2 note), which is why that row's 45/7 ratio (7.1x) is out of line and Google left it
    #      out of the geomean. Past 1 MB, e_sram_per_byte() extrapolates the flat 32 KB -> 1 MB slope
    #      (~size^0.14), which likely UNDERSTATES energy for a large banked scratchpad (see its docstring).
    "sram_8KiB":  {"unit": "J/byte", "raw": 7.5e-12 / 8, "size_bytes": 8 * KIB,  **N7_SCALE,
                   "source": JOUPPI + ", SRAM 8 KB, 64b access (45 nm: 10 pJ)", "label": "published",
                   "group": "sram"},
    "sram_32KiB": {"unit": "J/byte", "raw": 8.5e-12 / 8, "size_bytes": 32 * KIB, **N7_SCALE,
                   "source": JOUPPI + ", SRAM 32 KB, 64b access (45 nm: 20 pJ)", "label": "published",
                   "group": "sram"},
    "sram_1MiB":  {"unit": "J/byte", "raw": 14e-12 / 8,  "size_bytes": 1 * MIB,  **N7_SCALE,
                   "source": JOUPPI + ", SRAM 1 MB multi-bank, 64b access (45 nm: 100 pJ, single-bank)",
                   "label": "published", "group": "sram"},

    # ---- SRAM leakage (W per MB of scratchpad, MB = 10^6 B). 1.15 mW/MB -> 0.575 / 1.15 / 3.45 mW/MB.
    "p_leak_sram_per_MB": {"unit": "W/MB", "raw": 1.15e-3, **SRAM_LEAK_SCALE,
                           "source": "TSMC 3nm node measured SRAM leakage (Yumito Aoyagi), scaled to "
                                     "Intel 4 (Yusung Kim) best/worst case (Base/2, Base, Base*3).",
                           "label": "scaled from published", "group": "sram_leak"},

    # ---- DRAM background power (W, whole memory), per DRAM type (PLATFORM_DRAM picks it).
    #      raw = standby power + average refresh power P_refresh = (P_IDD5 - P_IDD3N) * tRFC / tREFI.
    #      Active: charged during compute, GATE write-back / refill, EVICT transfers and exposed reload.
    #      Precharge: charged during the idle part of tool gaps, awake mode only (gap_dram_mode = 0).
    "p_active_static_dram_ddr5":    {"unit": "W", "raw": 1.2702 + 0.105, **DDR5_ACTIVE_STATIC_SCALE,
                                     "source": ADVANTECH_DDR5 + ". IDD3N 960 mA / IPP 119 mA -> 1.2702 W, + P_refresh "
                                               "0.105 W (IDD5B 1832 / 360 mA -> 2.663 W; tRFC1 295 ns, tREFI 3.9 us, "
                                               "JEDEC JESD79-5) = 1.3752 W (nom); low = IDD3P 896 / 110 mA -> 1.184 W "
                                               "+ P_refresh = 0.94x; high = nom x 1.15 VR loss",
                                     "label": "scaled from published", "group": "static_dram"},
    "p_precharge_static_dram_ddr5": {"unit": "W", "raw": 0.5064 + 0.105, **DDR5_PRECHARGE_STATIC_SCALE,
                                     "source": ADVANTECH_DDR5 + ". IDD2N 408 mA / IPP 32 mA -> 0.5064 W, + P_refresh "
                                               "0.105 W = 0.6114 W (nom); low = IDD2P 345 / 28 mA -> 0.430 W + "
                                               "P_refresh = 0.875x; high = nom x 1.15 VR loss",
                                     "label": "scaled from published", "group": "static_dram"},
    "p_active_static_dram_gddr6":   {"unit": "W", "raw": 2.648 + 0.155, **GDDR6_ACTIVE_STATIC_SCALE,
                                     "source": SAMSUNG_GDDR6 + ". IDD3N 477 mA -> 0.662 W/chip, 2.648 W, + P_refresh "
                                               "0.155 W (IDD5 830 / IPP5 85 mA -> 1.274 W/chip; tRFCab 120 ns, tREFI "
                                               "1.9 us) = 2.803 W (nom); low 0.9x assumed (IDD3P gives 0.58x, but the "
                                               "GPU streams from memory during compute); high = nom x 1.15 VR loss",
                                     "label": "scaled from published", "group": "static_dram"},
    "p_precharge_static_dram_gddr6": {"unit": "W", "raw": 1.836 + 0.155, **GDDR6_PRECHARGE_STATIC_SCALE,
                                      "source": SAMSUNG_GDDR6 + ". IDD2N 327 mA -> 0.459 W/chip, 1.836 W, + P_refresh "
                                                "0.155 W = 1.991 W (nom); low = IDD2P 248 mA -> 1.411 W + P_refresh "
                                                "= 0.79x; high = nom x 1.15 VR loss",
                                      "label": "scaled from published", "group": "static_dram"},

    # ---- DRAM self-refresh retention (W per GB of DRAM holding KV, GB = 10^9 B). Used only in pasr mode
    #      (gap_dram_mode = 1, idealised partial-array self-refresh).
    "p_ret_dram_ddr5":  {"unit": "W/GB", "raw": 33.4e-3, **DDR5_RET_SCALE,
                         "source": ADVANTECH_DDR5 + ". IDD6E (85-95 C) 410 mA / IPP 68 mA -> 0.5734 W per "
                                   "16 GiB = 33.4 mW/GB (high); 0.7x nom, 0.5x low assumed",
                         "label": "scaled from published", "group": "dram_ret"},
    "p_ret_dram_gddr6": {"unit": "W/GB", "raw": 103e-3, **GDDR6_RET_SCALE,
                         "source": SAMSUNG_GDDR6 + ". IDD6 (0-85 C max) 150 mA -> 0.221 W/chip, 0.88 W per "
                                   "8 GiB = 103 mW/GB (high); 0.8x nom, 0.6x low assumed",
                         "label": "scaled from published", "group": "dram_ret"},

    # ---- DRAM (per byte). Horowitz: 1.3 to 2.6 nJ per 64-bit access; raw is the midpoint / 8 bytes.
    "e_dram": {"unit": "J/byte", "raw": (1.3e-9 + 2.6e-9) / 2 / 8, **DRAM_SCALE,
               "source": HOROWITZ + ", DRAM 64b access (midpoint of 1.3-2.6 nJ)",
               "label": "scaled from published", "group": "dram"},

    # ---- SSD (per byte). Placeholder until M3: ~5 W active at ~5 GB/s is about 1 nJ/byte.
    "e_ssd": {"unit": "J/byte", "raw": 1e-9, **GUESS_SCALE,
              "source": "assumed: NVMe active power / sequential read BW", "label": "pure assumption",
              "group": "ssd"},

    # ---- Static power (W) per platform: everything not counted as DRAM, SRAM or ops.
    "p_static_cpu":  {"unit": "W", "raw": 4.0,  **GUESS_SCALE,
                      "source": "assumed: 185H package uncore + leakage", "label": "pure assumption",
                      "group": "static"},
    "p_static_igpu": {"unit": "W", "raw": 4.0,  **GUESS_SCALE,
                      "source": "assumed: 185H package uncore + leakage (same package as CPU)",
                      "label": "pure assumption", "group": "static"},
    "p_static_4060": {"unit": "W", "raw": 12.0, **GUESS_SCALE,
                      "source": "assumed: RTX 4060 laptop idle-while-active + host package",
                      "label": "pure assumption", "group": "static"},
}


# Which scale column each group uses in each scenario.
# e_pessimistic hurts the tier (cheap DRAM, expensive SRAM/ops/SSD, leaky SRAM, low static and DRAM
# background power, low DRAM retention), e_optimistic is the reverse.
# SRAM corner needs to match static. E.g., if transistors are hot and leaky for SRAM, would also most likely
# be true for the static power as well. That said higher static power usually means a faster compute speeds
# and higher compute speeds means less time active so lower overall energy.
SCENARIOS = {
    "e_nominal":     {"op": "nom",  "sram": "nom",  "dram": "nom",  "ssd": "nom",  "static": "nom",
                      "sram_leak": "nom",  "static_dram": "nom",  "dram_ret": "nom"},
    "e_pessimistic": {"op": "high", "sram": "high", "dram": "low",  "ssd": "high", "static": "high",
                      "sram_leak": "high", "static_dram": "low",  "dram_ret": "low"},
    "e_optimistic":  {"op": "low",  "sram": "low",  "dram": "high", "ssd": "low",  "static": "low",
                      "sram_leak": "low",  "static_dram": "high", "dram_ret": "high"},
}

# DRAM type behind each platform's KV cache: the CPU and iGPU share the host DDR5; the RTX 4060 holds
# everything in its own GDDR6 (host DRAM assumed out of the inference path).
PLATFORM_DRAM = {"cpu": "ddr5", "igpu": "ddr5", "4060": "gddr6"}

# Arithmetic type each platform's matmuls run in.
# CPU: llama.cpp runs Q4_K x Q8_K dot products in int8. GPUs: f16.
PLATFORM_OP_TYPE = {"cpu": "int8", "igpu": "f16", "4060": "f16"}

SRAM_KEYS = ("sram_8KiB", "sram_32KiB", "sram_1MiB")


###################################################################################
#   LOOKUP HELPERS
###################################################################################
def energy_const(name: str, scenario: str = "e_nominal") -> float:
    """Value of one constant under a scenario: raw * (that group's scale column)."""
    c = E_CONST[name]
    column = SCENARIOS[scenario][c["group"]]
    return c["raw"] * c[column]


def e_per_flop(platform: str, scenario: str = "e_nominal") -> float:
    """Energy per FLOP (J). Industry convention: one multiply-add = 2 FLOPs,
    so one FLOP costs (e_mul + e_add) / 2."""
    op = PLATFORM_OP_TYPE[platform]
    return (energy_const(f"{op}_mul", scenario) + energy_const(f"{op}_add", scenario)) / 2


def p_static(platform: str, scenario: str = "e_nominal") -> float:
    """Static power (W) for a platform."""
    return energy_const(f"p_static_{platform}", scenario)


def e_sram_per_byte(size_bytes: float, scenario: str = "e_nominal") -> float:
    """SRAM energy per byte (J) for an array of size_bytes. Log-log interpolation between
    the SRAM_KEYS points (Jouppi 7 nm); outside them, extrapolates the nearest segment's slope.
    Caveat: past 1 MiB this extrapolates the 32 KiB -> 1 MiB slope (~size^0.14). That segment runs from an
    unbanked 32 KB array to a banked 1 MB one, so it is flat. In a large banked array the wiring between
    the banks and the access port grows roughly with sqrt(size), so this likely understates energy for
    multi-MB scratchpads (optimistic for M1). Treat values past 1 MiB as estimates; the 'high' scenario
    column partly covers this, and CACTI/FinCACTI at the target size would give a sourced number."""
    pts = sorted((E_CONST[k]["size_bytes"], energy_const(k, scenario)) for k in SRAM_KEYS)
    xs = [math.log(s) for s, _ in pts]
    ys = [math.log(e) for _, e in pts]
    x = math.log(size_bytes)
    # segment index: the last point at or below x, clamped so i and i+1 both exist
    i = max(0, min(len(xs) - 2, sum(1 for xi in xs if xi <= x) - 1))
    slope = (ys[i + 1] - ys[i]) / (xs[i + 1] - xs[i])
    return math.exp(ys[i] + slope * (x - xs[i]))


###################################################################################
#   SIMULATOR CONSTANTS  (model/simulator.py)
#   Values are plain SI numbers (B/s, W, J/op, ...), not the raw/scale dicts above, because they
#   are not scaled by the energy scenarios. Move a value into E_CONST if it should be.
###################################################################################
# Assumed / literature values, the same for every platform.
# (SRAM leakage P_leak_per_MB_SRAM is E_CONST["p_leak_sram_per_MB"], scaled by the energy scenario.)
SIM_GLOBAL = {
    "BW_SRAM": 80e9,             # B/s, scratchpad bandwidth. literature value.
    "T_codec_tuner": 1.0,        # dimensionless. HW codec throughput T_codec = T_codec_tuner * BW_kv / (b_og * r)
                                 # values/s: at 1.0 the codec keeps pace with DRAM delivering compressed KV.
                                 # Tune per trace run with --t-codec-tuner (e.g. to see when the codec caps SRAM BW).
    "E_HW_OVERHEAD": 2.0,        # dimensionless, hardware codec energy overhead. Estimated to be 1.5-2 since 
                                 # this avoids most of the overhead of software (see Dally)
    # (E_SW_OVERHEAD is per platform: see E_SW_OVERHEAD_BY_PLATFORM below.)
    # ---- M3 (tool-gap tier controller). e_flash_rd / e_flash_wr default to E_CONST["e_ssd"] (see load_params).
    # (P_active_static_DRAM, P_precharge_static_DRAM and p_ret_DRAM are per DRAM type in E_CONST,
    #  picked by PLATFORM_DRAM.)
    "gap_dram_mode": 0,          # DRAM state during tool gaps. 0 = awake (default, realistic for our DDR5:
                                 # whole DRAM pays P_precharge_static_DRAM while idle, holding KV costs
                                 # nothing extra).
                                 # 1 = pasr (idealised partial-array self-refresh: only the KV pays
                                 # p_ret_DRAM per GB, no background). Set per run with --gap-dram-mode.
    # (BW_flash_rd/wr and a_rd/wr are per platform, fitted from the slot save/restore run: see SIM_PLATFORM.)
    "P_flash_active": 0.0,       # W while flash moves data; 0 = folded into e_flash. Assumption
    "DRAM_KV_budget": math.inf,  # bytes of DRAM the KV may use. inf = unbounded (capacity case: set it)
}

# Per-platform values fitted from the benchmarks by model/platform_fit.py, which writes
# model/platform_constants.csv (one row per platform x constant, with method, sources and fit error).
# Re-run `python -m model.platform_fit` after adding benchmark runs. A constant missing from the CSV,
# or left blank there, stays None. Replace a fitted_const(...) call with a number to override it.
PLATFORM_CONSTANTS_CSV = Path(__file__).resolve().parent / "platform_constants.csv"


def load_platform_constants(path: Path = PLATFORM_CONSTANTS_CSV) -> dict[tuple[str, str], float]:
    """{(platform, name): value} from the fitted-constants CSV. Blank values are skipped.
    Returns {} if the file does not exist yet."""
    if not Path(path).exists():
        return {}
    out = {}
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if not row["value"].strip():
                continue
            try:
                out[(row["platform"], row["name"])] = float(row["value"])
            except ValueError:   # warn, don't crash: platform_fit must still be importable to rewrite the file
                warnings.warn(f"{Path(path).name}: skipping {row['platform']}/{row['name']}, bad value {row['value']!r}")
    return out


_FITTED = load_platform_constants()


def fitted_const(platform: str, name: str) -> float | None:
    """Fitted value from platform_constants.csv, or None if it has not been fitted."""
    return _FITTED.get((platform, name))


# Software-codec energy overhead (dimensionless), per platform. Covers instruction and on-chip operand
# supply energy (DRAM and scratchpad traffic are counted separately, so no double counting), spread over
# the SIMD lanes the codec ops use:  E_SW_OVERHEAD ~ 1 + energy_per_instruction / (lanes * e_op_avg),
# e_op_avg = (e_bit_op + e_intq_add + e_int2fp + e_f_mul) / 4 with the platform's codec op energies.
#   cpu : AVX2, 8 f32 lanes, e_op_avg 0.426 pJ; 70 pJ/instr (Horowitz) to 120 pJ/instr (Dally, 4000 x
#         int32 add) gives 22-36; 32 chosen (toward Dally, closer to our processor).
#   igpu: 16 lanes, e_op_avg 0.1285 pJ, 70 pJ/instr -> 35.
#   4060: 32 lanes, e_op_avg 0.1285 pJ, 70 pJ/instr -> 18.
# Estimated from literature, not fitted (benchmarks have timing only). If PLATFORM_CODEC_FLOAT or the
# codec op stand-ins change, e_op_avg (and so these values) change too.
E_SW_OVERHEAD_BY_PLATFORM = {"cpu": 32.0, "igpu": 35.0, "4060": 18.0}

# Flash datasheet sequential bandwidths, used only if platform_constants.csv has no fitted value. The fitted
# software-path values (llama-server slot save/restore) are much lower, so the fit is what the simulator uses.
FLASH_DATASHEET = {"BW_flash_rd": 7000e6, "BW_flash_wr": 6900e6}   # B/s


def fitted_or(platform: str, name: str, default: float | None) -> float | None:
    """Fitted value if present (0.0 counts as present), else default."""
    v = fitted_const(platform, name)
    return default if v is None else v


SIM_PLATFORM = {
    p: {"BW_DRAM": fitted_const(p, "BW_DRAM"),            # B/s, weight bandwidth (f16 decode fit, platform_fit.py)
        # B/s, KV bandwidth. BW_DRAM and BW_kv are fitted together on f16 decode rows, starting from the f16
        # decode line (platform_fit.py). Falls back to BW_DRAM if platform_constants.csv has no BW_kv row.
        "BW_kv": fitted_or(p, "BW_kv", fitted_const(p, "BW_DRAM")),
        "compute_rate": fitted_const(p, "compute_rate"),  # FLOP/s, weight matmuls: F_w / compute_rate
        # FLOP/s, attention over the context: F_attn / attn_rate, one rate for every pass (platform_fit.py).
        # Falls back to an older attn_rate_prefill row.
        "attn_rate": fitted_or(p, "attn_rate", fitted_const(p, "attn_rate_prefill")),
        "C_eff": fitted_const(p, "C_eff"),                # ops/s, software codec rate (CPU: q4_0 prefill; GPUs: q4_0 decode)
        "E_SW_OVERHEAD": E_SW_OVERHEAD_BY_PLATFORM[p],    # dimensionless, software codec energy overhead
        # M3 flash save/reload: t = a + B/BW, fitted from the slot save/restore run (platform_fit.py)
        "a_wr": fitted_const(p, "a_wr"),                  # s, fixed latency per save
        "a_rd": fitted_const(p, "a_rd"),                  # s, fixed latency per reload
        "BW_flash_wr": fitted_or(p, "BW_flash_wr", FLASH_DATASHEET["BW_flash_wr"]),   # B/s
        "BW_flash_rd": fitted_or(p, "BW_flash_rd", FLASH_DATASHEET["BW_flash_rd"])}   # B/s
    for p in ("cpu", "igpu", "4060")
}

# Float type the codec arithmetic runs in on each platform. Assumption: CPU dequantizes to f32,
# GPUs to f16.
PLATFORM_CODEC_FLOAT = {"cpu": "f32", "igpu": "f16", "4060": "f16"}

# Energy per codec operation (J/op), from the M2 op counts. Jouppi Table 2 has no bitwise, compare,
# convert or divide entries, so each op uses a stand-in: (base op, multiplier), resolved by
# codec_op_energy() under the energy scenario. "f_add" / "f_mul" mean the platform's codec float type
# (PLATFORM_CODEC_FLOAT: f32 on the CPU, f16 on the GPUs). e_f_mul and e_f_add are the base ops themselves.
# intdq = dequantized int size (e.g. int16), intq = quantized int size (e.g. int4).
E_F_DIV_PER_MUL = 7.5   # divide ~5-10x a multiply (iterative); midpoint. Once per 32-value group, so minor.
CODEC_OP_ENERGY = {
    # name           base op     x    why
    "e_bit_op":    ("int8_add", 1.0),  # bitwise ops cost no more than an 8-bit add (upper bound)
    "e_intq_add":  ("int8_add", 1.0),  # int4 add costs no more than an 8-bit add (upper bound)
    "e_intdq_cmp": ("int8_add", 2.0),  # compare = 16-bit subtract, ~2x an 8-bit add
    "e_f_cmp":     ("f_add",    1.0),  # reuses the float add's align/round datapath (upper bound)
    "e_f2int":     ("f_add",    1.0),  # same datapath as a float add (upper bound)
    "e_int2fp":    ("f_add",    1.0),  # same datapath as a float add (upper bound)
    "e_f_div":     ("f_mul",    E_F_DIV_PER_MUL),  # iterative division, several multiplies
    "e_f_mul":     ("f_mul",    1.0),
    "e_f_add":     ("f_add",    1.0),
}


def codec_op_energy(platform: str, scenario: str = "e_nominal") -> dict[str, float]:
    """J/op for every codec operation on a platform, from the CODEC_OP_ENERGY stand-ins."""
    ftype = PLATFORM_CODEC_FLOAT[platform]
    base = {"int8_add": energy_const("int8_add", scenario),
            "f_add": energy_const(f"{ftype}_add", scenario),
            "f_mul": energy_const(f"{ftype}_mul", scenario)}
    return {name: base[op] * k for name, (op, k) in CODEC_OP_ENERGY.items()}
