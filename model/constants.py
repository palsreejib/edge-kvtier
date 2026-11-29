"""Energy constants for the energy model, plus the helpers that look them up.

Every constant is a plain dict with the same keys:
    unit   : string label of the unit (all values are SI: J/byte, J/op, W)
    raw    : the source value (Horowitz's number converted to the unit, or our guess)
    low, nom, high : dimensionless scale factors. The value actually used is raw * scale.
    source : where raw came from
    label  : "published", "scaled from published", or "pure assumption"
    group  : which scenario column applies ("op", "sram", "dram", "ssd", "static")

Horowitz numbers are 45 nm, 0.9 V, DDR3-era. Scale factors map them to our hardware
(Intel 4 CPU/iGPU with LPDDR5, RTX 4060 with GDDR6). All scale factors are assumptions.
TODO: verify every raw value against the paper and fill in the figure/table number.
"""

import csv
import math
import warnings
from pathlib import Path

KIB = 1024
MIB = 1024 ** 2

HOROWITZ = "Horowitz, 'Computing's Energy Problem', ISSCC 2014, energy table (45 nm, 0.9 V). TODO: fig/table #"

# Shared scale columns. value used = raw * scale.
# Logic: dynamic energy ~ C*V^2. 45 nm/0.9 V -> Intel 4-class at ~0.7 V gives roughly 0.1x to 0.4x.
OP_SCALE = {"low": 0.1, "nom": 0.2, "high": 0.4}
# SRAM access energy is dominated by bitlines and wires, which scale worse than logic.
SRAM_SCALE = {"low": 0.25, "nom": 0.4, "high": 0.7}
# DRAM: raw is ~30 pJ/bit. LPDDR5 / GDDR6 are roughly 4 to 12 pJ/bit.
DRAM_SCALE = {"low": 0.12, "nom": 0.2, "high": 0.4}
# Pure assumptions: a factor of 2 either way.
GUESS_SCALE = {"low": 0.5, "nom": 1.0, "high": 2.0}


E_CONST = {
    # ---- Arithmetic (per op). Horowitz gives add and mul separately; e_per_flop() combines them.
    "f16_add":  {"unit": "J/op", "raw": 0.4e-12,  **OP_SCALE, "source": HOROWITZ + ", 16b FP add",
                 "label": "scaled from published", "group": "op"},
    "f16_mul":  {"unit": "J/op", "raw": 1.1e-12,  **OP_SCALE, "source": HOROWITZ + ", 16b FP mult",
                 "label": "scaled from published", "group": "op"},
    "f32_add":  {"unit": "J/op", "raw": 0.9e-12,  **OP_SCALE, "source": HOROWITZ + ", 32b FP add",
                 "label": "scaled from published", "group": "op"},
    "f32_mul":  {"unit": "J/op", "raw": 3.7e-12,  **OP_SCALE, "source": HOROWITZ + ", 32b FP mult",
                 "label": "scaled from published", "group": "op"},
    "int8_add": {"unit": "J/op", "raw": 0.03e-12, **OP_SCALE, "source": HOROWITZ + ", 8b int add",
                 "label": "scaled from published", "group": "op"},
    "int8_mul": {"unit": "J/op", "raw": 0.2e-12,  **OP_SCALE, "source": HOROWITZ + ", 8b int mult",
                 "label": "scaled from published", "group": "op"},

    # ---- SRAM (per byte). Horowitz gives energy per 64-bit (8-byte) access, so divide by 8.
    "sram_8KiB":  {"unit": "J/byte", "raw": 10e-12 / 8,  "size_bytes": 8 * KIB,  **SRAM_SCALE,
                   "source": HOROWITZ + ", 8 KB SRAM, 64b access", "label": "scaled from published",
                   "group": "sram"},
    "sram_32KiB": {"unit": "J/byte", "raw": 20e-12 / 8,  "size_bytes": 32 * KIB, **SRAM_SCALE,
                   "source": HOROWITZ + ", 32 KB SRAM, 64b access", "label": "scaled from published",
                   "group": "sram"},
    "sram_1MiB":  {"unit": "J/byte", "raw": 100e-12 / 8, "size_bytes": 1 * MIB,  **SRAM_SCALE,
                   "source": HOROWITZ + ", 1 MB SRAM, 64b access", "label": "scaled from published",
                   "group": "sram"},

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
# e_pessimistic hurts the tier (cheap DRAM, expensive SRAM/ops/SSD, low static), e_optimistic is the reverse.
SCENARIOS = {
    "e_nominal":     {"op": "nom",  "sram": "nom",  "dram": "nom",  "ssd": "nom",  "static": "nom"},
    "e_pessimistic": {"op": "high", "sram": "high", "dram": "low",  "ssd": "high", "static": "low"},
    "e_optimistic":  {"op": "low",  "sram": "low",  "dram": "high", "ssd": "low",  "static": "high"},
}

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
    the Horowitz points; outside them, extrapolates the nearest segment's slope.
    Caveat: extrapolating far past 1 MiB treats it as one monolithic array, which is pessimistic.
    Real large SRAMs are banked."""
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
#   None = blank, TODO: fill from benchmarks or literature. The simulator refuses to run a
#   policy that needs a blank value and names every missing one (or pass it with --set NAME=VALUE).
#   Values are plain SI numbers (B/s, W, J/op, ...), not the raw/scale dicts above, because they
#   are not scaled by the energy scenarios. Move a value into E_CONST if it should be.
###################################################################################
# Assumed / literature values, the same for every platform.
SIM_GLOBAL = {
    "BW_SRAM": None,             # B/s, scratchpad bandwidth. TODO: literature
    "P_leak_per_MB_SRAM": None,  # W per MB (10^6 B) of scratchpad, leakage. TODO: literature
    "T_codec": None,             # values/s, hardware codec throughput. TODO: literature
    "E_HW_OVERHEAD": 1.5,       # dimensionless, hardware codec energy overhead (~1.5 to 2). TODO
    "E_SW_OVERHEAD": None,       # dimensionless, software codec overhead (> E_HW_OVERHEAD). TODO: cannot be
                                 # fitted from llama-bench (timing only); needs measured power/energy
    # ---- M3 (tool-gap tier controller). e_flash_rd / e_flash_wr default to E_CONST["e_ssd"] (see load_params).
    "p_ret_DRAM": None,          # W per GB (10^9 B) of DRAM holding KV during a gap (self-refresh, needs
                                 # partial-array self-refresh). TODO: literature. B1 and P both pay it
    "BW_flash_rd": None,         # B/s, flash sequential read. TODO: SSD read test
    "BW_flash_wr": None,         # B/s, flash sequential write. TODO: SSD write test
    "a_rd": None,                # s, fixed latency per reload. TODO: fit from M-6 slot restore (t = a + B/BW)
    "a_wr": None,                # s, fixed latency per save. TODO: fit from M-6 slot save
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


SIM_PLATFORM = {
    p: {"BW_DRAM": fitted_const(p, "BW_DRAM"),            # B/s, effective DRAM bandwidth (f16 decode fit)
        "compute_rate": fitted_const(p, "compute_rate"),  # FLOP/s, weight matmuls: F_w / compute_rate
        "attn_rate": fitted_const(p, "attn_rate"),        # FLOP/s, attention over the context: F_attn / attn_rate
        "C_eff": fitted_const(p, "C_eff"),                # ops/s, software codec rate (q4_0 decode fit)
        "P_static_DRAM": None}                            # W, DRAM background power. TODO: not in the benchmarks
    for p in ("cpu", "igpu", "4060")
}

# Energy per codec operation (J/op), from the M2 op counts. e_f_mul and e_f_add are taken from
# E_CONST (f16_/f32_ mul/add) using PLATFORM_CODEC_FLOAT, so they are not listed here.
# intdq = dequantized int size (e.g. int16), intq = quantized int size (e.g. int4).
CODEC_OP_ENERGY = {
    "e_bit_op": None,     # J/op, bitwise op (abs via sign mask, pack/unpack). TODO
    "e_f_cmp": None,      # J/op, float compare (group max). TODO
    "e_f_div": None,      # J/op, float divide (once per group). TODO
    "e_f2int": None,      # J/op, float -> int convert. TODO
    "e_int2fp": None,     # J/op, int -> float convert. TODO
    "e_intdq_cmp": None,  # J/op, int compare at dequantized width (clamp). TODO
    "e_intq_add": None,   # J/op, int add at quantized width (offset). TODO
}

# Float type the codec arithmetic runs in on each platform. Assumption: CPU dequantizes to f32,
# GPUs to f16. TODO: confirm against the llama.cpp kernels.
PLATFORM_CODEC_FLOAT = {"cpu": "f32", "igpu": "f16", "4060": "f16"}
