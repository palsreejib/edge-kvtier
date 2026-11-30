# edge-kvtier

**An agent-aware KV memory tier for edge SoCs.**

---

## The problem

LLM agents run in a loop: read a long, mostly unchanged context, emit a short action, call a tool, wait, and repeat. Every step adds tokens, so the key-value (KV) cache that holds the context grows across the whole task. On an edge SoC, that cache competes with the model weights for one shared DRAM pool, and reading it on every generated token costs bandwidth, time and energy.

Software prefix caching already avoids recomputing the shared prefix. It does not change where the KV lives, how many bytes it occupies, or what happens to it while the agent sits idle waiting for a tool.

## The question

> How much DRAM traffic, latency and energy can a hardware memory tier that knows about agent loops remove, beyond software prefix caching? And how should such a tier be sized?

## The proposed tier

The design has three mechanisms that work together:

| | Mechanism | What it does |
|---|---|---|
| **M1** | Prefix scratchpad | An on-chip SRAM that pins the hot, reused part of the KV cache so it is not re-read from DRAM every step |
| **M2** | KV codec | A quantize/dequantize unit in the memory path, so KV moves and is stored in compressed form without software overhead |
| **M3** | Tier controller | Uses the gaps between agent steps (tool calls) to move KV across SRAM, DRAM and flash: retain, gate, keep, evict or drop |

The intended outcome is a measured estimate of each mechanism's benefit, alone and combined, and a **sizing rule** for building such a tier.

## Approach

The work runs in four stages, each feeding the next:

1. **Characterize the workload on real hardware.** Benchmark LLM decode and prefill as the KV cache grows, on a laptop CPU, a shared-memory integrated GPU (the edge-SoC stand-in) and a discrete GPU (the memory-bound reference).
2. **Build an analytical model.** Count tokens, bytes, FLOPs and energy for an agent loop, and calibrate the time model against the benchmarks.
3. **Simulate the tier.** A trace-driven memory-hierarchy simulator replays real agent traces through M1, M2 and M3, and compares baselines against the full design and against ablations that remove one mechanism at a time.
4. **Capture real agent behaviour.** A ReAct agent harness runs tasks against a local `llama.cpp` server and records per-step traces (context size, cache reuse, tool-call gaps) for the simulator.

A small RTL block is planned as a stretch goal.

**Reference workload:** Llama-3.2-3B-Instruct (Q4_K_M) on `llama.cpp`, on an Intel Core Ultra 9 185H (CPU and Arc iGPU sharing DDR5) and an NVIDIA RTX 4060 Laptop GPU.

## What we have found so far

From the preliminary characterization (October 2026). The full tables are in [`bench/`](bench/).

- **Context growth is expensive everywhere.** At 8k tokens of context, decode is 1.4–2.8× slower than with an empty cache, and agent loops reach that range within about a dozen steps.
- **The regime depends on the platform.** On the discrete GPU, decode is memory-bound and a bandwidth-only model predicts it within about 2%. On the shared-memory iGPU, KV reads are mostly memory-bound, which is where a memory tier can help. On the CPU, the context cost is mostly attention compute, so a memory tier alone does little there.
- **Software KV compression recovers only part of what it saves.** 4-bit KV cuts bytes by 72% but cuts context cost by only about 24–29% on the GPUs. The gap is the opening for an in-path hardware codec (M2).
- **Late agent steps are dominated by prefill at depth** on the iGPU, so the tier has to account for KV reads during prefill as well as decode.

These results set the **primary target**: the shared-memory iGPU path, with the discrete GPU as the memory-bound reference and the CPU as the compute-bound counter-example.

## Status

| Stage | State |
|---|---|
| Workload characterization (benchmarks) | Done for one machine. Energy measurements and a second platform are still to do |
| Analytical model and calibration | Done. Per-platform constants fitted from the benchmarks |
| Trace simulator (M1, M2, M3, baselines, ablations) | Implemented. Energy constants still need to be filled in and verified |
| ReAct agent harness | Built. The first full trace runs are in progress |
| Simulation results and sizing rule | Next |
| RTL codec block | Stretch goal |

## Repository layout

Each folder has its own README with the details.

| Folder | What's in it |
|---|---|
| [`agent/`](agent/) | ReAct agent harness that drives `llama-server` and records per-step agent traces |
| [`bench/`](bench/) | Raw `llama-bench` results from the workload characterization, plus the preliminary findings |
| [`model/`](model/) | Analytical model, energy constants, calibration, platform fitting and the trace-driven simulator |
| [`traces/`](traces/) | Agent traces recorded by the harness, the simulator's input |
| [`results/`](results/) | Outputs of the model and simulator: error tables, fit checks and simulation results |
| [`tests/`](tests/) | `pytest` tests for the model and calibration code |

Model weights (`*.gguf`) and `llama.cpp` binaries are not stored in the repo.

## Team

- **Sreejib Pal**: [@palsreejib](https://github.com/palsreejib)
- **Jack Demeulemeester**: [@jdemeulemeester](https://github.com/jdemeulemeester)
