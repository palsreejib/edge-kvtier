# agent

The ReAct agent harness. It runs multi-step question-answering tasks against a local `llama.cpp` server and records one row per agent step. Those per-step traces are the workload that the simulator in [`model/`](../model/) replays through the memory tier.

The benchmarks in [`bench/`](../bench/) use synthetic context. This harness supplies what they can't: real context growth, real prefix-cache reuse, and real idle gaps while the agent waits for a tool.

---

## Files

| File | What it does |
|---|---|
| `react_harness.py` | The whole harness: tools, prompt, LLM step, agent loop, task set and trace writer |

## How the harness works

### The agent loop

Each task follows the ReAct pattern. The model writes a `Thought`, picks an `Action` and gives an `Action Input`. The harness runs that tool and appends its result as an `Observation`. This repeats until the model writes a `Final Answer`, emits something the harness can't parse, or reaches the 16-step cap.

Each step is one request to `llama-server`'s native `/completion` endpoint. Generation stops at `Observation:` so the model can never write a tool result itself. Each step generates at most 256 tokens.

### Tools

| Tool | Input | Returns |
|---|---|---|
| `search` | An entity name | The first three sentences of that entity's Wikipedia page. If no page has that exact name, up to five similar page titles instead |
| `lookup` | A keyword | The next sentence that contains the keyword in the page from the last `search`. Repeated calls with the same keyword step through the matches |

Both tools share the page currently loaded, so `lookup` always works on the page from the most recent successful `search`.

### Tasks

The harness has ten multi-hop questions from the HotPotQA dataset. Each one needs several chained searches, for example finding a person and then a fact about a place connected to them. A task counts as a success if the expected answer appears in the model's final answer (case-insensitive).

### Design choices that keep the traces faithful

- **Append-only prompt.** The prompt is built once per task, and from then on the harness only appends to it: the model's exact output, then each observation. It is never re-rendered from a message list, because re-tokenizing the boundary would break the prefix cache and corrupt `cached_tokens`.
- **One server slot.** Every request goes to slot 0 with `cache_prompt` on, so every step of a task reuses the same KV cache. This is the software prefix caching that baseline B1 models.
- **Deterministic decoding.** Temperature 0 with a fixed seed, so the same task produces the same tokens on every platform and traces can be compared across engines.
- **Raw log alongside the CSV.** Every server response is also written to a JSONL file next to the trace, so nothing is lost if the trace schema changes later.

## Trace format

One CSV row per agent step. The token and timing fields come straight from the `timings` block of `llama-server`'s response.

| Column | Meaning |
|---|---|
| `task_id` | Task identifier (`t01` to `t10`) |
| `step` | Step number within the task, from 1 |
| `platform` | `cpu`, `igpu` or `rtx4060` |
| `backend` | `cpu` or `vulkan` |
| `kv_type` | KV-cache format the server ran with (default `q4_0`) |
| `ctx_tokens` | Total context at this step: `cached_tokens + new_tokens` |
| `cached_tokens` | Prompt tokens reused from the KV cache (`cache_n`) |
| `new_tokens` | Prompt tokens prefilled at this step (`prompt_n`) |
| `out_tokens` | Tokens generated at this step (`predicted_n`) |
| `prefill_ms` | Prefill time for the new tokens |
| `decode_ms` | Decode time for the generated tokens |
| `tool_name` | Tool called after this step, `finish` for the final answer, or `abort` if the step couldn't be parsed or hit the step cap |
| `tool_gap_ms` | Time from this step's response arriving to the next request being sent: tool execution plus prompt building. 0 on the last row of a task |
| `success` | 1 if the task's final answer was correct, else 0. A task-level outcome repeated on every row of that task |

`tool_gap_ms` is the idle window that M3, the tier controller, uses to move KV between memory levels.

Traces go to [`traces/raw/`](../traces/raw/).

## Status

The harness is complete and has been tested on all three platforms, iGPU, GPU, and CPU with 10 Tasks each with `-ctk` and `-ctv` at `q4_0` KV. Full trace runs on all three platforms are also uploaded to [`/results`](../results).
