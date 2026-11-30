"""
ReAct trace harness for edge-kvtier (deliverable M-3).

Start the server first (one slot, so every step of a task hits the same KV cache):
  llama-server.exe -m Llama-3.2-3B-Instruct-Q4_K_M.gguf -c 16384 -np 1 -fa 1 -ctk q4_0 -ctv q4_0 -ngl 99 -dev Vulkan1 --port 8080
  (CPU: drop -ngl/-dev and add -t 16. RTX 4060: -dev Vulkan0.)

Run:  python react_harness.py --platform igpu --backend vulkan --kv-type q4_0 --out traces/2026-11-23_igpu.csv

One CSV row per agent step, in the agreed schema:
  task_id, step, platform, backend, ctx_tokens, cached_tokens, new_tokens, out_tokens,
  prefill_ms, decode_ms, tool_name, tool_gap_ms, success
Plus a raw JSONL log of every request/response, so nothing is lost if the schema changes.
"""
import argparse, csv, json, re, time
import requests

SERVER = "http://127.0.0.1:8080" # got from the llama.cpp server; documentation
MAX_STEPS = 16          # hard cap so a confused 3B model can't loop forever
N_PREDICT = 256         # cap on tokens per step

share = {"page_title": "",
        "page_text": "",
        "last_keyword": "",
        "position": 0} # common dict for search and lookup to share found page info

# ---------------------------------------------------------------------------
# 1. Tools. Each takes a string argument and returns a string observation.
#    Mix fast and slow tools on purpose: M3's gap predictor needs different
#    gap lengths per tool. Keep outputs a few hundred to ~1,500 tokens so the
#    context grows toward ~8k by step 10 (the proposal's 3,000 -> 7,800 loop).
# ---------------------------------------------------------------------------

MAX_OBS_CHARS = 400   # cap on any single observation, so one bad page can't flood the context

def split_sentences(text):
    pieces = re.split(r"(?<=[.!?])\s+|\n+", text)
    return [p.strip() for p in pieces if p.strip() and not p.strip().startswith("==")]

def search(arg):   
    keyword = arg.strip().strip('"\'[]')       # clean the model's input

    url = 'https://en.wikipedia.org/w/api.php'
    headers = {"User-Agent":  "WikiHarnessAgent/1.1 (https://github.com/palsreejib/edge-kvtier; sreejib1945@gmail.com)"} # Change to a real address when it works! - follow MediaWiki
    params = {"action": "query",
              "format": "json",
              "formatversion": 2,
              "explaintext": 1,
              "redirects": 1,
              "prop": "extracts",
              "titles": keyword,
              }
    r = requests.get(url=url, headers=headers, params=params, timeout=5)
    r.raise_for_status()

    inter = r.json()
    page = inter["query"]["pages"][0]

    if page.get("missing") or page.get("invalid"):
        params = {"action": "query",
                    "list": "search",
                    "srlimit": 5, #Default=10
                    "srsearch": keyword,
                    "format": "json",
                    "formatversion": 2}
        r = requests.get(url=url, headers=headers, params = params, timeout=5)
        r.raise_for_status()
        results = r.json()["query"]["search"]
        share["page_title"] = ""
        share["page_text"] = ""
        titles = [item["title"] for item in results]
        if not titles:
            return f"Could not find {keyword}, and no similar pages."
        return f"Could not find {keyword}. Similar: {', '.join(titles)}."

    else:
        text = page["extract"]
        share["page_title"] = page["title"]
        share["page_text"] = text
        share["last_keyword"] = ""
        share["position"] = 0
        split = split_sentences(text)
        results = (page["title"] + ": " + " ".join(split[:3]))[:MAX_OBS_CHARS]
        return results

def lookup(arg):
    keyword = arg.strip().strip('"\'[]').lower()       # clean the model's input

    if not share["page_text"]:                          # no page from a search yet
        return "No page loaded. Use search first."

    sentences = split_sentences(share["page_text"])
    matches = [s for s in sentences if keyword in s.lower()]

    if keyword != share["last_keyword"]:                # new keyword: start from the first match
        share["last_keyword"] = keyword
        share["position"] = 0

    if not matches:
        return f"No results for {arg}."
    if share["position"] >= len(matches):
        return "No more results."

    i = share["position"]
    share["position"] += 1                              # next call returns the next match
    return f"(Result {i + 1} / {len(matches)}) {matches[i][:MAX_OBS_CHARS]}"

TOOLS = {
    "search": search,
    "lookup": lookup,
}

# ---------------------------------------------------------------------------
# 2. Prompt. Built once per task, then ONLY APPENDED TO. Never rebuild it from a
#    message list: re-rendering can re-tokenise the boundary and break the prefix
#    cache, which would corrupt cached_tokens.
# ---------------------------------------------------------------------------
SYSTEM = """<|begin_of_text|><|start_header_id|>system<|end_header_id|>

You are an agent that solves tasks by calling tools. Use exactly this format:
Thought: <reasoning>
Action: <tool name>
Action Input: <argument>
Observation: <tool result, written by the system>
... (repeat Thought/Action/Action Input/Observation as needed)
Thought: <final reasoning>
Final Answer: <answer>

Tools:
- search: input is an entity name; returns the first sentences of its Wikipedia page, or similar page titles if no page has that exact name
- lookup: input is a keyword; returns the next sentence containing it in the page from the last search

Rules:
- Use exactly one Action per step, then wait for the Observation.
- Search with the exact name of a person, place, or thing.
- If a search fails, search again using one of the similar titles.
- If the first sentences don't contain what you need, use lookup with a keyword.
- The Final Answer must be only the answer, in a few words, not a full sentence.

Here are two examples:

Example1:
Question: What year was the college that Steve Jobs dropped out of founded?
Thought: I need to find which college Steve Jobs attended, then find when that college was founded.
Action: search
Action Input: Steve Jobs
Observation: Steve Jobs: Steven Paul Jobs was an American businessman, inventor, and investor best known for co-founding the technology company Apple Inc. ...
Thought: The opening sentences don't mention his college. I'll look up the word college.
Action: lookup
Action Input: college
Observation: (Result 1 / 4) Jobs enrolled at Reed College in Portland, Oregon, in 1972 but dropped out after one semester.
Thought: He dropped out of Reed College. Now I need to find when Reed College was founded.
Action: search
Action Input: Reed College
Observation: Reed College: Reed College is a private liberal arts college in Portland, Oregon. It was founded in 1908 ...
Thought: Reed College was founded in 1908.
Final Answer: 1908

Example2:
Question: What is the capital of the state where Mount Rainier is located?
Thought: I need to find which state Mount Rainier is in, then find that state's capital.
Action: search
Action Input: Mount Rainier volcano
Observation: Could not find Mount Rainier volcano. Similar: Mount Rainier, Mount Rainier National Park, Little Tahoma Peak, Liberty Cap, Emmons Glacier.
Thought: The exact page name is Mount Rainier. I'll search for that.
Action: search
Action Input: Mount Rainier
Observation: Mount Rainier: Mount Rainier is a large active stratovolcano in the Cascade Range of the Pacific Northwest in the United States. It is located in Mount Rainier National Park, about 59 miles south-southeast of Seattle, in the state of Washington.
Thought: Mount Rainier is in the state of Washington. Now I need the capital of Washington.
Action: search
Action Input: Washington
Observation: Washington: Washington most commonly refers to: George Washington, the first president of the United States; Washington (state), a state of the United States; Washington, D.C., the capital of the United States.
Thought: This is a list of meanings. I need the state, so I'll search for Washington (state).
Action: search
Action Input: Washington (state)
Observation: Washington (state): Washington, officially the State of Washington, is a state in the Pacific Northwest region of the United States. Its capital is Olympia, and its largest city is Seattle.
Thought: The capital of Washington state is Olympia.
Final Answer: Olympia

<|eot_id|>"""

def start_prompt(task_text):
    return (SYSTEM
            + "<|start_header_id|>user<|end_header_id|>\n\n" + "Question: " + task_text + "<|eot_id|>"
            + "<|start_header_id|>assistant<|end_header_id|>\n\nThought:")

# ---------------------------------------------------------------------------
# 3. One LLM step against llama-server's native /completion endpoint.
# ---------------------------------------------------------------------------
def llm_step(prompt):
    body = { # body depends entirely on the llama.cpp server; check documentation for why this format
        "prompt": prompt,
        "n_predict": N_PREDICT,
        "temperature": 0.0,          # deterministic: same tokens on every platform
        "seed": 42,
        "cache_prompt": True,        # reuse the prefix (this is what B1 models)
        "id_slot": 0,
        "stop": ["Observation:", "<|eot_id|>"],   # model must not invent tool results
    }
    r = requests.post(f"{SERVER}/completion", json=body, timeout=600)
    r.raise_for_status()
    return r.json()

def parse_action(text):
    """Returns (tool_name, arg) or ("finish", answer) or (None, None) if unparseable."""
    m = re.search(r"Final Answer:\s*(.*)", text, re.S)
    if m:
        return "finish", m.group(1).strip()
    m = re.search(r"Action:\s*(\S+)\s*Action Input:\s*(.*)", text, re.S)
    if m:
        return m.group(1).strip().lower(), m.group(2).strip()
    return None, None

# ---------------------------------------------------------------------------
# 4. The loop. tool_gap_ms on row k = time from step k's response arriving to
#    step k+1's request being sent (tool execution + prompt building).
# ---------------------------------------------------------------------------
def run_task(task, platform, backend, kv_type, log):

    share["page_title"] = ""
    share["page_text"] = ""
    share["last_keyword"] = ""
    share["position"] = 0 

    prompt = start_prompt(task["text"])
    rows = []
    for step in range(1, MAX_STEPS + 1):
        resp = llm_step(prompt)
        t_resp = time.perf_counter()
        log.write(json.dumps({"task_id": task["id"], "step": step, "resp": resp}) + "\n")

        tm = resp["timings"]
        # Check these once by printing resp on your build (b11889). cache_n = reused prompt
        # tokens, prompt_n = newly prefilled tokens, predicted_n = generated tokens.
        row = {
            "task_id": task["id"], "step": step, "platform": platform, "backend": backend,
            "cached_tokens": tm["cache_n"],
            "new_tokens": tm["prompt_n"],
            "ctx_tokens": tm["cache_n"] + tm["prompt_n"],
            "out_tokens": tm["predicted_n"],
            "prefill_ms": round(tm["prompt_ms"], 2),
            "decode_ms": round(tm["predicted_ms"], 2),
            "kv_type": kv_type,
        }

        text = resp["content"]
        prompt += text                      # append exactly what the model produced
        tool, arg = parse_action(text)

        if tool == "finish" or tool is None or step == MAX_STEPS:
            row.update(tool_name="finish" if tool == "finish" else "abort", tool_gap_ms=0)
            rows.append(row)
            answer = arg if tool == "finish" else None
            return rows, answer

        fn = TOOLS.get(tool)
        try:
            obs = fn(arg) if fn else f"Unknown tool '{tool}'. Use one of {list(TOOLS)}."
        except Exception as e:
            obs = f"Error: {e}"
        prompt += f"\nObservation: {obs}\nThought:"
        t_next = time.perf_counter()        # next request is sent right after this

        row.update(tool_name=tool if tool in TOOLS else "unknown", tool_gap_ms=round((t_next - t_resp) * 1000, 2))
        rows.append(row)
    return rows, None

# ---------------------------------------------------------------------------
# 5. Tasks: ~10 tasks that each need ~10 tool calls. Multi-hop over local files
#    works well (find a number in one file, another in a second, compute, verify).
#    Taken from the HotPotQA dataset
# ---------------------------------------------------------------------------
TASKS = [{"id": "t01", "text": "What government position was held by the woman who portrayed Corliss Archer in the film Kiss and Tell?", "answer": "Chief of Protocol"},
         {"id": "t02", "text": "The director of the romantic comedy 'Big Stone Gap' is based in what New York city?", "answer": "Greenwich Village"},
         {"id": "t03", "text": "2014 S/S is the debut album of a South Korean boy group that was formed by who?", "answer": "YG Entertainment"},
         {"id": "t04", "text": "The arena where the Lewiston Maineiacs played their home games can seat how many people?", "answer": "3,677"},
         {"id": "t05", "text": "Who is older, Annie Morton or Terry Richardson?", "answer": "Terry Richardson"},
         {"id": "t06", "text": "What screenwriter with credits for 'Evolution' co-wrote a film starring Nicolas Cage and Téa Leoni?", "answer": "David Weissman"},
         {"id": "t07", "text": "What was the father of Kasper Schmeichel voted to be by the IFFHS in 1992?", "answer": "World's Best Goalkeeper"},
         {"id": "t08", "text": "Seven Brief Lessons on Physics was written by an Italian physicist that has worked in France since what year?", "answer": "2000"},
         {"id": "t09", "text": "Ralph Hefferline was a psychology professor at a university that is located in what city?", "answer": "New York City"},
         {"id": "t10", "text": "Where is the company that Sachin Warrier worked for as a software engineer headquartered?", "answer": "Mumbai"},
]

def check(answer, expected):
    return answer is not None and expected.lower() in answer.lower()

FIELDS = ["task_id", "step", "platform", "backend", "kv_type", "ctx_tokens", "cached_tokens", "new_tokens",
          "out_tokens", "prefill_ms", "decode_ms", "tool_name", "tool_gap_ms", "success"]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--platform", required=True)   # cpu | igpu | rtx4060
    ap.add_argument("--backend", required=True)    # cpu | vulkan
    ap.add_argument("--out", required=True)
    ap.add_argument("--kv-type", required=True)
    a = ap.parse_args()

    with open(a.out, "w", newline="") as f, open(a.out + ".jsonl", "w") as log:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for task in TASKS[:1]:
            # Clear the slot so task N doesn't reuse task N-1's KV beyond the shared system prompt.
            # TODO: decide; simplest is to restart nothing and accept the system-prompt reuse
            # (that's realistic). Note the choice in the run log.
            rows, answer = run_task(task, a.platform, a.backend, a.kv_type, log)
            ok = int(check(answer, task["answer"]))
            for r in rows:
                r["success"] = ok          # task-level outcome, repeated on every row
                w.writerow(r)
            f.flush()
            print(f"{task['id']}: {len(rows)} steps, success={ok}, final ctx={rows[-1]['ctx_tokens']}")