"""Before/after evaluation: run every agent configuration on every query, several trials each.

    python evaluate.py                      # all agents, all queries, 3 trials  (~5-10 min on Orion)
    python evaluate.py --agents naive full --trials 1 --queries M1 M4

Writes results/runs.jsonl (one full record per run, including traces) and results/metrics.md / metrics.json.
Grading is automatic (agent/queries.py) so the numbers can be re-checked by anyone who reruns this.
"""
import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from agent.harness import numbers_in
from agent.llm import ContextLimitedClient, make_client
from agent.loop import CONFIGS, run_engineered
from agent.naive import run_naive
from agent.queries import ALL_QUERIES, QUERIES, QUERY_BY_ID

AGENTS = ["naive", "harness", "harness+context", "full"]
OUT = Path(__file__).parent / "results"

# tools that do the same job in the two tool sets (for the "wrong tool" category)
EQUIV = {"get_return": "get_price_history", "screen_stocks": "get_company_info"}


def run_one(agent, q, client, model):
    if agent == "naive":
        rec = run_naive(q.text, client, model)
    else:
        rec = run_engineered(q.text, client, model, CONFIGS[agent])
    rec.update(agent=agent, qid=q.id, kind=q.kind, origin=q.origin)
    grade(rec, q)
    return rec


def ungrounded(rec):
    """Same grounding rule for every agent: numbers in the answer that appear in no tool output."""
    pool = set()
    for t in rec["trace"]:
        pool.update(float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", t.get("output", "") + json.dumps(t["args"])))
    pool.update(numbers_in(rec["query"]))
    bad = []
    for x in numbers_in(rec["answer"] or ""):
        if abs(x) <= 12 and float(x).is_integer() or 1900 <= x <= 2100:
            continue
        if not any(abs(abs(x) - abs(g)) <= max(0.011, 0.0005 * abs(g)) or abs(abs(x) * 1000 - abs(g)) <= 0.5
                   or abs(abs(x) - abs(g) * 1000) <= 0.5 for g in pool):
            bad.append(x)
    return bad


def grade(rec, q):
    ans = rec.get("answer") or ""
    rec["passed"], rec["reason"] = q.check(ans) if ans else (False, "no answer")
    rec["tool_calls"] = len(rec["trace"])
    rec["tokens"] = rec["prompt_tokens"] + rec["completion_tokens"]
    rec["ungrounded"] = ungrounded(rec) if ans else []
    used = {EQUIV.get(t["tool"], t["tool"]) for t in rec["trace"] if t["status"] != "blocked"}
    if rec["passed"]:
        cat = None
    elif rec["stop_reason"] == "crash":
        cat = "context_overflow" if "context length" in (rec.get("error") or "") else "crash"
    elif not ans:
        cat = "no_answer"
    elif rec["ungrounded"]:
        cat = "hallucination"
    elif any(t["status"] == "error" for t in rec["trace"]):
        cat = "bad_arguments"
    elif any(n not in used for n in q.needs):
        cat = "wrong_tool"
    else:
        cat = "wrong_answer"
    rec["failure"] = cat


def summarize(runs):
    by_agent = defaultdict(list)
    for r in runs:
        by_agent[r["agent"]].append(r)
    m = {}
    for a, rs in by_agent.items():
        def rate(sel):
            sel = [r for r in rs if sel(r)]
            return round(100 * sum(r["passed"] for r in sel) / len(sel), 1) if sel else None
        n = len(rs)
        m[a] = {
            "runs": n,
            "success_simple": rate(lambda r: r["kind"] == "simple"),
            "success_complex": rate(lambda r: r["kind"] == "complex"),
            "success_overall": rate(lambda r: True),
            "success_midterm_queries": rate(lambda r: r["origin"] == "midterm"),
            "success_new_queries": rate(lambda r: r["origin"] == "new"),
            "success_heldout_queries": rate(lambda r: r["origin"] == "heldout"),
            "avg_tool_calls": round(sum(r["tool_calls"] for r in rs) / n, 2),
            "avg_llm_calls": round(sum(r["llm_calls"] for r in rs) / n, 2),
            "avg_tokens": round(sum(r["tokens"] for r in rs) / n),
            "avg_prompt_tokens": round(sum(r["prompt_tokens"] for r in rs) / n),
            "avg_completion_tokens": round(sum(r["completion_tokens"] for r in rs) / n),
            "max_prompt_tokens": max(r["max_prompt_tokens"] for r in rs),
            "avg_seconds": round(sum(r["seconds"] for r in rs) / n, 1),
            "failures": {k: round(100 * v / n, 1) for k, v in Counter(r["failure"] for r in rs if r["failure"]).items()},
            "per_query": {q.id: f"{sum(r['passed'] for r in rs if r['qid'] == q.id)}/"
                                f"{sum(1 for r in rs if r['qid'] == q.id)}" for q in ALL_QUERIES
                          if any(r["qid"] == q.id for r in rs)},
            "per_query_tokens": {q.id: round(sum(r["tokens"] for r in rs if r["qid"] == q.id) /
                                             max(1, sum(1 for r in rs if r["qid"] == q.id)))
                                 for q in ALL_QUERIES if any(r["qid"] == q.id for r in rs)},
        }
    return m


def to_markdown(m, agents):
    agents = [a for a in agents if a in m]
    head = "| Metric | " + " | ".join(agents) + " |\n|---|" + "---|" * len(agents) + "\n"
    rows = [("Success, simple queries (%)", "success_simple"), ("Success, complex queries (%)", "success_complex"),
            ("Success, overall (%)", "success_overall"), ("Success, 5 midterm queries (%)", "success_midterm_queries"),
            ("Success, 11 new queries (%)", "success_new_queries"),
            ("Success, held-out queries (%)", "success_heldout_queries"), ("Avg tool calls / query", "avg_tool_calls"),
            ("Avg LLM calls / query", "avg_llm_calls"), ("Avg tokens / query", "avg_tokens"),
            ("  of which prompt", "avg_prompt_tokens"), ("  of which completion (incl. reasoning)", "avg_completion_tokens"),
            ("Largest single prompt (tokens)", "max_prompt_tokens"), ("Avg wall time / query (s)", "avg_seconds")]
    md = head + "".join(f"| {lab} | " + " | ".join(str(m[a][k]) for a in agents) + " |\n" for lab, k in rows)
    cats = sorted({c for a in agents for c in m[a]["failures"]})
    md += "\n**Failure rate by category (% of all runs)**\n\n" + head
    md += "".join(f"| {c} | " + " | ".join(str(m[a]["failures"].get(c, 0)) for a in agents) + " |\n" for c in cats)
    md += "\n**Passes per query (passed/trials)**\n\n| Query | " + " | ".join(agents) + " |\n|---|" + "---|" * len(agents) + "\n"
    md += "".join(f"| {q.id} ({q.kind}) | " + " | ".join(m[a]["per_query"].get(q.id, "-") for a in agents) + " |\n"
                  for q in ALL_QUERIES if any(q.id in m[a]["per_query"] for a in agents))
    md += "\n**Average tokens per query**\n\n| Query | " + " | ".join(agents) + " |\n|---|" + "---|" * len(agents) + "\n"
    md += "".join(f"| {q.id} | " + " | ".join(str(m[a]["per_query_tokens"].get(q.id, "-")) for a in agents) + " |\n"
                  for q in ALL_QUERIES if any(q.id in m[a]["per_query"] for a in agents))
    return md


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--agents", nargs="+", default=AGENTS)
    ap.add_argument("--queries", nargs="+", default=[q.id for q in QUERIES])
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--tag", default="")
    ap.add_argument("--context-limit", type=int, default=0,
                    help="simulate a smaller context window (16384 = the midterm endpoint); 0 = Orion's native window")
    args = ap.parse_args()

    client, model, backend = make_client()
    if args.context_limit:
        client = ContextLimitedClient(client, args.context_limit)
        backend += f" (context limited to {args.context_limit})"
    print(f"backend={backend} model={model}", file=sys.stderr)
    from agent.data import news_index
    news_index()                                   # load the embedder once, before the threads start
    jobs = [(a, QUERY_BY_ID[qid], t) for t in range(args.trials) for a in args.agents for qid in args.queries]
    OUT.mkdir(exist_ok=True)
    runs = []
    with ThreadPoolExecutor(args.workers) as ex:
        futs = {ex.submit(run_one, a, q, client, model): (a, q, t) for a, q, t in jobs}
        for i, f in enumerate(as_completed(futs), 1):
            a, q, t = futs[f]
            r = f.result()
            r.update(trial=t, model=model, backend=backend)
            runs.append(r)
            print(f"[{i}/{len(jobs)}] {a:16s} {q.id:4s} t{t} {'PASS' if r['passed'] else 'FAIL':4s} "
                  f"{r['failure'] or '':16s} tools={r['tool_calls']:2d} tok={r['tokens']:6d} {r['seconds']}s",
                  file=sys.stderr)
    suffix = f"_{args.tag}" if args.tag else ""
    with open(OUT / f"runs{suffix}.jsonl", "w") as f:
        for r in sorted(runs, key=lambda r: (AGENTS.index(r["agent"]), r["qid"], r["trial"])):
            f.write(json.dumps(r, default=str) + "\n")
    m = summarize(runs)
    (OUT / f"metrics{suffix}.json").write_text(json.dumps(m, indent=2))
    md = to_markdown(m, AGENTS)
    (OUT / f"metrics{suffix}.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
