"""Live demo: type questions, watch the trace.

    python demo.py                                   # engineered agent, interactive
    python demo.py "Rank all eight stocks by Q3 2025 return"
    python demo.py --agent naive --context-limit 16384 "..."   # the midterm agent on the midterm's 16k window
    python demo.py --compare "..."                   # naive and engineered, one after the other

Commands inside the prompt:  :naive  :full  :compare  :16k  :262k  :quit
"""
import argparse

from agent.llm import ContextLimitedClient, make_client
from agent.loop import CONFIGS, run_engineered
from agent.naive import run_naive


def show(agent, q, client, model):
    print(f"\n================ {agent.upper()} ================")
    if agent == "naive":
        r = run_naive(q, client, model, verbose=True)
    else:
        r = run_engineered(q, client, model, CONFIGS[agent], verbose=True)
    if not r.get("answer"):
        print(f"\n[no answer] stop_reason={r['stop_reason']} error={r.get('error')}")
    print(f"\n-- {agent}: {len(r['trace'])} tool calls, {r['llm_calls']} LLM calls, "
          f"{r['prompt_tokens'] + r['completion_tokens']:,} tokens (largest prompt {r['max_prompt_tokens']:,}), "
          f"{r['seconds']}s, stop={r['stop_reason']}"
          + (f", compactions={r['compactions']}, verifier revisions={r['revisions']}" if agent != "naive" else ""))
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("query", nargs="*")
    ap.add_argument("--agent", default="full", choices=["naive", *CONFIGS])
    ap.add_argument("--compare", action="store_true")
    ap.add_argument("--context-limit", type=int, default=0)
    args = ap.parse_args()

    base, model, backend = make_client()
    limit = args.context_limit
    agents = ["naive", "full"] if args.compare else [args.agent]
    print(f"backend={backend} model={model} context_limit={limit or 'native'}")

    def client():
        return ContextLimitedClient(base, limit) if limit else base

    if args.query:
        for a in agents:
            show(a, " ".join(args.query), client(), model)
        return
    while True:
        try:
            q = input(f"\n[{'+'.join(agents)} | ctx {limit or 'native'}] ask> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not q:
            continue
        if q in (":q", ":quit", ":exit"):
            return
        if q in (":naive", ":full", ":harness", ":harness+context"):
            agents = [q[1:]]; continue
        if q == ":compare":
            agents = ["naive", "full"]; continue
        if q == ":16k":
            limit = 16384; continue
        if q == ":262k":
            limit = 0; continue
        for a in agents:
            show(a, q, client(), model)


if __name__ == "__main__":
    main()
