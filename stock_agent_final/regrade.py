"""Re-grade saved runs with the current checks in agent/queries.py (no model calls).

    python regrade.py            # rewrites results/runs_*.jsonl verdicts and results/metrics_*.md / .json
"""
import json
from pathlib import Path

from agent.queries import QUERY_BY_ID
from evaluate import AGENTS, OUT, grade, summarize, to_markdown

for path in sorted(OUT.glob("runs_*.jsonl")):
    runs = [json.loads(l) for l in open(path)]
    changed = 0
    for r in runs:
        before = r["passed"]
        grade(r, QUERY_BY_ID[r["qid"]])
        changed += before != r["passed"]
    path.write_text("".join(json.dumps(r, default=str) + "\n" for r in runs))
    tag = path.stem[len("runs"):]
    m = summarize(runs)
    (OUT / f"metrics{tag}.json").write_text(json.dumps(m, indent=2))
    (OUT / f"metrics{tag}.md").write_text(to_markdown(m, AGENTS))
    print(f"{path.name}: {changed} verdicts changed")
