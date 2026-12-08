# US Stock Research Agent: Final (engineered)

The midterm agent (`../stock_agent/`) with harness, loop and context engineering added on top.
Same data, same 5 midterm queries, Mango 1.5-9B via Orion.

**Read `REPORT.md`** for the architecture, before/after metrics, traces, cost analysis and lessons.

| Path | What |
|---|---|
| `agent/naive.py` | midterm agent, unchanged (baseline) |
| `agent/tools.py` | tools: the 4 midterm tools + `get_return`, `screen_stocks` |
| `agent/harness.py` | validation/repair, error recovery, guardrails, output validation |
| `agent/state.py` | `AgentState` (working memory, to-dos, token counts) |
| `agent/context.py` | system prompt, dynamic tool selection, result formatting, compaction |
| `agent/loop.py` | control loop, stop conditions, verifier; `Config` flags + `CONFIGS` layers |
| `agent/queries.py` | 16 test queries + 6 held-out, ground truth and checks |
| `evaluate.py` | batch evaluation → `results/` |
| `regrade.py` | re-grade saved runs after a grader change (no model calls) |
| `demo.py` | live demo CLI |
| `final_agent.ipynb` | runs everything end to end |

```bash
source ../.venv/bin/activate          # or: pip install openai sentence-transformers pandas numpy python-dotenv jupyter
python demo.py                        # :naive :full :compare :16k :262k :quit
python demo.py --compare --context-limit 16384 "Rank all eight stocks by their Q3 2025 return (July 1 close to September 30 close), from best to worst, with the percentage for each."
```

Needs `ORION_API_KEY` in `agentic_ai/.env`.
