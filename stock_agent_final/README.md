# US Stock Research Agent: Final (engineered)

The midterm agent (`../stock_agent/`) with harness, loop and context engineering added on top.
Same data, same 5 midterm queries, Mango 1.5-9B via Orion.

**Read `REPORT.md`** for the architecture, before/after metrics, traces, cost analysis and lessons.

Everything is in **`final.ipynb`**. Part 0 of the notebook holds the agent's code, one cell per module
(each cell starts with `%%module agent.<name>`, so the rest of the notebook imports it like a package):

| Cell | What |
|---|---|
| `agent.make_data` / `agent.data` | the seeded synthetic dataset, built in memory |
| `agent.naive` | midterm agent, unchanged (baseline) |
| `agent.tools` | tools: the 4 midterm tools + `get_return`, `screen_stocks` |
| `agent.harness` | validation/repair, error recovery, guardrails, output validation |
| `agent.state` | `AgentState` (working memory, to-dos, token counts) |
| `agent.context` | system prompt, dynamic tool selection, result formatting, compaction |
| `agent.loop` | control loop, stop conditions, verifier; `Config` flags + `CONFIGS` layers |
| `agent.llm` | Orion / HF client with retries, simulated 16k context limit |
| `agent.queries` | 16 test queries + 6 held-out, ground truth and checks |
| `agent.evaluate` | `evaluate()` batch evaluation → `results/`, `regrade()` re-grades saved runs (no model calls) |
| `agent.demo` | `demo()` live demo (`:naive :full :compare :16k :262k :quit`) |

```python
from agent.demo import demo
demo("Rank all eight stocks by their Q3 2025 return (July 1 close to September 30 close).", compare=True, context_limit=16384)
```

Needs `ORION_API_KEY` in a `.env` file (the notebook looks in its folder and the folders above it).
