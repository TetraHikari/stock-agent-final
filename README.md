# US Stock Research Agent

**Report (PDF): [stock_agent_final/REPORT.pdf](stock_agent_final/REPORT.pdf)**

A tool-calling stock research agent on Mango 1.5-9B (Orion API), in two stages. Each stage is **one self-contained
Jupyter notebook**: all the code and the (seeded, synthetic) dataset are built inside it.

| Notebook | What |
|---|---|
| [`stock_agent/midterm_all_in_one.ipynb`](stock_agent/midterm_all_in_one.ipynb) | **Midterm**: the naive agent and its failure log, plus the HF endpoint smoke test as an appendix. PDF: `stock_agent/stock_agent.pdf` |
| [`stock_agent_final/final.ipynb`](stock_agent_final/final.ipynb) | **Final**: the same agent with harness, loop and context engineering, plus the before/after evaluation (`evaluate()`, `regrade()`) and a live demo (`demo()`). Report: [`REPORT.md`](stock_agent_final/REPORT.md) / [`REPORT.pdf`](stock_agent_final/REPORT.pdf). Notebook PDF: `final_agent.pdf` |

`stock_agent_final/results/` holds the saved evaluation runs that the final notebook's results section reads.

## Run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env          # then put your ORION_API_KEY in .env
jupyter notebook stock_agent_final/final.ipynb
```
