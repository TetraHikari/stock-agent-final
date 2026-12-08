# US Stock Research Agent

**Report (PDF): [stock_agent_final/REPORT.pdf](stock_agent_final/REPORT.pdf)**

A tool-calling stock research agent on Mango 1.5-9B (Orion API), in two stages.

| Folder | What |
|---|---|
| [`stock_agent/`](stock_agent/) | **Midterm**: the naive agent, its failure log, and the dataset (`data/`). PDF: `stock_agent.pdf` |
| [`stock_agent_final/`](stock_agent_final/) | **Final**: the same agent with harness, loop and context engineering, plus a before/after evaluation. Report: [`REPORT.md`](stock_agent_final/REPORT.md) / [`REPORT.pdf`](stock_agent_final/REPORT.pdf). Notebook PDF: `final_agent.pdf` |

The final code reads the dataset from `stock_agent/data/`, so keep both folders together.

## Run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env          # then put your ORION_API_KEY in .env
cd stock_agent_final
python demo.py                # interactive demo
jupyter notebook final_agent.ipynb
```
