# US Stock Research Agent (midterm checkpoint)

A deliberately simple tool-calling agent: **Mango 1.5 9B** + 4 tools + a basic loop (no frameworks, no ReAct, no retries).
It answers questions about 8 US stocks and is meant to work on easy queries and break on harder ones.

## Files

| File | What it is |
|---|---|
| `midterm_all_in_one.ipynb` | **Everything in one notebook**: the original notebook below, the dataset generator and the endpoint smoke test, with no data files needed |
| `stock_agent.ipynb` | **The submission.** Problem description, agent, 5-query failure log, summary of failures |
| `data/` | Synthetic but consistent data: `prices.csv` (8 tickers, 2025-07-01 to 2025-10-31), `companies.json`, `news.json`, and `make_data.py` that generated them (seeded) |
| `test_hf_endpoint.ipynb` | Smoke test for the self-hosted model endpoint (connection, chat, tool calling, latency) |

## Tools

| Tool | Kind | Does |
|---|---|---|
| `get_price_history(ticker, start_date, end_date)` | database lookup | daily closes and volume |
| `get_company_info(ticker)` | database lookup | sector, P/E, EPS, dividend yield, market cap, revenue |
| `search_news(query, ticker=None, k=3)` | RAG | embedding search (all-MiniLM-L6-v2) over 17 news articles |
| `calculator(expression)` | calculation | safe arithmetic, so the model does not do math in its head |

## Running it

```bash
pip install openai sentence-transformers pandas numpy python-dotenv
```

Create a `.env` here (never commit it), then run all cells from this folder:

- **Orion (default):** `ORION_API_KEY=...`
- **Self-hosted HF endpoint (used for the logged runs):** `HF_ENDPOINT_URL=...`, `HF_TOKEN=hf_...`, `MODEL_NAME=mango`

## Result

4 of 5 queries correct. The failure: ranking all 8 stocks fetched ~500 daily rows and overflowed the
16,384-token context before the model could compute anything. Details and the other observed weaknesses
(over-fetching, wasted steps, unstated assumptions, unverified claims) are in the notebook.

## Model note

No Orion key was available, so the logged runs used the same weights (`CMKL/MANGO1.5-Qwen3.5-9B`) served with vLLM on a
Hugging Face Inference Endpoint (1x L40S, tool parser `qwen3_coder`). The code defaults to Orion.
