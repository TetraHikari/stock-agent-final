"""The midterm agent, unchanged: same 4 tools, same schemas, same system prompt, same loop.

Only instrumentation was added (token counts, a trace with tool outputs, a crash record) so it can be
measured next to the engineered agent. The control flow is line-for-line the midterm's `run_agent`.
"""
import ast
import json
import operator
import time

import numpy as np

from .data import companies, news, news_index, prices

# ---------------------------------------------------------------- midterm tools (verbatim)

def get_price_history(ticker, start_date, end_date):
    df = prices[(prices.ticker == ticker.upper()) & (prices.date >= start_date) & (prices.date <= end_date)]
    if df.empty:
        return {"error": f"no price data for {ticker} between {start_date} and {end_date}"}
    return {"ticker": ticker.upper(), "rows": df[["date", "close", "volume"]].to_dict(orient="records")}


def get_company_info(ticker):
    info = companies.get(ticker.upper())
    if info is None:
        return {"error": f"unknown ticker {ticker}"}
    return {"ticker": ticker.upper(), **info}


def search_news(query, ticker=None, k=3):
    embedder, news_vecs = news_index()
    q = embedder.encode([query], normalize_embeddings=True)[0]
    scores = news_vecs @ q
    order = np.argsort(-scores)
    hits = []
    for i in order:
        if ticker and news[i]["ticker"] != ticker.upper():
            continue
        hits.append({**news[i], "score": round(float(scores[i]), 3)})
        if len(hits) == k:
            break
    return {"results": hits}


_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.Pow: operator.pow, ast.USub: operator.neg, ast.UAdd: operator.pos}


def _eval(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp):
        return _OPS[type(node.op)](_eval(node.left), _eval(node.right))
    if isinstance(node, ast.UnaryOp):
        return _OPS[type(node.op)](_eval(node.operand))
    raise ValueError("only numbers and + - * / ** ( ) are allowed")


def calculator(expression):
    return {"expression": expression, "result": round(_eval(ast.parse(expression, mode="eval").body), 6)}


TOOL_FUNCS = {f.__name__: f for f in [get_price_history, get_company_info, search_news, calculator]}

TOOLS = [
    {"type": "function", "function": {
        "name": "get_price_history",
        "description": "Get daily closing prices and volume for one US stock ticker between two dates (inclusive). "
                       "Data covers 2025-07-01 to 2025-10-31, trading days only. For a single day use the same start and end date.",
        "parameters": {"type": "object", "properties": {
            "ticker": {"type": "string", "description": "Stock ticker symbol, e.g. AAPL"},
            "start_date": {"type": "string", "description": "Start date, YYYY-MM-DD"},
            "end_date": {"type": "string", "description": "End date, YYYY-MM-DD"}},
            "required": ["ticker", "start_date", "end_date"]}}},
    {"type": "function", "function": {
        "name": "get_company_info",
        "description": "Get the company profile and fundamentals for a ticker: name, sector, industry, market cap (USD billions), "
                       "P/E ratio, trailing EPS, dividend yield (%), trailing revenue (USD billions), next earnings date.",
        "parameters": {"type": "object", "properties": {
            "ticker": {"type": "string", "description": "Stock ticker symbol, e.g. MSFT"}},
            "required": ["ticker"]}}},
    {"type": "function", "function": {
        "name": "search_news",
        "description": "Semantic search over financial news articles. Returns the most relevant articles with date, ticker, "
                       "headline and body. Use it to find out why a stock moved or when an event happened. "
                       "Macro news (e.g. Fed decisions) uses ticker MACRO.",
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string", "description": "Natural-language search query"},
            "ticker": {"type": "string", "description": "Optional: only return articles about this ticker"},
            "k": {"type": "integer", "description": "Number of results to return (default 3)"}},
            "required": ["query"]}}},
    {"type": "function", "function": {
        "name": "calculator",
        "description": "Evaluate an arithmetic expression with numbers and + - * / ** and parentheses. "
                       "Use for percentage changes, differences and averages, e.g. '(187.03 - 207.0) / 207.0 * 100'.",
        "parameters": {"type": "object", "properties": {
            "expression": {"type": "string", "description": "Arithmetic expression to evaluate"}},
            "required": ["expression"]}}},
]

SYSTEM = (
    "You are a US stock research assistant. Answer questions using ONLY the provided tools and their results. "
    "Available tickers: AAPL, MSFT, NVDA, AMZN, META, TSLA, JPM, XOM. Data covers 2025-07-01 to 2025-10-31. "
    "Use the calculator for any arithmetic. Give a short final answer with the key numbers."
)


# ---------------------------------------------------------------- midterm loop (+ instrumentation only)

def run_naive(user_msg, client, model, max_steps=8, verbose=False):
    rec = {"agent": "naive", "query": user_msg, "answer": None, "trace": [], "llm_calls": 0,
           "prompt_tokens": 0, "completion_tokens": 0, "stop_reason": None, "error": None,
           "max_prompt_tokens": 0}
    t0 = time.time()
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user_msg}]
    try:
        for step in range(1, max_steps + 1):
            resp = client.chat.completions.create(model=model, messages=messages, tools=TOOLS, temperature=0)
            _count(rec, resp)
            msg = resp.choices[0].message

            if not msg.tool_calls:                                   # model gave a final answer
                rec["answer"], rec["stop_reason"] = msg.content, "final_answer"
                if verbose:
                    print(f"\n[step {step}] FINAL ANSWER:\n{msg.content}")
                break

            messages.append({"role": "assistant", "content": msg.content or "",
                             "tool_calls": [tc.model_dump() for tc in msg.tool_calls]})
            for tc in msg.tool_calls:
                name, args = tc.function.name, json.loads(tc.function.arguments)
                result = TOOL_FUNCS[name](**args)
                rec["trace"].append({"step": step, "tool": name, "args": args,
                                     "status": "error" if "error" in result else "ok",
                                     "output": json.dumps(result)})
                if verbose:
                    print(f"[step {step}] {name}({args}) -> {json.dumps(result)[:200]}")
                messages.append({"role": "tool", "tool_call_id": tc.id, "content": json.dumps(result)})
        else:
            rec["stop_reason"] = "step_limit"
    except Exception as e:                     # the midterm's try_query: a crash is logged, not retried
        rec["stop_reason"], rec["error"] = "crash", f"{type(e).__name__}: {e}"[:500]
        if verbose:
            print(f"\n[AGENT CRASHED] {rec['error']}")
    rec["seconds"] = round(time.time() - t0, 1)
    return rec


def _count(rec, resp):
    rec["llm_calls"] += 1
    if resp.usage:
        rec["prompt_tokens"] += resp.usage.prompt_tokens
        rec["completion_tokens"] += resp.usage.completion_tokens
        rec["max_prompt_tokens"] = max(rec["max_prompt_tokens"], resp.usage.prompt_tokens)
