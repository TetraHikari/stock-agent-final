"""Tools for the engineered agent: plain functions that return RAW Python data.

They assume their arguments are already valid (harness.py checks and repairs them first) and raise
ToolError when something cannot be answered. Turning raw data into short model-facing text is
context.py's job, not theirs.

Compared with the midterm: the same 4 tools (search_news gains optional date filters, calculator a
few safe functions), plus 2 aggregate tools that do in code what the midterm model had to do by
reading hundreds of rows: get_return and screen_stocks.
"""
import ast
import math
import operator

import numpy as np

from .data import TRADING_DAYS, companies, news, news_index, prices


class ToolError(Exception):
    """A tool failure the model can act on. `hint` says how to fix the call."""

    def __init__(self, message, hint=""):
        super().__init__(message)
        self.hint = hint


def _window(ticker, start_date, end_date):
    return prices[(prices.ticker == ticker) & (prices.date >= start_date) & (prices.date <= end_date)]


def get_price_history(ticker, start_date, end_date):
    df = _window(ticker, start_date, end_date)
    if df.empty:
        raise ToolError(f"no trading days for {ticker} between {start_date} and {end_date}",
                        hint="the market was closed for that whole range; use the nearest trading day")
    return {"ticker": ticker, "rows": df[["date", "close", "volume"]].to_dict(orient="records")}


def _close_at_or_before(ticker, day):
    """Close on `day`, or on the last trading day before it (markets closed on weekends/holidays)."""
    days = [d for d in TRADING_DAYS if d <= day]
    if not days:
        raise ToolError(f"{day} is before the first trading day in the data ({TRADING_DAYS[0]})")
    d = days[-1]
    row = prices[(prices.ticker == ticker) & (prices.date == d)]
    return d, float(row.close.iloc[0])


def get_return(ticker, start_date, end_date):
    """Percentage change from the close on start_date to the close on end_date, computed in code."""
    if start_date >= end_date:
        raise ToolError("start_date must be before end_date",
                        hint="for a one-day move use the previous trading day as start_date")
    d0, c0 = _close_at_or_before(ticker, start_date)
    d1, c1 = _close_at_or_before(ticker, end_date)
    if d0 == d1:
        raise ToolError(f"{start_date} and {end_date} resolve to the same trading day ({d0})",
                        hint="pick dates at least one trading day apart")
    return {"ticker": ticker, "start_date": d0, "start_close": c0, "end_date": d1, "end_close": c1,
            "return_pct": round((c1 - c0) / c0 * 100, 2),
            "requested": {"start_date": start_date, "end_date": end_date}}


def get_company_info(ticker):
    return {"ticker": ticker, **companies[ticker]}


def screen_stocks(sector=None, max_pe=None, min_pe=None, min_dividend_yield=None, max_dividend_yield=None):
    """Filter the 8-stock universe on fundamentals in one call (the midterm needed 8 get_company_info calls)."""
    out = []
    for t, c in sorted(companies.items()):
        if sector and sector.lower() not in c["sector"].lower():
            continue
        if max_pe is not None and c["pe_ratio"] >= max_pe:
            continue
        if min_pe is not None and c["pe_ratio"] <= min_pe:
            continue
        if min_dividend_yield is not None and c["dividend_yield_pct"] <= min_dividend_yield:
            continue
        if max_dividend_yield is not None and c["dividend_yield_pct"] >= max_dividend_yield:
            continue
        out.append({"ticker": t, "name": c["name"], "sector": c["sector"], "pe_ratio": c["pe_ratio"],
                    "dividend_yield_pct": c["dividend_yield_pct"], "market_cap_b": c["market_cap_b"],
                    "revenue_ttm_b": c["revenue_ttm_b"]})
    return {"filters": {k: v for k, v in dict(sector=sector, max_pe=max_pe, min_pe=min_pe,
                                                min_dividend_yield=min_dividend_yield,
                                                max_dividend_yield=max_dividend_yield).items() if v is not None},
            "matches": out}


def search_news(query, ticker=None, k=3, start_date=None, end_date=None):
    embedder, vecs = news_index()
    q = embedder.encode([query], normalize_embeddings=True)[0]
    scores = vecs @ q
    hits = []
    for i in np.argsort(-scores):
        n = news[i]
        if ticker and n["ticker"] != ticker:
            continue
        if start_date and n["date"] < start_date or end_date and n["date"] > end_date:
            continue
        hits.append({**n, "score": round(float(scores[i]), 3)})
        if len(hits) == k:
            break
    return {"results": hits}


# --- calculator: same safe AST evaluator as the midterm, plus a few whitelisted functions
_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.Pow: operator.pow, ast.USub: operator.neg, ast.UAdd: operator.pos}
_FUNCS = {"abs": abs, "round": round, "min": min, "max": max, "sqrt": math.sqrt,
          "sum": lambda *a: sum(a), "avg": lambda *a: sum(a) / len(a), "mean": lambda *a: sum(a) / len(a)}


def _eval(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.left), _eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.operand))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCS:
        return _FUNCS[node.func.id](*[_eval(a) for a in node.args])
    if isinstance(node, (ast.List, ast.Tuple)):          # avg([1,2,3]) -> avg(1,2,3)
        raise ToolError("lists are not supported", hint="pass numbers directly: avg(1, 2, 3)")
    raise ToolError("unsupported expression", hint="use numbers, + - * / ** ( ) and abs/round/min/max/sum/avg/sqrt")


def calculator(expression):
    try:
        value = _eval(ast.parse(expression, mode="eval").body)
    except ZeroDivisionError:
        raise ToolError("division by zero")
    except SyntaxError:
        raise ToolError(f"cannot parse {expression!r}", hint="write a plain arithmetic expression")
    return {"expression": expression, "result": round(value, 6)}


TOOL_FUNCS = {f.__name__: f for f in
              [get_price_history, get_return, get_company_info, screen_stocks, search_news, calculator]}
