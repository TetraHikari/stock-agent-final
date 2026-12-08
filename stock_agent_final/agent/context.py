"""Context engineering: what the model sees on each call.

  SYSTEM_PROMPT   rewritten to target the failures in the midterm log (over-fetching, no-op calculator
                  calls, silent assumptions, repeating news numbers unchecked, guessing outside the data)
  route/select    DYNAMIC TOOL SELECTION: tools offered depend on what the question asks for
  format_result   TOOL RESULT FORMATTING: long price histories become a summary, news bodies are trimmed
  compact         CONTEXT MANAGEMENT: old tool results are replaced by their one-line digests once the
                  prompt passes a fraction of the context budget (the facts survive in working memory)
"""
import json
import re

from .data import FIRST_DAY, LAST_DAY, TICKERS
from .naive import SYSTEM as MIDTERM_SYSTEM
from .naive import TOOLS as MIDTERM_TOOLS

MAX_ROWS = 10                # price histories longer than this are summarised

SYSTEM_PROMPT = f"""You are a US stock research assistant working over a fixed dataset. Use tools for every fact.

## Data
- Tickers: {', '.join(TICKERS)} only. Other companies (Google, Netflix, ...) are NOT in the data: say so, do not guess.
- Daily closes from {FIRST_DAY} to {LAST_DAY}, trading days only (no weekends or market holidays).
  Questions about dates outside this window cannot be answered: say the data does not cover them.
- Company names are fine as tool arguments (e.g. "Apple"); the harness maps them to tickers.

## Choosing tools (fetch the least data that answers the question)
- A return / % change between two dates -> get_return (one call per ticker). Do NOT pull a whole price history for this.
- A close on one day -> get_price_history with start_date = end_date.
- Averages, highs/lows, biggest daily moves over a period -> get_price_history for that period (it returns a summary).
- Filtering by sector, P/E or dividend -> screen_stocks once, not get_company_info for every ticker.
- "Why did it move / what happened" -> search_news (with the ticker, or ticker "MACRO" for the Fed / economy).
- calculator only for real arithmetic (differences, ratios, sums). Never call it on a single number.
- Independent lookups (several tickers) can be requested in the same turn.

## Rules
1. Every number in your answer must come from a tool result or the calculator. Do not do arithmetic in your head.
2. If a news article states a price move, check it against get_return before repeating it.
3. If the market was closed on a requested date, say so and say which trading day you used instead.
4. If a tool returns an error, read its hint and fix the arguments. Do not repeat a call that failed.
5. State any assumption you made (e.g. which dates define "September").
6. When the working memory below already contains what the question needs, stop calling tools and answer.

## Answer format
Short and direct: the answer first, then the key numbers (with dates), then one line on sources/assumptions."""

# ---------------------------------------------------------------- tool schemas (extended set)
_P = {"ticker": {"type": "string", "description": "Ticker (e.g. AAPL) or company name"},
      "start_date": {"type": "string", "description": "YYYY-MM-DD"},
      "end_date": {"type": "string", "description": "YYYY-MM-DD"}}

SCHEMAS = {
    "get_price_history": {"type": "function", "function": {
        "name": "get_price_history",
        "description": f"Daily closes for one ticker between two dates (inclusive), {FIRST_DAY} to {LAST_DAY}. "
                       f"Up to {MAX_ROWS} days are listed row by row; longer ranges return a summary (first/last close, "
                       "change %, mean, low, high, biggest daily moves). For one day use start_date = end_date.",
        "parameters": {"type": "object", "properties": dict(_P), "required": ["ticker", "start_date", "end_date"]}}},
    "get_return": {"type": "function", "function": {
        "name": "get_return",
        "description": "Percentage return of one ticker from the close on start_date to the close on end_date, "
                       "computed exactly. Use this for any 'how much did X gain/lose', 'which performed better', "
                       "ranking or one-day-move question. If a date is not a trading day, the last close before it is used.",
        "parameters": {"type": "object", "properties": dict(_P), "required": ["ticker", "start_date", "end_date"]}}},
    "get_company_info": {"type": "function", "function": {
        "name": "get_company_info",
        "description": "Profile and fundamentals for one ticker: name, sector, industry, market cap (USD billions), "
                       "P/E, EPS, dividend yield (%), trailing revenue (USD billions), next earnings date.",
        "parameters": {"type": "object", "properties": {"ticker": _P["ticker"]}, "required": ["ticker"]}}},
    "screen_stocks": {"type": "function", "function": {
        "name": "screen_stocks",
        "description": "Filter all 8 stocks by fundamentals in one call. Returns ticker, name, sector, P/E, dividend "
                       "yield, market cap and revenue for each match. All filters are optional; no filters = all stocks.",
        "parameters": {"type": "object", "properties": {
            "sector": {"type": "string", "description": "Technology, Consumer Discretionary, Communication Services, Financials or Energy"},
            "max_pe": {"type": "number", "description": "keep P/E strictly below this"},
            "min_pe": {"type": "number", "description": "keep P/E strictly above this"},
            "min_dividend_yield": {"type": "number", "description": "keep dividend yield (%) strictly above this"},
            "max_dividend_yield": {"type": "number", "description": "keep dividend yield (%) strictly below this"}},
            "required": []}}},
    "search_news": {"type": "function", "function": {
        "name": "search_news",
        "description": "Semantic search over financial news. Returns date, ticker, headline and body. Use it to explain "
                       "why a stock moved or when an event happened. Fed / macro news has ticker MACRO.",
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string", "description": "What to look for"},
            "ticker": {"type": "string", "description": "Optional: only this ticker (or MACRO)"},
            "k": {"type": "integer", "description": "Results to return, 1-5 (default 3)"},
            "start_date": {"type": "string", "description": "Optional: earliest article date, YYYY-MM-DD"},
            "end_date": {"type": "string", "description": "Optional: latest article date, YYYY-MM-DD"}},
            "required": ["query"]}}},
    "calculator": {"type": "function", "function": {
        "name": "calculator",
        "description": "Evaluate arithmetic: numbers, + - * / ** ( ) and abs, round, min, max, sqrt, sum, avg. "
                       "Example: '(176.14 - 186.29) / 186.29 * 100'. Not for looking up a single value.",
        "parameters": {"type": "object", "properties": {
            "expression": {"type": "string", "description": "Arithmetic expression"}},
            "required": ["expression"]}}},
}
MIDTERM_NAMES = [t["function"]["name"] for t in MIDTERM_TOOLS]

# ---------------------------------------------------------------- routing (dynamic tool selection)
_RULES = {
    "news": r"\bwhy\b|news|reason|explain|cause|behind|event|announce|\bfed\b|federal|react|report|"
            r"earnings|happen|decid|decision|catalyst",
    "screen": r"sector|p/?e\b|p/e ratio|dividend|yield|screen|among|market cap|bigger|largest company|"
              r"technology|tech\b|energy|financials|consumer|communication",
    "return": r"return|perform|change|gain|los[te]|drop|fell|fall|rise|rose|move|better|worse|rank|react|"
              r"up\b|down\b|biggest|largest|worst|best|how much",
    "price": r"price|close|closing|trade|average|mean|high|low|level|worth",
    "fundamentals": r"p/?e|eps|dividend|market cap|revenue|sector|industry|earnings date|price-to-sales|ratio",
}
CORE = ["get_price_history", "get_return", "get_company_info", "calculator"]


def route(query):
    q = query.lower()
    intents = {k for k, rx in _RULES.items() if re.search(rx, q)}
    return intents or {"price", "return", "news", "screen", "fundamentals"}


def select_tools(state, cfg, extra=()):
    """Tool schemas offered on this step."""
    if cfg.tool_set == "midterm":
        names = list(MIDTERM_NAMES)
    elif not cfg.dynamic_tools:
        names = list(SCHEMAS)
    else:
        names = list(CORE)
        if "screen" in state.intents or state.wants_all:
            names.append("screen_stocks")
        if "news" in state.intents:
            names.append("search_news")
    for n in extra:                               # a tool the model asked for anyway gets added back
        if n in SCHEMAS and n not in names:
            names.append(n)
    state.tools_offered = names
    if cfg.tool_set == "midterm":
        return [t for t in MIDTERM_TOOLS if t["function"]["name"] in names]
    return [SCHEMAS[n] for n in names]


def system_message(state, cfg):
    base = SYSTEM_PROMPT if cfg.prompt == "engineered" else MIDTERM_SYSTEM
    return base + ("\n\n" + state.working_memory() if cfg.working_memory else "")


# ---------------------------------------------------------------- result formatting
def price_summary(rows):
    closes = [r["close"] for r in rows]
    moves = [(rows[i]["date"], round((closes[i] - closes[i - 1]) / closes[i - 1] * 100, 2))
             for i in range(1, len(rows))]
    lo, hi = min(range(len(rows)), key=closes.__getitem__), max(range(len(rows)), key=closes.__getitem__)
    s = {"days": len(rows), "first_date": rows[0]["date"], "first_close": closes[0],
         "last_date": rows[-1]["date"], "last_close": closes[-1],
         "change_pct": round((closes[-1] - closes[0]) / closes[0] * 100, 2),
         "mean_close": round(sum(closes) / len(closes), 2),
         "min_close": closes[lo], "min_date": rows[lo]["date"], "max_close": closes[hi], "max_date": rows[hi]["date"]}
    if moves:
        dn, up = min(moves, key=lambda m: m[1]), max(moves, key=lambda m: m[1])
        s.update(biggest_daily_drop={"date": dn[0], "pct": dn[1]}, biggest_daily_gain={"date": up[0], "pct": up[1]})
    return s


def format_result(name, raw):
    """Concise, model-facing text for a raw tool result."""
    if name == "get_price_history":
        rows = raw["rows"]
        if len(rows) <= MAX_ROWS:
            return f"{raw['ticker']} daily closes:\n" + "\n".join(
                f"{r['date']}: close {r['close']}, volume {r['volume']:,}" for r in rows)
        s = price_summary(rows)
        return (f"{raw['ticker']} summary of {s['days']} trading days {s['first_date']}..{s['last_date']} "
                f"(rows not listed; ask for a shorter range if you need specific days):\n" + json.dumps(s))
    if name == "search_news":
        return "\n".join(f"[{h['date']}] {h['ticker']} | {h['headline']}\n  {h['body'][:400]}"
                         for h in raw["results"]) or "no matching articles"
    if name == "screen_stocks":
        return json.dumps(raw)
    return json.dumps(raw)


# ---------------------------------------------------------------- context management
def estimate_tokens(messages):
    return sum(len(json.dumps(m, default=str)) for m in messages) // 3


def compact(messages, state, keep_last=1):
    """Replace tool results from steps before the last `keep_last` steps with their one-line digests.

    The message structure (assistant tool_calls + matching tool messages) is kept, so the chat template stays
    valid; only the tool message content shrinks. Returns the number of messages compacted.
    """
    cutoff = state.step - keep_last
    n = 0
    for m in messages:
        if m["role"] == "tool" and m.get("_step", cutoff + 1) <= cutoff and not m.get("_compacted"):
            m["content"] = "[compacted by harness; digest] " + m.get("_summary", "")
            m["_compacted"] = True
            n += 1
    if n:
        state.compactions += 1
    return n
