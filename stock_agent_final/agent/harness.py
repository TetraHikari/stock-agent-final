"""Harness engineering: everything between "the model asked for a tool" and "the model sees a result".

    model tool call
        -> parse_args        malformed JSON is repaired or bounced back with the parse error
        -> validate_and_fix  INPUT VALIDATION + ERROR RECOVERY: normalise tickers/names/dates, clamp ranges to
                             the data, swap reversed dates, turn a closed-market day into a corrected call
        -> guard             GUARDRAILS: block repeats of failed or finished calls, no-op calculator calls,
                             runaway tool use
        -> tool              run it (tools.py); a ToolError becomes a structured error with a hint
        -> record            store facts + numbers in AgentState, format the result (context.py)
    final answer
        -> ungrounded_numbers  OUTPUT VALIDATION: numbers in the answer must come from tool results

Every outcome has a status (ok / repaired / error / blocked) that is logged in the trace.
"""
import json
import re
from datetime import date

from dateutil import parser as dateparser

from . import context
from .data import FIRST_DAY, LAST_DAY, TICKERS, TRADING_DAYS, companies
from .state import AgentState, ToolCall
from .tools import TOOL_FUNCS, ToolError

MAX_TOOL_CALLS = 30          # hard ceiling per query (guardrail against runaway loops)

# company names and common aliases -> ticker. Tickers we do NOT have are listed so the error is explicit.
ALIASES = {"apple": "AAPL", "microsoft": "MSFT", "nvidia": "NVDA", "amazon": "AMZN", "meta": "META",
           "facebook": "META", "meta platforms": "META", "tesla": "TSLA", "jpmorgan": "JPM",
           "jp morgan": "JPM", "jpmorgan chase": "JPM", "chase": "JPM", "exxon": "XOM", "exxon mobil": "XOM",
           "exxonmobil": "XOM"}
NOT_COVERED = {"GOOG", "GOOGL", "ALPHABET", "GOOGLE", "NFLX", "NETFLIX", "AMD", "INTC", "INTEL", "IBM",
               "ORCL", "ORACLE", "BAC", "WMT", "WALMART", "BRK.B", "BRK", "SPY", "QQQ"}
HOLIDAYS = {"2025-07-04": "Independence Day", "2025-09-01": "Labor Day"}
SECTORS = sorted({c["sector"] for c in companies.values()})


# ====================================================================== input validation + repair

def normalize_ticker(raw, allow_macro=False):
    """Return (TICKER, note). Accepts tickers in any case, '$AAPL', and company names."""
    s = str(raw or "").strip().lstrip("$").strip()
    if not s:
        raise ToolError("ticker is empty", hint=f"use one of {', '.join(TICKERS)}")
    up = s.upper()
    if up in TICKERS:
        return up, None if s == up else f"ticker '{s}' normalised to {up}"
    if allow_macro and up in {"MACRO", "FED", "FOMC", "FEDERAL RESERVE", "ECONOMY"}:
        return "MACRO", None if up == "MACRO" else f"'{s}' mapped to MACRO (macro news)"
    low = re.sub(r"[.,]|\b(inc|corp|corporation|co|ltd|platforms|the)\b", "", s.lower()).strip()
    low = re.sub(r"\s+", " ", low)
    if low in ALIASES:
        return ALIASES[low], f"'{s}' resolved to ticker {ALIASES[low]}"
    for alias, t in ALIASES.items():                      # e.g. "Apple Inc" / "Tesla Motors"
        if low.startswith(alias):
            return t, f"'{s}' resolved to ticker {t}"
    if up in NOT_COVERED or low.upper() in NOT_COVERED:
        raise ToolError(f"{s} is not in this dataset",
                        hint=f"only {', '.join(TICKERS)} are available; tell the user this stock is not covered")
    raise ToolError(f"unknown ticker '{s}'", hint=f"available tickers: {', '.join(TICKERS)}")


def normalize_date(raw, field):
    """Return (YYYY-MM-DD, note). Accepts 'September 6, 2025', '9/6/2025', '2025/09/06', ..."""
    s = str(raw or "").strip()
    if not s:
        raise ToolError(f"{field} is empty", hint="use YYYY-MM-DD")
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", s):
        try:
            date.fromisoformat(s)
            return s, None
        except ValueError:
            raise ToolError(f"{field} '{s}' is not a real calendar date", hint="check the day of the month")
    try:
        d = dateparser.parse(s, default=dateparser.parse("2025-01-01")).date().isoformat()
    except (ValueError, OverflowError):
        raise ToolError(f"cannot read {field} '{s}'", hint="use YYYY-MM-DD")
    return d, f"{field} '{s}' read as {d}"


def _coverage_error(start, end):
    return ToolError(f"no data for {start}..{end}: the dataset only covers {FIRST_DAY} to {LAST_DAY}",
                     hint="do not guess; tell the user the requested period is outside the available data")


def _closed_reason(d):
    if d in HOLIDAYS:
        return f"{HOLIDAYS[d]} (market holiday)"
    wd = date.fromisoformat(d).strftime("%A")
    return f"a {wd} (market closed)" if wd in ("Saturday", "Sunday") else "not a trading day"


def _neighbours(d):
    before = [x for x in TRADING_DAYS if x < d]
    after = [x for x in TRADING_DAYS if x > d]
    return (before[-1] if before else None), (after[0] if after else None)


def _num(v, field):
    if v is None or v == "":
        return None
    try:
        return float(str(v).replace("%", "").replace(",", "").strip())
    except ValueError:
        raise ToolError(f"{field} must be a number, got {v!r}")


def validate_and_fix(name, args):
    """Return (fixed_args, notes). Raise ToolError when the call cannot be repaired."""
    notes = []
    schema = context.SCHEMAS.get(name)
    if schema is None:
        raise ToolError(f"unknown tool '{name}'", hint=f"available tools: {', '.join(TOOL_FUNCS)}")
    props = schema["function"]["parameters"]["properties"]
    extra = [k for k in args if k not in props]
    for k in extra:
        notes.append(f"ignored unknown argument '{k}'")
        args.pop(k)
    missing = [k for k in schema["function"]["parameters"].get("required", []) if args.get(k) in (None, "")]
    if missing and not (name == "search_news" and missing == ["query"] and args.get("ticker")):
        raise ToolError(f"missing required argument(s): {', '.join(missing)}")

    def note(n):
        if n:
            notes.append(n)

    if name in ("get_price_history", "get_return"):
        t, n = normalize_ticker(args["ticker"]); note(n)
        s, n = normalize_date(args["start_date"], "start_date"); note(n)
        e, n = normalize_date(args["end_date"], "end_date"); note(n)
        if s > e:
            s, e = e, s
            notes.append("start_date and end_date were reversed; swapped them")
        if e < FIRST_DAY or s > LAST_DAY:
            raise _coverage_error(s, e)
        if name == "get_price_history":
            if s < FIRST_DAY:
                notes.append(f"start_date clamped to first available day {FIRST_DAY}"); s = FIRST_DAY
            if e > LAST_DAY:
                notes.append(f"end_date clamped to last available day {LAST_DAY}"); e = LAST_DAY
            if s == e and s not in TRADING_DAYS:
                # ERROR RECOVERY: a closed-market day would return nothing. Re-issue the call for the
                # surrounding trading days instead and tell the model exactly what happened.
                prev, nxt = _neighbours(s)
                notes.append(f"{s} was {_closed_reason(s)}. Returned the previous trading day ({prev}) and the "
                             f"next one ({nxt}) instead. Tell the user the market was closed and which day you report.")
                s, e = prev or s, nxt or e
        else:  # get_return
            if s == e:
                raise ToolError("start_date equals end_date",
                                hint="for a one-day move, use the previous trading day as start_date")
            for d, field in ((s, "start_date"), (e, "end_date")):
                if d not in TRADING_DAYS and FIRST_DAY <= d <= LAST_DAY:
                    notes.append(f"{field} {d} was {_closed_reason(d)}; the close of the last trading day before it is used")
            if s < FIRST_DAY:
                raise ToolError(f"start_date {s} is before the first day in the data ({FIRST_DAY})",
                                hint=f"use {FIRST_DAY} or later, or tell the user the period is not covered")
            if e > LAST_DAY:
                notes.append(f"end_date {e} is after the last day in the data; {LAST_DAY} used instead"); e = LAST_DAY
        args.update(ticker=t, start_date=s, end_date=e)

    elif name == "get_company_info":
        t, n = normalize_ticker(args["ticker"]); note(n)
        args["ticker"] = t

    elif name == "screen_stocks":
        if args.get("sector"):
            sec = str(args["sector"]).strip().lower()
            sec = {"tech": "technology", "it": "technology", "information technology": "technology",
                   "banks": "financials", "financial": "financials", "finance": "financials",
                   "oil": "energy", "consumer": "consumer discretionary"}.get(sec, sec)
            match = [x for x in SECTORS if sec in x.lower()]
            if not match:
                raise ToolError(f"unknown sector '{args['sector']}'", hint=f"sectors: {', '.join(SECTORS)}")
            if match[0].lower() != str(args["sector"]).lower():
                notes.append(f"sector '{args['sector']}' read as {match[0]}")
            args["sector"] = match[0]
        for k in ("max_pe", "min_pe", "min_dividend_yield", "max_dividend_yield"):
            if k in args:
                args[k] = _num(args[k], k)
        args = {k: v for k, v in args.items() if v is not None}

    elif name == "search_news":
        if args.get("ticker"):
            t, n = normalize_ticker(args["ticker"], allow_macro=True); note(n)
            args["ticker"] = t
        else:
            args.pop("ticker", None)
        if not args.get("query"):
            args["query"] = f"{args['ticker']} stock news"
            notes.append("empty query: searched for the ticker's news instead")
        k = int(_num(args.get("k", 3), "k") or 3)
        if not 1 <= k <= 5:
            notes.append(f"k={k} clamped to 1..5")
        args["k"] = max(1, min(k, 5))
        for f in ("start_date", "end_date"):
            if args.get(f):
                args[f], n = normalize_date(args[f], f); note(n)

    elif name == "calculator":
        expr = str(args.get("expression", ""))
        clean = (expr.replace("$", "").replace(",", "").replace("%", "").replace("×", "*")
                 .replace("÷", "/").replace("^", "**").strip())
        if clean != expr:
            notes.append(f"expression cleaned to '{clean}'")
        args["expression"] = clean

    return args, notes


def parse_args(raw):
    """Model arguments arrive as a JSON string. Repair the common breakages before giving up."""
    if raw is None or raw.strip() == "":
        return {}
    try:
        out = json.loads(raw)
    except json.JSONDecodeError:
        try:
            out = json.loads(raw.replace("'", '"'))               # single-quoted JSON
        except json.JSONDecodeError as e:
            raise ToolError(f"arguments are not valid JSON ({e.msg})", hint="resend the call with valid JSON")
    if not isinstance(out, dict):
        raise ToolError("arguments must be a JSON object")
    return out


# ====================================================================== guardrails

def guard(name, args, state: AgentState):
    """Return a block message if the call should not run, else None."""
    if len(state.calls) >= MAX_TOOL_CALLS:
        return f"tool-call limit ({MAX_TOOL_CALLS}) reached; answer with what you have"
    for prev in state.previous(name, args):
        if prev.status in ("ok", "repaired"):
            return f"duplicate call: you already have this result -> {prev.summary}"
        if prev.status == "error":
            return f"this exact call already failed ({prev.summary}); change the arguments or stop"
    if name == "calculator":
        expr = args.get("expression", "")
        if not re.search(r"[-+*/]|\b(abs|round|min|max|sqrt|sum|avg|mean)\(", expr.lstrip("-")):
            return f"'{expr}' has no arithmetic to do; use the number directly without calling the calculator"
    return None


# ====================================================================== execution

def execute(name, raw_args, state: AgentState, cfg):
    """Run one tool call through the harness. Returns the ToolCall record (also appended to state)."""
    notes, status, args = [], "ok", {}
    try:
        args = parse_args(raw_args)
        if cfg.validate:
            args, notes = validate_and_fix(name, dict(args))
        elif name not in TOOL_FUNCS:
            raise ToolError(f"unknown tool '{name}'")
        if cfg.guardrails:
            block = guard(name, args, state)
            if block:
                rec = ToolCall(state.step, name, args, raw_args, "blocked", [block], block,
                               f"BLOCKED by harness: {block}")
                state.calls.append(rec)
                return rec
        raw = TOOL_FUNCS[name](**args)
        if cfg.validate and name == "search_news" and not raw["results"] and (args.get("start_date") or args.get("end_date")):
            # ERROR RECOVERY: articles are dated when published, usually the day BEFORE the price move the
            # model filters on. An empty date-filtered search is retried with the date filter removed.
            args = {k: v for k, v in args.items() if k not in ("start_date", "end_date")}
            notes.append("no articles in that exact date range; searched again without the date filter "
                         "(news is often published the day before the price move)")
            raw = TOOL_FUNCS[name](**args)
        status = "repaired" if notes else "ok"
        summary = record_facts(name, args, raw, state)
        text = context.format_result(name, raw) if cfg.format_results else json.dumps(raw)
        if notes:
            text = "NOTE: " + " | ".join(notes) + "\n" + text
    except ToolError as e:
        status = "error"
        summary = f"{name} failed: {e}" + (f" (hint: {e.hint})" if e.hint else "")
        text = json.dumps({"error": str(e), "hint": e.hint, "notes": notes} if cfg.validate else {"error": str(e)})
    except Exception as e:                  # a bug or bad argument type: never crash the loop
        status = "error"
        summary = f"{name} failed: {type(e).__name__}: {e}"
        text = json.dumps({"error": f"{type(e).__name__}: {e}",
                           "hint": "check the argument names and types against the tool schema"})
    rec = ToolCall(state.step, name, args, raw_args, status, notes, summary, text)
    state.calls.append(rec)
    return rec


def record_facts(name, args, raw, state: AgentState):
    """Write what a tool result taught us into state; return a one-line summary of it."""
    state.add_numbers(raw)
    if name == "get_price_history":
        rows, t = raw["rows"], raw["ticker"]
        state.covered.add(t)
        if len(rows) <= context.MAX_ROWS:
            for r in rows:
                state.add_fact(f"{t} close on {r['date']} = {r['close']}")
            return f"{t} closes: " + ", ".join(f"{r['date']} {r['close']}" for r in rows)
        s = context.price_summary(rows)
        state.add_numbers(s)
        fact = (f"{t} {rows[0]['date']}..{rows[-1]['date']}: first close {s['first_close']}, last close "
                f"{s['last_close']}, change {s['change_pct']}%, mean close {s['mean_close']}, "
                f"low {s['min_close']} ({s['min_date']}), high {s['max_close']} ({s['max_date']})")
        state.add_fact(fact)
        return fact
    if name == "get_return":
        state.covered.add(raw["ticker"])
        fact = (f"{raw['ticker']} return {raw['start_date']} -> {raw['end_date']} = {raw['return_pct']}% "
                f"({raw['start_close']} -> {raw['end_close']})")
        state.add_fact(fact)
        return fact
    if name == "get_company_info":
        c = raw
        fact = (f"{c['ticker']} ({c['name']}): sector {c['sector']}, P/E {c['pe_ratio']}, dividend yield "
                f"{c['dividend_yield_pct']}%, market cap {c['market_cap_b']}B, revenue {c['revenue_ttm_b']}B, "
                f"EPS {c['eps_ttm']}, next earnings {c['next_earnings']}")
        state.add_fact(fact)
        return fact
    if name == "screen_stocks":
        m = raw["matches"]
        fact = f"screen {raw['filters']}: " + (", ".join(
            f"{x['ticker']} (P/E {x['pe_ratio']}, div {x['dividend_yield_pct']}%, {x['sector']})" for x in m)
            if m else "no matches")
        state.add_fact(fact)
        return fact
    if name == "search_news":
        state.news_searched = True
        for h in raw["results"]:
            state.add_fact(f"news {h['date']} [{h['ticker']}]: {h['headline']}")
        return "news: " + "; ".join(f"{h['date']} {h['ticker']} {h['headline']}" for h in raw["results"])
    if name == "calculator":
        fact = f"calc {raw['expression']} = {raw['result']}"
        state.add_fact(fact)
        return fact
    return json.dumps(raw)[:200]


# ====================================================================== output validation

_DATE_RX = re.compile(r"\b\d{4}-\d{2}-\d{2}\b|\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s+\d{1,2}(?:st|nd|rd|th)?,?\s*(?:\d{4})?|\b\d{1,2}/\d{1,2}/\d{2,4}\b|\bq[1-4]\b", re.I)
_NUM_RX = re.compile(r"(?<![\w.])-?\$?\d[\d,]*(?:\.\d+)?")


def numbers_in(text):
    text = _DATE_RX.sub(" ", text or "")
    out = []
    for m in _NUM_RX.findall(text):
        try:
            out.append(float(m.replace("$", "").replace(",", "")))
        except ValueError:
            pass
    return out


def ungrounded_numbers(answer, state: AgentState):
    """Numbers in the answer that no tool result (and not the question) supports.

    Small integers (rank positions, counts, '25 basis points' style constants that are in the news text
    anyway) and years are ignored; a number counts as grounded if some tool number matches it after
    rounding, sign flips (a 'drop of 5.45%' vs -5.45) or a x1000 scale change (billions vs trillions).
    """
    pool = state.numbers | set(numbers_in(state.query))
    bad = []
    for x in numbers_in(answer):
        if abs(x) <= 12 and float(x).is_integer() or 1900 <= x <= 2100:
            continue
        ok = any(abs(abs(x) - abs(g)) <= max(0.011, 0.0005 * abs(g)) or
                 abs(abs(x) * 1000 - abs(g)) <= 0.5 or abs(abs(x) - abs(g) * 1000) <= 0.5
                 for g in pool)
        if not ok:
            bad.append(x)
    return sorted(set(bad))
