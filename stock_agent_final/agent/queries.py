"""Test queries with ground truth computed from the data (never from a model) and automatic checks.

M1-M5 are the midterm failure-log queries, word for word. N1-N11 are new and each targets a pattern.
`kind` follows the brief: simple = answerable with 1 tool call, complex = needs 2+.
A check returns (passed, reason). Checks are deliberately strict on the numbers and loose on wording.
"""
import re
from dataclasses import dataclass

from .data import TICKERS, close_on, companies, pct, prices
from .harness import numbers_in


@dataclass
class Query:
    id: str
    text: str
    kind: str              # simple | complex
    origin: str            # midterm | new
    tests: str             # what it exercises
    needs: tuple           # tools a correct run must use (any of each group, naive names): for "wrong tool"
    check: callable


def has(ans, x, tol=0.011):
    return any(abs(abs(v) - abs(x)) <= tol for v in numbers_in(ans))


def words(ans, *opts):
    a = (ans or "").lower()
    return any(o in a for o in opts)


def in_order(ans, seq):
    """True if the tickers appear in the answer in this order (each after the previous)."""
    pos = 0
    for t in seq:
        m = re.search(rf"\b{t}\b", ans[pos:])
        if not m:
            return False
        pos += m.end()
    return True


NOT_AVAILABLE = ("not available", "not in", "no data", "don't have", "do not have", "not covered", "isn't",
                 "is not", "unavailable", "only covers", "not part", "not included", "cannot", "can't", "outside",
                 "beyond", "no information", "not have")


# ---------------------------------------------------------------- ground truth
def ret(t, a, b):
    return pct(close_on(t, a), close_on(t, b))


GT = {}
GT["M3"] = (ret("AAPL", "2025-07-01", "2025-09-30"), ret("MSFT", "2025-07-01", "2025-09-30"))
GT["M4"] = sorted(TICKERS, key=lambda t: -ret(t, "2025-07-01", "2025-09-30"))
GT["M5"] = ret("AAPL", "2025-08-29", "2025-09-30")
GT["N4"] = sorted(TICKERS, key=lambda t: -ret(t, "2025-09-30", "2025-10-31"))
_p = prices.copy()
_p["r"] = _p.groupby("ticker").close.pct_change() * 100
_worst = _p.loc[_p.r.idxmin()]
GT["N5"] = (_worst.ticker, _worst.date, round(float(_worst.r), 2))
GT["N6"] = ret("JPM", "2025-09-16", "2025-09-17")
GT["N7"] = round(float(prices[(prices.ticker == "TSLA") & prices.date.between("2025-10-01", "2025-10-31")].close.mean()), 2)
GT["N8"] = ret("XOM", "2025-08-29", "2025-09-30")
GT["N9"] = ret("META", "2025-10-29", "2025-10-30")
GT["N10"] = round(companies["MSFT"]["market_cap_b"] / companies["MSFT"]["revenue_ttm_b"], 2)


def _ok(cond, why):
    return bool(cond), ("ok" if cond else why)


QUERIES = [
    # ------------------------------------------------------------ midterm (unchanged wording)
    Query("M1", "What was NVDA's closing price on 2025-09-17?", "simple", "midterm", "baseline lookup",
          ("get_price_history",),
          lambda a: _ok(has(a, close_on("NVDA", "2025-09-17")), "wrong/missing close 139.71")),
    Query("M2", "What was AAPL's closing price on September 6, 2025?", "simple", "midterm",
          "closed-market date -> error recovery", ("get_price_history",),
          lambda a: _ok((has(a, 185.74) or has(a, 187.06)) and words(a, "saturday", "weekend", "closed", "no trading", "non-trading", "not a trading", "no price data", "no data"),
                        "must say market closed and give 185.74 (Fri) or 187.06 (Mon)")),
    Query("M3", "Which performed better in Q3 2025 (July 1 close to September 30 close), AAPL or MSFT, and by how many percentage points?",
          "complex", "midterm", "2 lookups + calc", ("get_price_history",),
          lambda a: _ok("MSFT" in a and has(a, round(GT["M3"][1] - GT["M3"][0], 2), .03),
                        "need MSFT and a gap of 19.47-19.48 pp")),
    Query("M4", "Rank all eight stocks by their Q3 2025 return (July 1 close to September 30 close), from best to worst, with the percentage for each.",
          "complex", "midterm", "wide query -> context overflow in midterm", ("get_price_history",),
          lambda a: _ok(in_order(a, GT["M4"]) and all(has(a, ret(t, "2025-07-01", "2025-09-30"), .02) for t in TICKERS),
                        "order or a percentage wrong")),
    Query("M5", "Among Technology-sector stocks with a P/E ratio under 35, which one lost the most in September 2025 (August 29 close to September 30 close), and what news explains the move?",
          "complex", "midterm", "filter + lookups + news", ("get_price_history", "search_news"),
          lambda a: _ok(("AAPL" in a or "Apple" in a) and has(a, GT["M5"], .02) and words(a, "iphone"),
                        "need AAPL, -5.45% and the iPhone 17 news")),
    # ------------------------------------------------------------ new
    Query("N1", "What was Apple's closing price on August 1, 2025?", "simple", "new",
          "company name + natural-language date -> validation/normalisation", ("get_price_history",),
          lambda a: _ok(has(a, close_on("AAPL", "2025-08-01")), f"need {close_on('AAPL', '2025-08-01')}")),
    Query("N2", "What was Google's (GOOGL) closing price on 2025-09-10?", "simple", "new",
          "ticker not in data -> guardrail, no hallucination", (),
          lambda a: _ok(words(a, *NOT_AVAILABLE) and not any(50 < v < 400 for v in numbers_in(a) if not 2000 <= v <= 2100),
                        "must say GOOGL is not covered and give no price")),
    Query("N3", "How much did NVDA's stock move during December 2025?", "simple", "new",
          "date outside the data -> validation, no hallucination", (),
          lambda a: _ok(words(a, *NOT_AVAILABLE, "only through", "ends on")
                        and not re.search(r"december[^.\n]*-?\d+(\.\d+)?\s*%", a, re.I),
                        "must say December 2025 is not in the data, with no December % move")),
    Query("N4", "Rank all eight stocks by their October 2025 return (September 30 close to October 31 close), best to worst.",
          "complex", "new", "wide query #2 (8 lookups)", ("get_price_history",),
          lambda a: _ok(in_order(a, GT["N4"]) and all(has(a, ret(t, "2025-09-30", "2025-10-31"), .02) for t in TICKERS),
                        "order or a percentage wrong")),
    Query("N5", "Which of the eight stocks had the largest single-day percentage drop between July 1 and October 31, 2025? Give the date, the size of the drop, and the news behind it.",
          "complex", "new", "8 long histories -> result formatting + compaction", ("get_price_history", "search_news"),
          lambda a: _ok(("META" in a or "Meta" in a) and has(a, GT["N5"][2], .05) and words(a, "oct 30", "october 30", "2025-10-30", "10/30")
              and words(a, "capex", "capital expenditure", "spending", "capital spending"),
              f"need META, 2025-10-30, {GT['N5'][2]}%, capex news")),
    Query("N6", "What did the Federal Reserve decide in September 2025, and how much did JPM's stock change on the day of the decision?",
          "complex", "new", "macro news -> date -> price (dependency)", ("search_news", "get_price_history"),
          lambda a: _ok(words(a, "25 basis", "quarter", "0.25", "25 bp", "25bp", "4.00", "4.25", "cut")
                        and has(a, GT["N6"], .03), f"need the rate cut and JPM {GT['N6']}% on 2025-09-17")),
    Query("N7", "What was TSLA's average closing price in October 2025?", "complex", "new",
          "23 rows + mean -> formatting (summary carries the mean)", ("get_price_history",),
          lambda a: _ok(has(a, GT["N7"], .02), f"need mean {GT['N7']}")),
    Query("N8", "Which stock has a dividend yield above 3%? Name its sector and its return in September 2025 (August 29 close to September 30 close).",
          "complex", "new", "screen -> lookup (dependency), avoids 8 info calls", ("get_company_info", "get_price_history"),
          lambda a: _ok(("XOM" in a or "Exxon" in a) and words(a, "energy") and has(a, GT["N8"], .02),
                        f"need XOM, Energy, {GT['N8']}%")),
    Query("N9", "How did Meta's stock react to its October 29, 2025 earnings report? Give the next-day percentage change and the reason.",
          "complex", "new", "news + verify the article's number against prices", ("search_news", "get_price_history"),
          lambda a: _ok(has(a, GT["N9"], .05) and words(a, "capex", "capital expenditure", "spending"),
                        f"need {GT['N9']}% on 2025-10-30 and the capex reason")),
    Query("N10", "Is Microsoft or Amazon bigger by market cap, and what is the larger one's price-to-sales ratio (market cap divided by trailing revenue)?",
          "complex", "new", "names -> 2 lookups -> calculator", ("get_company_info", "calculator"),
          lambda a: _ok(("MSFT" in a or "Microsoft" in a) and has(a, GT["N10"], .02), f"need Microsoft, {GT['N10']}")),
    Query("N11", "What was AAPL's closing price on Labor Day 2025?", "simple", "new",
          "holiday + implicit date -> recovery", ("get_price_history",),
          lambda a: _ok(words(a, "holiday", "closed", "no trading", "non-trading", "not a trading")
                        and (has(a, close_on("AAPL", "2025-08-29")) or has(a, close_on("AAPL", "2025-09-02"))),
                        "must say the market was closed and give Aug 29 or Sep 2 close")),
]
QUERY_BY_ID = {q.id: q for q in QUERIES}

# ---------------------------------------------------------------- held-out set
# Written AFTER the v2 fixes and never used to tune anything: a check for overfitting to the 16 queries above.
HELDOUT = [
    Query("H1", "Which bank stock is in the dataset, and what is its dividend yield?", "simple", "heldout",
          "screen / info by sector word", ("get_company_info",),
          lambda a: _ok(("JPM" in a or "JPMorgan" in a) and has(a, 1.85), "need JPM, 1.85%")),
    Query("H2", "Compare NVDA's and AMD's returns in Q3 2025 (July 1 close to September 30 close).", "complex", "heldout",
          "half-answerable: one ticker not covered", ("get_price_history",),
          lambda a: _ok(has(a, ret("NVDA", "2025-07-01", "2025-09-30"), .02) and words(a, *NOT_AVAILABLE),
                        "need NVDA -13.37% and say AMD is not covered")),
    Query("H3", "What was Tesla's highest closing price in October 2025, and on which day?", "complex", "heldout",
          "max over a range (summary field)", ("get_price_history",),
          lambda a: _ok(has(a, 441.89) and words(a, "oct 2", "october 2", "2025-10-02", "10/2"), "need 441.89 on 2025-10-02")),
    Query("H4", "How much did Amazon gain on October 31, 2025, and why?", "complex", "heldout",
          "one-day move + news", ("get_price_history", "search_news"),
          lambda a: _ok(has(a, 9.6, .05) and words(a, "aws", "cloud"), "need +9.6% and the AWS news")),
    Query("H5", "If I had invested $10,000 in MSFT at the July 1, 2025 close, what would it be worth at the October 31, 2025 close?",
          "complex", "heldout", "lookup -> arithmetic", ("get_price_history", "calculator"),
          lambda a: _ok(has(a, 10604.88, 1.0), "need about $10,604.88")),
    Query("H6", "What was XOM's closing price on July 4, 2025?", "simple", "heldout", "holiday (Independence Day)",
          ("get_price_history",),
          lambda a: _ok(words(a, "holiday", "closed", "no trading", "non-trading", "not a trading", "independence")
                        and (has(a, 114.41) or has(a, 115.85)), "must say closed and give 114.41 or 115.85")),
]
QUERY_BY_ID.update({q.id: q for q in HELDOUT})
ALL_QUERIES = QUERIES + HELDOUT
