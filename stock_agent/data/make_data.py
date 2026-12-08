"""Generates the mock US-stock dataset used by the agent.

Run once:  python data/make_data.py
Outputs (next to this file):
  prices.csv        daily OHLC-lite (date, ticker, close, volume), 2025-07-01 .. 2025-10-31
  companies.json    company profile + fundamentals per ticker
  news.json         short news articles (the RAG corpus)

The numbers are SYNTHETIC but plausible. Price moves on news dates are
injected so that the news corpus and the price series tell a consistent story.
Ground truth for every query = what is in these files, not the real market.
"""
import csv
import json
import random
from datetime import date, timedelta
from pathlib import Path

HERE = Path(__file__).parent
random.seed(42)

START, END = date(2025, 7, 1), date(2025, 10, 31)
HOLIDAYS = {date(2025, 7, 4), date(2025, 9, 1)}

# ticker: (start price, daily vol, avg volume in millions)
TICKERS = {
    "AAPL": (207.0, 0.013, 55),
    "MSFT": (492.0, 0.011, 20),
    "NVDA": (153.0, 0.022, 190),
    "AMZN": (219.0, 0.016, 40),
    "META": (713.0, 0.018, 12),
    "TSLA": (300.0, 0.032, 110),
    "JPM":  (288.0, 0.010, 9),
    "XOM":  (110.0, 0.012, 15),
}

# Event-day returns (close-to-close), matching the news corpus.
EVENTS = {
    ("JPM",  date(2025, 7, 15)): +0.021,
    ("MSFT", date(2025, 7, 31)): +0.039,
    ("META", date(2025, 7, 31)): +0.112,
    ("AMZN", date(2025, 8, 1)):  -0.083,
    ("AAPL", date(2025, 8, 1)):  -0.025,
    ("NVDA", date(2025, 8, 28)): -0.031,
    ("AAPL", date(2025, 9, 10)): -0.032,
    ("XOM",  date(2025, 9, 10)): -0.027,
    ("NVDA", date(2025, 9, 17)): -0.046,
    ("JPM",  date(2025, 9, 17)): +0.015,
    ("TSLA", date(2025, 10, 2)): +0.054,
    ("JPM",  date(2025, 10, 14)): -0.019,
    ("TSLA", date(2025, 10, 23)): -0.061,
    ("META", date(2025, 10, 30)): -0.113,
    ("MSFT", date(2025, 10, 30)): -0.029,
    ("AMZN", date(2025, 10, 31)): +0.096,
}

# Small monthly drift tweaks so month-level questions have clear answers.
DRIFT = {
    ("AAPL", 9): -0.0045,   # AAPL weak in September
    ("MSFT", 9): +0.0008,
    ("XOM", 9): -0.0012,    # oil slide
    ("NVDA", 7): +0.0030,
    ("TSLA", 10): +0.0010,
}


def trading_days():
    d = START
    while d <= END:
        if d.weekday() < 5 and d not in HOLIDAYS:
            yield d
        d += timedelta(days=1)


def make_prices():
    rows = []
    for t, (p0, vol, avg_vol) in TICKERS.items():
        price = p0
        for i, d in enumerate(trading_days()):
            if i > 0:
                r = EVENTS.get((t, d))
                if r is None:
                    r = random.gauss(DRIFT.get((t, d.month), 0.0004), vol)
                price *= 1 + r
            is_event = (t, d) in EVENTS
            volume = int(avg_vol * 1e6 * random.uniform(0.7, 1.3) * (2.5 if is_event else 1))
            rows.append({"date": d.isoformat(), "ticker": t, "close": round(price, 2), "volume": volume})
    with open(HERE / "prices.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["date", "ticker", "close", "volume"])
        w.writeheader()
        w.writerows(rows)


COMPANIES = {
    "AAPL": {"name": "Apple Inc.", "sector": "Technology", "industry": "Consumer Electronics",
             "market_cap_b": 3350, "pe_ratio": 33.1, "eps_ttm": 6.59, "dividend_yield_pct": 0.45,
             "revenue_ttm_b": 408.6, "next_earnings": "2025-10-30"},
    "MSFT": {"name": "Microsoft Corporation", "sector": "Technology", "industry": "Software",
             "market_cap_b": 3790, "pe_ratio": 34.4, "eps_ttm": 13.64, "dividend_yield_pct": 0.66,
             "revenue_ttm_b": 281.7, "next_earnings": "2025-10-29"},
    "NVDA": {"name": "NVIDIA Corporation", "sector": "Technology", "industry": "Semiconductors",
             "market_cap_b": 4330, "pe_ratio": 49.8, "eps_ttm": 3.55, "dividend_yield_pct": 0.02,
             "revenue_ttm_b": 165.2, "next_earnings": "2025-11-19"},
    "AMZN": {"name": "Amazon.com, Inc.", "sector": "Consumer Discretionary", "industry": "Internet Retail",
             "market_cap_b": 2380, "pe_ratio": 32.2, "eps_ttm": 6.84, "dividend_yield_pct": 0.0,
             "revenue_ttm_b": 670.0, "next_earnings": "2025-10-30"},
    "META": {"name": "Meta Platforms, Inc.", "sector": "Communication Services", "industry": "Internet Content",
             "market_cap_b": 1820, "pe_ratio": 26.3, "eps_ttm": 27.53, "dividend_yield_pct": 0.29,
             "revenue_ttm_b": 178.8, "next_earnings": "2025-10-29"},
    "TSLA": {"name": "Tesla, Inc.", "sector": "Consumer Discretionary", "industry": "Automobiles",
             "market_cap_b": 1050, "pe_ratio": 182.5, "eps_ttm": 1.79, "dividend_yield_pct": 0.0,
             "revenue_ttm_b": 92.7, "next_earnings": "2025-10-22"},
    "JPM":  {"name": "JPMorgan Chase & Co.", "sector": "Financials", "industry": "Banks",
             "market_cap_b": 830, "pe_ratio": 15.1, "eps_ttm": 19.98, "dividend_yield_pct": 1.85,
             "revenue_ttm_b": 270.4, "next_earnings": "2025-10-14"},
    "XOM":  {"name": "Exxon Mobil Corporation", "sector": "Energy", "industry": "Oil & Gas Integrated",
             "market_cap_b": 470, "pe_ratio": 15.8, "eps_ttm": 6.99, "dividend_yield_pct": 3.60,
             "revenue_ttm_b": 332.0, "next_earnings": "2025-10-31"},
}

NEWS = [
    ("2025-07-15", "JPM", "JPMorgan beats Q2 estimates on trading revenue",
     "JPMorgan Chase reported second-quarter earnings above analyst expectations, driven by a jump in markets "
     "revenue as volatility boosted trading desks. Net interest income guidance was held steady. Shares rose about 2% on the day."),
    ("2025-07-30", "MSFT", "Microsoft Azure growth accelerates in fiscal Q4",
     "Microsoft said Azure cloud revenue grew 39% year over year, ahead of forecasts, as AI workloads ramped. "
     "The company raised its capital expenditure plans. The stock gained nearly 4% in the next session."),
    ("2025-07-30", "META", "Meta posts strong ad revenue, lifts guidance",
     "Meta Platforms reported advertising revenue well above consensus and guided third-quarter sales higher. "
     "Investors cheered AI-driven ad targeting improvements, sending shares up more than 11% the following day."),
    ("2025-07-31", "AMZN", "Amazon shares slide as AWS growth trails rivals",
     "Amazon reported revenue ahead of estimates, but AWS growth of 17.5% lagged Microsoft Azure and Google Cloud. "
     "Operating income guidance disappointed. Shares fell about 8% on August 1."),
    ("2025-07-31", "AAPL", "Apple flags tariff costs despite iPhone beat",
     "Apple beat on iPhone and services revenue, but warned that tariffs would add roughly $1.1 billion in costs "
     "next quarter. The stock dipped 2.5% the next day."),
    ("2025-08-27", "NVDA", "Nvidia tops estimates but data center revenue a touch light",
     "Nvidia reported record revenue and guided above consensus, yet data center sales came in slightly below "
     "the most bullish estimates and no H20 China sales were included in guidance. Shares fell about 3% on August 28."),
    ("2025-09-09", "AAPL", "Apple unveils iPhone 17 lineup; reaction muted",
     "At its September event Apple introduced the iPhone 17, an ultra-thin iPhone Air, and new Watch models. "
     "Analysts called the upgrades incremental and pricing was unchanged. Shares dropped 3.2% the next day and stayed weak through month end."),
    ("2025-09-10", "XOM", "Oil falls as OPEC+ signals more supply",
     "Crude prices slid after OPEC+ signaled further production increases, pressuring energy stocks. "
     "Exxon Mobil fell 2.7% and energy was the worst-performing sector in September."),
    ("2025-09-17", "MACRO", "Fed cuts rates by 25 basis points",
     "The Federal Reserve lowered its benchmark rate by a quarter point to a 4.00%-4.25% range, its first cut of the year, "
     "and signaled two more cuts were possible in 2025. Bank stocks such as JPMorgan rose on steeper curve expectations."),
    ("2025-09-17", "NVDA", "China tells firms to stop buying Nvidia AI chips",
     "Reports said Chinese regulators instructed major tech companies to halt purchases of Nvidia's RTX Pro 6000D chips. "
     "Nvidia shares fell 4.6% as investors weighed lost China revenue."),
    ("2025-10-02", "TSLA", "Tesla reports record Q3 deliveries",
     "Tesla delivered about 497,000 vehicles in the third quarter, a record, as buyers rushed to use expiring U.S. EV tax credits. "
     "The figure beat estimates of roughly 443,000, and shares jumped 5.4%."),
    ("2025-10-14", "JPM", "JPMorgan Q3 profit rises; credit card charge-offs tick up",
     "JPMorgan reported higher third-quarter profit, but CEO commentary about credit 'cockroaches' and slightly higher "
     "card charge-offs weighed on sentiment. Shares fell 1.9%."),
    ("2025-10-22", "TSLA", "Tesla Q3 earnings miss as margins compress",
     "Tesla posted third-quarter earnings below expectations as price cuts and higher operating costs squeezed margins. "
     "Revenue beat thanks to record deliveries. Shares fell 6.1% on October 23."),
    ("2025-10-29", "META", "Meta stock tumbles on soaring capex outlook",
     "Meta beat revenue estimates but said capital expenditures would grow 'notably larger' in 2026 and booked a large one-time tax charge. "
     "Shares plunged 11.3% on October 30, the biggest drop since 2022."),
    ("2025-10-29", "MSFT", "Microsoft cloud strong, but capex spending spooks investors",
     "Microsoft reported Azure growth of 40%, but record quarterly capital spending of nearly $35 billion raised concerns about AI returns. "
     "Shares slipped 2.9% the next day."),
    ("2025-10-30", "AMZN", "AWS reaccelerates; Amazon stock surges",
     "Amazon Web Services growth reaccelerated to 20%, its fastest pace in nearly three years, beating forecasts. "
     "Amazon shares jumped 9.6% on October 31."),
    ("2025-10-30", "AAPL", "Apple guides holiday quarter growth of 10-12%",
     "Apple forecast December-quarter revenue growth of 10% to 12%, ahead of expectations, citing strong iPhone 17 demand. "
     "The stock was little changed after hours."),
]


def main():
    make_prices()
    (HERE / "companies.json").write_text(json.dumps(COMPANIES, indent=2))
    news = [{"id": i, "date": d, "ticker": t, "headline": h, "body": b} for i, (d, t, h, b) in enumerate(NEWS)]
    (HERE / "news.json").write_text(json.dumps(news, indent=2))
    print("wrote prices.csv, companies.json, news.json")


if __name__ == "__main__":
    main()
