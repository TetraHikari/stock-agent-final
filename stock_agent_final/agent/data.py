"""Data layer: the same synthetic dataset the midterm used (../stock_agent/data), loaded once.

Nothing here talks to the model. Everything else imports from this module.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("USE_TF", "0")             # keep transformers from importing TensorFlow
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[2] / "stock_agent" / "data"
if not (DATA_DIR / "prices.csv").exists():
    subprocess.run([sys.executable, str(DATA_DIR / "make_data.py")], check=True)

prices = pd.read_csv(DATA_DIR / "prices.csv")
companies = json.loads((DATA_DIR / "companies.json").read_text())
news = json.loads((DATA_DIR / "news.json").read_text())

TICKERS = sorted(companies)                       # AAPL AMZN JPM META MSFT NVDA TSLA XOM
TRADING_DAYS = sorted(prices.date.unique())       # ISO strings, weekends and holidays excluded
FIRST_DAY, LAST_DAY = TRADING_DAYS[0], TRADING_DAYS[-1]

# Lazy embedding index for the news corpus (RAG). Loading the model takes a few seconds,
# so it only happens the first time search_news runs.
_embedder = None
_news_vecs = None


def news_index():
    global _embedder, _news_vecs
    if _embedder is None:
        from sentence_transformers import SentenceTransformer
        _embedder = SentenceTransformer("all-MiniLM-L6-v2")
        texts = [f"{n['headline']}. {n['body']}" for n in news]
        _news_vecs = _embedder.encode(texts, normalize_embeddings=True)
    return _embedder, _news_vecs


def close_on(ticker, day):
    """Ground-truth helper: closing price on an exact trading day (None if no row)."""
    row = prices[(prices.ticker == ticker) & (prices.date == day)]
    return None if row.empty else float(row.close.iloc[0])


def pct(a, b):
    return round((b - a) / a * 100, 2)
