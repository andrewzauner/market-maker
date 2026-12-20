"""Download historical quotes from Alpaca into the CSV format the backtester reads.

    python -m market_maker.download_quotes --symbols AAPL MSFT SPY \\
        --start 2026-12-01T14:30:00Z --end 2026-12-01T16:00:00Z --out data/quotes.csv

Credentials come from config.json or MARKET_MAKER_API_KEY / MARKET_MAKER_API_SECRET,
the same as the live bot.

The default feed is SIP: the consolidated best bid/offer across all US
exchanges, which Alpaca's free plan serves for anything older than 15 minutes.
If SIP is refused the download falls back to IEX, which only shows the IEX
exchange's own (usually much wider) quotes.

Trades are downloaded too, into a sidecar file next to the quotes
(``quotes.csv`` -> ``quotes.trades.csv``). The backtester uses them to fill
orders resting at the best price when someone trades against that price,
which quotes alone cannot show.

Quote data is dense (SPY alone produces roughly 20,000 quotes a minute), so
quotes are fetched and written in time chunks rather than held in memory, and a
30-60 minute window is plenty to start with. Include SPY to give the strategy's
market-bias signal something to follow.
"""

import argparse
import csv
import os
from datetime import datetime, timedelta
from typing import Iterable, List, Tuple

from market_maker.config_manager import ConfigManager

# Without a limit Alpaca pages 1,000 rows at a time; any limit makes alpaca-py
# ask for 10,000-row pages, a tenth of the requests against the rate limit.
NO_LIMIT = 1_000_000_000

CSV_FIELDS = ["timestamp", "symbol", "bid", "ask", "bid_size", "ask_size"]
TRADE_FIELDS = ["timestamp", "symbol", "price", "size", "exchange", "conditions"]


def trades_path_for(quotes_path: str) -> str:
    """Where the trades that go with a quotes CSV are kept: quotes.csv -> quotes.trades.csv."""
    root, ext = os.path.splitext(quotes_path)
    return f"{root}.trades{ext or '.csv'}"


def _parse_time(value: str) -> datetime:
    text = value.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    return datetime.fromisoformat(text)


def quotes_to_rows(quotes: Iterable) -> List[dict]:
    """Convert alpaca-py Quote objects to CSV rows, sorted by time."""
    rows = []
    for q in quotes:
        rows.append({
            "timestamp": q.timestamp.isoformat(),
            "symbol": q.symbol,
            "bid": q.bid_price,
            "ask": q.ask_price,
            "bid_size": int(q.bid_size or 0),
            "ask_size": int(q.ask_size or 0),
        })
    rows.sort(key=lambda r: r["timestamp"])
    return rows


def trades_to_rows(trades: Iterable) -> List[dict]:
    """Convert alpaca-py Trade objects to CSV rows, sorted by time."""
    rows = []
    for t in trades:
        rows.append({
            "timestamp": t.timestamp.isoformat(),
            "symbol": t.symbol,
            "price": t.price,
            "size": t.size,
            "exchange": t.exchange or "",
            "conditions": " ".join(t.conditions or []),
        })
    rows.sort(key=lambda r: r["timestamp"])
    return rows


def write_rows(rows: List[dict], path: str) -> None:
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def fetch_quotes(api_config: dict, symbols: List[str], start: datetime, end: datetime,
                 feed: str = "sip", limit=None, client=None) -> List:
    """Fetch quotes for one window in a single request (alpaca-py follows pagination)."""
    from alpaca.data.enums import DataFeed
    from alpaca.data.requests import StockQuotesRequest

    if client is None:
        client = make_client(api_config)
    request = StockQuotesRequest(symbol_or_symbols=symbols, start=start, end=end,
                                 feed=DataFeed(feed), limit=limit or NO_LIMIT)
    quote_set = client.get_stock_quotes(request)
    data = quote_set.data if hasattr(quote_set, "data") else quote_set
    return [q for symbol in symbols for q in data.get(symbol, [])]


def fetch_trades(api_config: dict, symbols: List[str], start: datetime, end: datetime,
                 feed: str = "sip", limit=None, client=None) -> List:
    """Fetch trade prints for one window in a single request."""
    from alpaca.data.enums import DataFeed
    from alpaca.data.requests import StockTradesRequest

    if client is None:
        client = make_client(api_config)
    request = StockTradesRequest(symbol_or_symbols=symbols, start=start, end=end,
                                 feed=DataFeed(feed), limit=limit or NO_LIMIT)
    trade_set = client.get_stock_trades(request)
    data = trade_set.data if hasattr(trade_set, "data") else trade_set
    return [t for symbol in symbols for t in data.get(symbol, [])]


def make_client(api_config: dict):
    from alpaca.data.historical import StockHistoricalDataClient
    return StockHistoricalDataClient(api_key=api_config["key"], secret_key=api_config["secret"])


def download_to_csv(api_config: dict, symbols: List[str], start: datetime, end: datetime, path: str,
                    feed: str = "sip", chunk: timedelta = timedelta(minutes=5), client=None,
                    progress=None, trades: bool = True) -> Tuple[int, str]:
    """Download quotes chunk by chunk, appending each to `path` in time order.

    With `trades`, trade prints for the same window go to ``trades_path_for(path)``.
    Returns (quote rows written, feed used). If `feed` is "sip" and Alpaca
    refuses it, retries the whole download with "iex".
    """
    client = client or make_client(api_config)
    try:
        return _download(client, symbols, start, end, path, feed, chunk, progress, trades), feed
    except Exception as e:
        if feed != "sip":
            raise
        print(f"SIP feed unavailable ({e}); falling back to IEX quotes.")
        return _download(client, symbols, start, end, path, "iex", chunk, progress, trades), "iex"


def _download(client, symbols, start, end, path, feed, chunk, progress, trades=True) -> int:
    total = 0
    trades_file = open(trades_path_for(path), "w", newline="") if trades else None
    try:
        with open(path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
            writer.writeheader()
            trade_writer = None
            if trades_file:
                trade_writer = csv.DictWriter(trades_file, fieldnames=TRADE_FIELDS)
                trade_writer.writeheader()
            window_start = start
            while window_start < end:
                window_end = min(window_start + chunk, end)
                rows = quotes_to_rows(fetch_quotes({}, symbols, window_start, window_end, feed=feed, client=client))
                writer.writerows(rows)
                total += len(rows)
                if trade_writer:
                    trade_writer.writerows(trades_to_rows(
                        fetch_trades({}, symbols, window_start, window_end, feed=feed, client=client)))
                if progress:
                    progress(window_end, total)
                window_start = window_end
    finally:
        if trades_file:
            trades_file.close()
    return total


def main(argv=None):
    parser = argparse.ArgumentParser(description="Download Alpaca historical quotes for backtesting.")
    parser.add_argument("--symbols", nargs="+", required=True)
    parser.add_argument("--start", required=True, help="ISO 8601 start, e.g. 2026-12-01T14:30:00Z")
    parser.add_argument("--end", required=True, help="ISO 8601 end")
    parser.add_argument("--out", required=True, help="CSV file to write")
    parser.add_argument("--feed", default="sip", choices=["sip", "iex"],
                        help="sip = consolidated NBBO (default), iex = IEX exchange only")
    parser.add_argument("--chunk-minutes", type=float, default=5, help="request size, in minutes")
    parser.add_argument("--no-trades", action="store_true",
                        help="skip the trade prints (the backtester then fills only on quote crossings)")
    parser.add_argument("--config", default="config.json")
    args = parser.parse_args(argv)

    api_config = ConfigManager(config_file=args.config).get_api_config()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    rows, feed = download_to_csv(
        api_config, args.symbols, _parse_time(args.start), _parse_time(args.end), args.out,
        feed=args.feed, chunk=timedelta(minutes=args.chunk_minutes),
        progress=lambda t, n: print(f"  through {t.isoformat()}: {n:,} quotes", flush=True),
        trades=not args.no_trades,
    )
    print(f"Wrote {rows:,} {feed.upper()} quotes for {', '.join(args.symbols)} to {args.out}")
    if not args.no_trades:
        print(f"Trades written to {trades_path_for(args.out)}")


if __name__ == "__main__":
    main()
