"""Run the market maker over a universe of symbols and days, one symbol at a time.

A market maker's edge is small and noisy in any one stock on any one day, so
whether (and where) the strategy works only shows across many of both. This
module downloads real SIP quotes and trades for a list of symbols over several
days, replays each (symbol, day) through the backtester in parallel, and
reports, per symbol, what the market looked like (price, spread, queue depth,
volatility) next to what the strategy made.

    # 1. Data: one quotes + trades file per symbol per day, plus a 1-second
    #    SPY benchmark for the market-bias signal. Re-running skips files
    #    already downloaded.
    python -m market_maker.universe download --days 2026-12-14 2026-12-18 \\
        --window 10:00 10:30

    # 2. Backtest every (symbol, day), using config.json's parameters, with
    #    optional overrides; writes a results CSV and prints per-symbol totals.
    python -m market_maker.universe backtest --latency 0.2 --set order_size=1

    # 3. Walk forward: choose symbols on the earlier days, check them on later ones.
    python -m market_maker.universe select --results data/universe/results.csv --train-days 3

Layout::

    data/universe/2026-12-14/AAPL.csv          quotes
    data/universe/2026-12-14/AAPL.trades.csv   trade prints
    data/universe/2026-12-14/_SPY_1s.csv       benchmark, last quote each second

Each symbol is replayed on its own, with its own risk limits. The portfolio
limits (``max_position_size``, ``max_inventory_skew``) bind across symbols
live, so treat the per-symbol results as what each name contributes, not as a
simulation of the whole book.
"""

import argparse
import asyncio
import csv
import heapq
import json
import logging
import math
import os
import statistics
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta, timezone
from typing import Callable, Dict, Iterable, List, Optional, Sequence
from zoneinfo import ZoneInfo

from market_maker.config_manager import ConfigManager, deep_merge
from market_maker.download_quotes import (CSV_FIELDS, TRADE_FIELDS, _download, fetch_quotes, fetch_trades,
                                          make_client, quotes_to_rows, trades_path_for, trades_to_rows)

logger = logging.getLogger("MarketMaker")

ROOT = os.path.join("data", "universe")
DEFAULT_DB = os.path.join("data", "market_maker.db")
BENCHMARK = "SPY"
BENCHMARK_FILE = "_SPY_1s.csv"
EASTERN = ZoneInfo("America/New_York")

# A spread of names that differ in the ways that matter to a market maker:
# share price (a penny is 0.5 bps of a $200 stock but 10 bps of a $10 one),
# how deep the queue at the best price is, and how fast the price moves.
DEFAULT_UNIVERSE = [
    # Mega caps: a one-cent spread, very deep queues.
    "AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "TSLA", "AVGO", "JPM", "V",
    "XOM", "WMT", "KO", "PEP", "JNJ", "COST", "NFLX", "AMD", "WFC", "C", "GM", "NKE", "DIS",
    "BA", "CSCO", "KHC",
    # Low-priced, heavily traded: one cent is many bps, queues are deeper still.
    "F", "BAC", "T", "PFE", "INTC", "SOFI", "PLTR", "SNAP", "AAL", "CCL", "NIO", "RIVN",
    "LCID", "NU", "VZ", "MARA", "RIOT", "GME", "CLF",
    # Mid caps: wider spreads, thinner books, fewer quotes.
    "ETSY", "CROX", "DKNG", "AFRM", "U", "PINS", "RBLX", "CHWY", "LYFT", "TWLO",
    "DOCU", "ZM", "PYPL", "UBER", "ABNB", "DASH", "COIN", "HOOD", "MRNA", "DAL", "UAL",
    # ETFs.
    "QQQ", "IWM", "XLF", "EEM", "TLT", "GLD", "SLV", "XLE",
]


# --- paths ------------------------------------------------------------------

def day_dir(root: str, day: str) -> str:
    return os.path.join(root, day)


def quotes_path(root: str, day: str, symbol: str) -> str:
    return os.path.join(root, day, f"{symbol}.csv")


def list_days(root: str) -> List[str]:
    if not os.path.isdir(root):
        return []
    return sorted(d for d in os.listdir(root) if _is_day(d) and os.path.isdir(os.path.join(root, d)))


VIEW_FEEDS = ("iex",)


def view_path(root: str, day: str, symbol: str, feed: str) -> str:
    """Where a symbol's quotes from another feed (what a live bot on that feed sees) are kept."""
    return os.path.join(root, day, f"{symbol}.{feed}.csv")


def list_symbols(root: str, day: str) -> List[str]:
    folder = day_dir(root, day)
    side_files = (".trades.csv",) + tuple(f".{feed}.csv" for feed in VIEW_FEEDS)
    return sorted(f[:-4] for f in os.listdir(folder)
                  if f.endswith(".csv") and not f.endswith(side_files) and not f.startswith("_"))


def _is_day(text: str) -> bool:
    try:
        date.fromisoformat(text)
        return True
    except ValueError:
        return False


def trading_days(first: str, last: str) -> List[str]:
    """Weekdays from first to last inclusive (holidays simply come back empty)."""
    d, end, days = date.fromisoformat(first), date.fromisoformat(last), []
    while d <= end:
        if d.weekday() < 5:
            days.append(d.isoformat())
        d += timedelta(days=1)
    return days


def window_utc(day: str, start_et: str, end_et: str):
    """The [start, end) window of `day`, given in New York time, as UTC datetimes."""
    d = date.fromisoformat(day)

    def at(hhmm: str) -> datetime:
        h, m = (int(x) for x in hhmm.split(":"))
        return datetime(d.year, d.month, d.day, h, m, tzinfo=EASTERN).astimezone(timezone.utc)

    return at(start_et), at(end_et)


# --- download -----------------------------------------------------------------

def rate_limit(client, per_minute: int = 180, retries: int = 10, retry_wait: int = 10):
    """Keep every request `client` makes, across threads, under `per_minute`.

    alpaca-py follows pagination internally (one call can be dozens of
    requests), so the limit is applied to each HTTP request, not each call.
    Alpaca's free plan allows 200 a minute; a 429 is still retried, longer
    than alpaca-py's default of 3 tries 3 seconds apart.
    """
    import threading
    from collections import deque

    one_request = getattr(client, "_one_request", None)
    if one_request is None:  # a test double
        return client
    lock, sent = threading.Lock(), deque()

    def limited(*args, **kwargs):
        while True:
            with lock:
                now = time.monotonic()
                while sent and now - sent[0] >= 60:
                    sent.popleft()
                if len(sent) < per_minute:
                    sent.append(now)
                    break
                wait = 60 - (now - sent[0])
            time.sleep(wait)
        return one_request(*args, **kwargs)

    client._one_request = limited
    client._retry, client._retry_wait = retries, retry_wait
    return client


def download_benchmark(client, day: str, symbol: str, start: datetime, end: datetime, path: str,
                       chunk: timedelta = timedelta(minutes=5)) -> int:
    """The benchmark's quotes thinned to the last one in each second.

    The strategy only reads SPY for its market-bias signal (a per-second
    check), and SPY prints ~20,000 quotes a minute, so keeping all of them
    would make every per-symbol replay many times slower for nothing.
    """
    tmp = path + ".part"
    written = 0
    with open(tmp, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        t = start
        pending = None  # last row of the second being collected
        while t < end:
            t2 = min(t + chunk, end)
            for row in quotes_to_rows(fetch_quotes({}, [symbol], t, t2, client=client)):
                second = row["timestamp"][:19]
                if pending is not None and pending["timestamp"][:19] != second:
                    writer.writerow(pending)
                    written += 1
                pending = row
            t = t2
        if pending is not None:
            writer.writerow(pending)
            written += 1
    os.replace(tmp, path)
    return written


def download_symbol(client, day: str, symbol: str, start: datetime, end: datetime, path: str) -> int:
    """Quotes and trades for one symbol and day, moved into place only once complete."""
    part = os.path.join(os.path.dirname(path), "_partial", os.path.basename(path))
    os.makedirs(os.path.dirname(part), exist_ok=True)
    # SIP only: an IEX fallback would mix a much wider single-exchange book into the study.
    rows = _download(client, [symbol], start, end, part, "sip", timedelta(minutes=10), None, trades=True)
    if rows == 0:
        os.remove(part)
        os.remove(trades_path_for(part))
        return 0
    os.replace(trades_path_for(part), trades_path_for(path))
    os.replace(part, path)
    return rows


def download_batch(client, day: str, symbols: Sequence[str], start: datetime, end: datetime, directory: str,
                   chunk: timedelta = timedelta(minutes=30)) -> int:
    """Quotes and trades for several symbols at once, still one pair of files each.

    Thinly traded symbols have far fewer rows than fit in one response, so
    asking for many together takes a fraction of the requests, which is what
    makes full trading days practical under Alpaca's rate limit.
    """
    partial = os.path.join(directory, "_partial")
    os.makedirs(partial, exist_ok=True)
    kinds = ((fetch_quotes, quotes_to_rows, CSV_FIELDS, lambda p: p),
             (fetch_trades, trades_to_rows, TRADE_FIELDS, trades_path_for))
    paths = {s: os.path.join(partial, f"{s}.csv") for s in symbols}
    counts = dict.fromkeys(symbols, 0)
    for _, _, fields, path_for in kinds:
        for path in paths.values():
            with open(path_for(path), "w", newline="") as f:
                csv.DictWriter(f, fieldnames=fields).writeheader()
    t = start
    while t < end:
        t2 = min(t + chunk, end)
        for fetch, to_rows, fields, path_for in kinds:
            by_symbol: Dict[str, list] = {}
            for row in to_rows(fetch({}, list(symbols), t, t2, client=client)):
                by_symbol.setdefault(row["symbol"], []).append(row)
            for symbol, rows in by_symbol.items():
                with open(path_for(paths[symbol]), "a", newline="") as f:
                    csv.DictWriter(f, fieldnames=fields).writerows(rows)
                if fetch is fetch_quotes:
                    counts[symbol] += len(rows)
        t = t2
    for symbol, path in paths.items():
        if counts[symbol]:
            # Quotes last: that file is what marks a symbol-day as downloaded.
            os.replace(trades_path_for(path), os.path.join(directory, f"{symbol}.trades.csv"))
            os.replace(path, os.path.join(directory, f"{symbol}.csv"))
        else:
            os.remove(path)
            os.remove(trades_path_for(path))
    return sum(counts.values())


_worker_client = None


def _init_download_worker(api_config: dict, per_minute: int):
    global _worker_client
    _worker_client = rate_limit(make_client(api_config), per_minute=per_minute)


def _download_in_worker(fn_name: str, *args):
    fns = {"download_benchmark": download_benchmark, "download_symbol": download_symbol,
           "download_view_symbol": download_view_symbol, "download_batch": download_batch}
    return fns[fn_name](_worker_client, *args)


def download_view_symbol(client, day: str, symbol: str, start: datetime, end: datetime, path: str,
                         feed: str = "iex") -> int:
    """One symbol's quotes from `feed` alone (no trades: fills still come from the SIP prints)."""
    part = os.path.join(os.path.dirname(path), "_partial", os.path.basename(path))
    os.makedirs(os.path.dirname(part), exist_ok=True)
    rows = _download(client, [symbol], start, end, part, feed, timedelta(minutes=10), None, trades=False)
    if rows == 0:
        os.remove(part)
        return 0
    os.replace(part, path)
    return rows


def download_universe(api_config: dict, symbols: Sequence[str], days: Sequence[str],
                      start_et: str = "10:00", end_et: str = "10:30", root: str = ROOT,
                      workers: int = 6, client=None, log=print, feed: str = "sip",
                      batch: int = 1, benchmark: bool = True) -> Dict[str, int]:
    """Download every (day, symbol) not already on disk. Returns quote counts by "day/symbol".

    A symbol or day with no quotes (a holiday, a delisted ticker) is skipped
    and reported, not treated as an error.

    batch: ask for this many symbols per request (SIP only). Good for thinly
        traded symbols; counts are then keyed by "day/FIRST+n".
    benchmark: also save SPY for the market-bias signal. For full days that
        is most of the download, and without it the signal is simply off.
    """
    own_client = client is None
    client = client or rate_limit(make_client(api_config), per_minute=10)
    jobs = []
    for day in days:
        start, end = window_utc(day, start_et, end_et)
        # One quote tells us whether the market was open; holidays are skipped.
        if not fetch_quotes({}, [BENCHMARK], start, end, limit=1, client=client):
            log(f"{day}: no {BENCHMARK} quotes (market closed?); skipping the day")
            continue
        os.makedirs(day_dir(root, day), exist_ok=True)
        bench = os.path.join(day_dir(root, day), BENCHMARK_FILE)
        if benchmark and feed == "sip" and not os.path.exists(bench):
            jobs.append((download_benchmark, day, BENCHMARK, start, end, bench))
        if feed == "sip" and batch > 1:
            missing = [s for s in symbols if not os.path.exists(quotes_path(root, day, s))]
            for i in range(0, len(missing), batch):
                jobs.append((download_batch, day, missing[i:i + batch], start, end, day_dir(root, day)))
            continue
        for symbol in symbols:
            if feed == "sip":
                path, fn = quotes_path(root, day, symbol), download_symbol
            else:
                path, fn = view_path(root, day, symbol, feed), download_view_symbol
            if not os.path.exists(path):
                jobs.append((fn, day, symbol, start, end, path))

    counts: Dict[str, int] = {}
    workers = max(1, workers)
    if own_client:
        # Turning JSON into rows is CPU work, so separate processes (each with
        # its own client and a share of the 180-a-minute budget) download far
        # faster than threads sharing one interpreter. The day checks here use
        # the last 10 of the 180.
        pool = ProcessPoolExecutor(max_workers=workers, initializer=_init_download_worker,
                                   initargs=(api_config, max(1, 170 // workers)))
        submit = lambda fn, *args: pool.submit(_download_in_worker, fn.__name__, *args)
    else:  # a client passed in (tests) is shared by threads
        pool = ThreadPoolExecutor(max_workers=workers)
        submit = lambda fn, *args: pool.submit(fn, client, *args)
    with pool:
        futures = {submit(fn, day, symbol, start, end, path):
                   (day, symbol if isinstance(symbol, str) else f"{symbol[0]}+{len(symbol) - 1}")
                   for fn, day, symbol, start, end, path in jobs}
        for i, future in enumerate(as_completed(futures), start=1):
            day, symbol = futures[future]
            try:
                n = future.result()
            except Exception as e:  # one bad ticker shouldn't sink the rest
                log(f"[{i}/{len(jobs)}] {day} {symbol}: failed ({e})")
                continue
            counts[f"{day}/{symbol}"] = n
            log(f"[{i}/{len(jobs)}] {day} {symbol}: " + (f"{n:,} quotes" if n else "no data, skipped"))
    for day in days:
        partial = os.path.join(day_dir(root, day), "_partial")
        if os.path.isdir(partial) and not os.listdir(partial):
            os.rmdir(partial)
    return counts


# --- market statistics ------------------------------------------------------------

def market_stats(events: Iterable, symbol: str, max_gap: float = 5.0) -> dict:
    """What the market in `symbol` looked like: the things that decide whether quoting pays.

    Time-weighted over the replay (each quote counts for how long it stood,
    up to `max_gap` seconds):

    price, spread_cents, spread_bps: average mid and quoted spread.
    one_tick_pct: share of the time the spread was a single cent.
    touch_shares: average size showing at the best bid and offer (per side).
    lit_shares_per_min: on-exchange volume (the prints the backtester fills against).
    turnover_per_min: lit volume / touch size, roughly how many times a
        minute the queue at the best price trades through; low means an order
        joining the back of the queue waits a long time.
    vol_bps_1m: standard deviation of one-minute mid moves, in bps.
    spread_to_vol: half the spread over that volatility; the cushion a fill
        earns against how far the price usually moves while we hold it.
    """
    from market_maker.backtest import QuoteEvent, TradeEvent

    total_t = mid_t = spread_t = bps_t = one_tick_t = touch_t = 0.0
    quotes = trades = 0
    lit_shares = lit_dollars = 0.0
    prev = None
    first = last = None
    minute_mids: Dict[int, float] = {}
    for e in events:
        if e.symbol != symbol:
            continue
        if isinstance(e, TradeEvent):
            trades += 1
            lit_shares += e.size
            lit_dollars += e.size * e.price
            continue
        if not isinstance(e, QuoteEvent) or e.bid <= 0 or e.ask <= 0 or e.ask < e.bid:
            continue
        quotes += 1
        first = e.timestamp if first is None else first
        last = e.timestamp
        if prev is not None:
            dt = min(e.timestamp - prev.timestamp, max_gap)
            mid = (prev.bid + prev.ask) / 2
            spread = prev.ask - prev.bid
            total_t += dt
            mid_t += mid * dt
            spread_t += spread * dt
            bps_t += spread / mid * 1e4 * dt
            one_tick_t += dt if spread <= 0.0101 else 0.0
            touch_t += (prev.bid_size + prev.ask_size) / 2 * dt
        prev = e
        minute_mids[int(e.timestamp // 60)] = (e.bid + e.ask) / 2

    minutes = (last - first) / 60 if quotes > 1 else 0.0
    if not total_t or not minutes:
        return {"quotes": quotes, "trades": trades}
    mids = [minute_mids[k] for k in sorted(minute_mids)]
    moves = [math.log(b / a) * 1e4 for a, b in zip(mids, mids[1:])]
    vol = statistics.pstdev(moves) if len(moves) > 1 else 0.0
    spread_bps = bps_t / total_t
    touch = touch_t / total_t
    lit_per_min = lit_shares / minutes
    return {
        "quotes": quotes,
        "trades": trades,
        "price": round(mid_t / total_t, 2),
        "spread_cents": round(spread_t / total_t * 100, 2),
        "spread_bps": round(spread_bps, 2),
        "one_tick_pct": round(one_tick_t / total_t * 100, 1),
        "touch_shares": round(touch),
        "quotes_per_min": round(quotes / minutes),
        "lit_shares_per_min": round(lit_per_min),
        "lit_dollars_per_min": round(lit_dollars / minutes),
        "turnover_per_min": round(lit_per_min / touch, 2) if touch else None,
        "vol_bps_1m": round(vol, 2),
        "spread_to_vol": round(spread_bps / 2 / vol, 3) if vol else None,
    }


# --- batch backtest -------------------------------------------------------------

def load_symbol_day(root: str, day: str, symbol: str, use_trades: bool = True,
                    view: Optional[str] = None) -> list:
    """The symbol's quotes and trades merged with the day's benchmark, in time order.

    view: also replay this feed's quotes (e.g. "iex") as what the strategy
    sees; fills and marks still use the SIP quotes and trades.
    """
    from market_maker.backtest import load_events, load_quotes_csv

    view_file = None
    if view:
        view_file = view_path(root, day, symbol, view)
        if not os.path.exists(view_file):
            raise FileNotFoundError(f"no {view.upper()} quotes for {symbol} on {day}; "
                                    f"run: download --feed {view}")
    events = load_events(quotes_path(root, day, symbol), use_trades=use_trades, view_path=view_file)
    bench = os.path.join(day_dir(root, day), BENCHMARK_FILE)
    if symbol != BENCHMARK and os.path.exists(bench):
        events = list(heapq.merge(events, load_quotes_csv(bench), key=lambda e: e.timestamp))
    return events


def load_day(root: str, day: str, symbols: Sequence[str], view: Optional[str] = None,
             use_trades: bool = True) -> list:
    """Several symbols' quotes and trades for one day, with the benchmark once, in time order."""
    from market_maker.backtest import load_events, load_quotes_csv

    streams = []
    for symbol in symbols:
        view_file = view_path(root, day, symbol, view) if view else None
        if view_file and not os.path.exists(view_file):
            raise FileNotFoundError(f"no {view.upper()} quotes for {symbol} on {day}")
        streams.append(load_events(quotes_path(root, day, symbol), use_trades=use_trades, view_path=view_file))
    bench = os.path.join(day_dir(root, day), BENCHMARK_FILE)
    if BENCHMARK not in symbols and os.path.exists(bench):
        streams.append(load_quotes_csv(bench))
    return list(heapq.merge(*streams, key=lambda e: e.timestamp))


def describe_days(root: str = ROOT) -> List[dict]:
    """Each downloaded day: how many symbols it has, and how many with IEX quotes too."""
    out = []
    for day in list_days(root):
        names = os.listdir(day_dir(root, day))
        out.append({"day": day, "symbols": len(list_symbols(root, day)),
                    "iex": sum(1 for n in names if n.endswith(".iex.csv"))})
    return out


def run_one(job: dict) -> List[dict]:
    """Backtest one (day, symbol) under each config in job["configs"].

    Runs in a worker process, so takes and returns plain data. The data is
    loaded once and replayed once per config, which is what makes parameter
    sweeps cheap.
    """
    from market_maker.backtest import run_backtest

    logging.disable(logging.CRITICAL)  # risk rejections are routine; keep workers quiet
    root, day, symbol = job["root"], job["day"], job["symbol"]
    base = {"day": day, "symbol": symbol}
    try:
        events = load_symbol_day(root, day, symbol, use_trades=job.get("use_trades", True),
                                 view=job.get("view"))
        base.update(market_stats(events, symbol))
    except Exception as e:
        return [{**base, "config_id": i, "error": f"{type(e).__name__}: {e}"}
                for i in range(len(job["configs"]))]
    rows = []
    for config_id, config in enumerate(job["configs"]):
        started = time.perf_counter()
        row = {**base, "config_id": config_id}
        try:
            result = asyncio.run(run_backtest(events, ConfigManager.from_dict(config), symbols=[symbol],
                                              fill_delay=job.get("latency", 0.0),
                                              fee_per_share=job.get("fee_per_share", 0.0)))
        except Exception as e:
            row["error"] = f"{type(e).__name__}: {e}"
            rows.append(row)
            continue
        row.update({
            "orders": result.orders_placed,
            "fills": len(result.fills),
            "shares": result.shares_traded,
            "realized_pnl": round(result.realized_pnl, 4),
            "unrealized_pnl": round(result.unrealized_pnl, 4),
            "pnl": round(result.total_pnl, 4),
            "fees": round(result.total_fees, 4),
            "max_drawdown": round(result.max_drawdown, 4),
            "peak_exposure": round(result.peak_gross_exposure, 2),
            "end_position": result.final_positions.get(symbol, 0),
            "halted": result.halted,
            **{f"markout_{k}": round(v * 100, 3) for k, v in result.markouts.items()},  # cents/share
            "seconds": round(time.perf_counter() - started, 2),
        })
        if job.get("curve"):
            row["curve"] = sample_curve(result.equity)
        rows.append(row)
    return rows


CURVE_STEP = 10  # seconds between the points of a run's portfolio curve


def sample_curve(equity, step: int = CURVE_STEP) -> List[list]:
    """[[time, total P&L, gross exposure], ...]: the last equity point in each `step`-second bucket."""
    buckets = {}
    for p in equity:
        buckets[int(p.timestamp // step * step)] = [round(p.total_pnl, 4), round(p.gross_exposure, 2)]
    return [[t, *v] for t, v in sorted(buckets.items())]


RESULT_FIELDS = [
    "config_id", "day", "symbol", "price", "spread_cents", "spread_bps", "one_tick_pct", "touch_shares",
    "quotes_per_min", "lit_shares_per_min", "lit_dollars_per_min", "turnover_per_min", "vol_bps_1m",
    "spread_to_vol", "quotes", "trades", "orders", "fills", "shares", "realized_pnl", "unrealized_pnl",
    "pnl", "fees", "max_drawdown", "peak_exposure", "end_position", "halted", "markout_fill", "markout_1s",
    "markout_5s", "markout_30s", "seconds", "error",
]


def run_universe(config: dict, root: str = ROOT, days: Optional[Sequence[str]] = None,
                 symbols: Optional[Sequence[str]] = None, latency: float = 0.0, fee_per_share: float = 0.0,
                 use_trades: bool = True, workers: Optional[int] = None, log=print,
                 view: Optional[str] = None, **kwargs) -> List[dict]:
    """Backtest every (day, symbol) on disk in parallel; one result row each.

    kwargs: curve, progress and should_stop, as for run_configs.
    """
    return run_configs([config], root, days, symbols, latency, fee_per_share, use_trades, workers, log, view,
                       **kwargs)


def run_configs(configs: Sequence[dict], root: str = ROOT, days: Optional[Sequence[str]] = None,
                symbols: Optional[Sequence[str]] = None, latency: float = 0.0, fee_per_share: float = 0.0,
                use_trades: bool = True, workers: Optional[int] = None, log=print,
                view: Optional[str] = None, curve: bool = False,
                progress: Optional[Callable[[int, int], None]] = None,
                should_stop: Optional[Callable[[], bool]] = None) -> List[dict]:
    """Backtest every (day, symbol) under every config; rows carry the config's index as config_id.

    curve: give each row a 10-second P&L/exposure curve (see portfolio_summary).
    progress(done, total) is called as replays finish; once should_stop()
    returns true, replays not yet started are cancelled and the rows so far
    are returned.
    """
    days = list(days or list_days(root))
    jobs = []
    for day in days:
        available = list_symbols(root, day)
        for symbol in (symbols or available):
            if symbol in available:
                jobs.append({"root": root, "day": day, "symbol": symbol, "configs": list(configs),
                             "latency": latency, "fee_per_share": fee_per_share, "use_trades": use_trades,
                             "view": view, "curve": curve})
    if not jobs:
        raise ValueError(f"no data under {root} for those days/symbols; run the download first")
    # Big symbols first, so the long replays don't start last and leave cores idle.
    jobs.sort(key=lambda j: -os.path.getsize(quotes_path(root, j["day"], j["symbol"])))

    rows: List[dict] = []
    workers = workers or max(1, (os.cpu_count() or 2) - 1)
    stop = should_stop or (lambda: False)
    if workers == 1:
        for i, job in enumerate(jobs, start=1):
            if stop():
                break
            rows.extend(run_one(job))
            if progress:
                progress(i, len(jobs))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(run_one, job) for job in jobs]
            for i, future in enumerate(as_completed(futures), start=1):
                if future.cancelled():
                    continue
                rows.extend(future.result())
                if progress:
                    progress(i, len(jobs))
                if i % 25 == 0 or i == len(jobs):
                    log(f"  {i}/{len(jobs)} symbol-days done")
                if stop():
                    for f in futures:
                        f.cancel()
                    break
    rows.sort(key=lambda r: (r["config_id"], r["day"], r["symbol"]))
    return rows


def write_results(rows: List[dict], path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=RESULT_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def read_results(path: str) -> List[dict]:
    numeric = set(RESULT_FIELDS) - {"day", "symbol", "halted", "error"}
    rows = []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            for k in numeric:
                v = row.get(k)
                row[k] = float(v) if v not in (None, "") else None
            row["halted"] = row.get("halted") == "True"
            rows.append(row)
    return rows


# --- aggregation & selection --------------------------------------------------------

def by_symbol(rows: Iterable[dict]) -> Dict[str, dict]:
    """Per-symbol totals across days: P&L, shares, share-weighted markouts, market averages."""
    out: Dict[str, dict] = {}
    for r in rows:
        if r.get("error") or r.get("pnl") is None:
            continue
        s = out.setdefault(r["symbol"], {"symbol": r["symbol"], "days": 0, "up_days": 0, "pnl": 0.0,
                                         "shares": 0, "fills": 0, "_mk": {}, "_mkn": {}, "_mkt": {}})
        s["days"] += 1
        s["up_days"] += r["pnl"] > 0
        s["pnl"] += r["pnl"]
        s["shares"] += r["shares"] or 0
        s["fills"] += r["fills"] or 0
        for h in ("fill", "1s", "5s", "30s"):
            v = r.get(f"markout_{h}")
            if v is not None and r["shares"]:
                s["_mk"][h] = s["_mk"].get(h, 0.0) + v * r["shares"]
                s["_mkn"][h] = s["_mkn"].get(h, 0) + r["shares"]
        for k in ("price", "spread_cents", "spread_bps", "one_tick_pct", "touch_shares",
                  "turnover_per_min", "vol_bps_1m", "spread_to_vol", "lit_dollars_per_min"):
            if r.get(k) is not None:
                s["_mkt"].setdefault(k, []).append(r[k])
    for s in out.values():
        s["pnl_per_share_cents"] = s["pnl"] / s["shares"] * 100 if s["shares"] else None
        for h, total in s.pop("_mk").items():
            s[f"markout_{h}"] = total / s["_mkn"][h]
        s.pop("_mkn")
        for k, values in s.pop("_mkt").items():
            s[k] = statistics.fmean(values)
    return out


def format_table(stats: Dict[str, dict], sort_key: str = "pnl", limit: Optional[int] = None) -> str:
    def f(v, fmt):
        return format(v, fmt) if v is not None else "-".rjust(int(fmt.split(".")[0]))

    rows = sorted(stats.values(), key=lambda s: s.get(sort_key) or 0, reverse=True)
    lines = [f"{'Symbol':<7}{'Price':>8}{'Spr c':>7}{'Spr bp':>7}{'1tick%':>7}{'Turn/m':>7}"
             f"{'Vol1m':>7}{'Days':>5}{'Up':>4}{'Fills':>6}{'Shares':>7}{'P&L $':>9}{'c/sh':>7}"
             f"{'MkFill':>7}{'Mk1s':>7}{'Mk30s':>7}"]
    for s in rows[:limit]:
        lines.append(
            f"{s['symbol']:<7}{f(s.get('price'), '8.2f')}{f(s.get('spread_cents'), '7.2f')}"
            f"{f(s.get('spread_bps'), '7.2f')}{f(s.get('one_tick_pct'), '7.0f')}"
            f"{f(s.get('turnover_per_min'), '7.2f')}{f(s.get('vol_bps_1m'), '7.1f')}"
            f"{s['days']:>5}{s['up_days']:>4}{s['fills']:>6}{s['shares']:>7}{s['pnl']:>9.2f}"
            f"{f(s.get('pnl_per_share_cents'), '7.2f')}{f(s.get('markout_fill'), '7.2f')}"
            f"{f(s.get('markout_1s'), '7.2f')}{f(s.get('markout_30s'), '7.2f')}")
    total_pnl = sum(s["pnl"] for s in stats.values())
    total_shares = sum(s["shares"] for s in stats.values())
    lines.append(f"{'All':<7}{'':>53}{sum(s['fills'] for s in stats.values()):>6}{total_shares:>7}"
                 f"{total_pnl:>9.2f}" + (f"{total_pnl / total_shares * 100:7.2f}" if total_shares else ""))
    return "\n".join(lines)


def walk_forward(rows: List[dict], train_days: int, rule, top: Optional[int] = None) -> dict:
    """Pick symbols with `rule` on the first `train_days` days; report how they did afterwards.

    rule(stats) takes one symbol's training-period totals (see ``by_symbol``)
    and returns a score: symbols scoring above zero are kept, highest first,
    at most `top` of them. The test period is every later day.
    """
    days = sorted({r["day"] for r in rows})
    if not 0 < train_days < len(days):
        raise ValueError(f"need between 1 and {len(days) - 1} training days, have {len(days)} days")
    train, test = set(days[:train_days]), set(days[train_days:])
    train_stats = by_symbol(r for r in rows if r["day"] in train)
    test_stats = by_symbol(r for r in rows if r["day"] in test)
    scores = ((rule(s), sym) for sym, s in train_stats.items())
    scored = sorted(((score, sym) for score, sym in scores if score is not None), reverse=True)
    chosen = [sym for score, sym in scored if score > 0][:top]

    def total(stats, symbols):
        pnl = sum(stats[s]["pnl"] for s in symbols if s in stats)
        shares = sum(stats[s]["shares"] for s in symbols if s in stats)
        return {"symbols": len(symbols), "pnl": pnl, "shares": shares,
                "cents_per_share": pnl / shares * 100 if shares else None}

    return {
        "train_days": sorted(train), "test_days": sorted(test), "chosen": chosen,
        "train_chosen": total(train_stats, chosen), "test_chosen": total(test_stats, chosen),
        "test_all": total(test_stats, list(test_stats)),
        "test_stats": {s: test_stats[s] for s in chosen if s in test_stats},
    }


SELECTION_RULES = {
    # What the strategy itself made per share on the training days.
    "pnl": lambda s: s.get("pnl_per_share_cents") if s["shares"] else None,
    # Markout a second after the fill: how often fills got picked off, without
    # the noise of where the price drifted while the position was held.
    "markout": lambda s: s.get("markout_1s"),
    # Market structure only, no P&L: half the spread against one-minute volatility.
    "spread_to_vol": lambda s: (s.get("spread_to_vol") or 0) - 0.5,
}


# --- parameter sweeps ------------------------------------------------------------------

def expand_grid(grid: Dict[str, Sequence]) -> List[Dict[str, object]]:
    """Every combination of the grid's values: {"a": [1, 2], "b": [3]} -> [{a:1,b:3}, {a:2,b:3}]."""
    combos: List[Dict[str, object]] = [{}]
    for key, values in grid.items():
        combos = [{**c, key: v} for c in combos for v in values]
    return combos


def apply_params(config: dict, params: Dict[str, object]) -> dict:
    for key, value in params.items():
        config = deep_merge(config, _section_for(key, value))
    return config


def summarize_sweep(rows: List[dict], combos: List[Dict[str, object]], train_days: int) -> List[dict]:
    """One line per parameter combination: P&L on the first `train_days` days and on the rest.

    Choose on "train" only; "test" is what the choice would have made on
    days it never saw, which is the number to believe.
    """
    days = sorted({r["day"] for r in rows})
    train = set(days[:train_days])
    out = []
    for config_id, params in enumerate(combos):
        line = {"config_id": config_id, **params}
        for label, keep in (("train", lambda d: d in train), ("test", lambda d: d not in train)):
            picked = [r for r in rows if r["config_id"] == config_id and keep(r["day"]) and not r.get("error")]
            pnl = sum(r["pnl"] or 0 for r in picked)
            shares = sum(r["shares"] or 0 for r in picked)
            symbols = by_symbol(picked)
            line[f"{label}_pnl"] = round(pnl, 2)
            line[f"{label}_shares"] = int(shares)
            line[f"{label}_cents_per_share"] = round(pnl / shares * 100, 3) if shares else None
            line[f"{label}_symbols_up"] = sum(1 for v in symbols.values() if v["pnl"] > 0)
            line[f"{label}_symbols"] = len(symbols)
            line[f"{label}_t"] = t_stat(day_totals(picked, row_pnl))
            markouts = day_totals(picked, row_markout)
            line[f"{label}_markout"] = round(sum(markouts), 2)
            line[f"{label}_markout_t"] = t_stat(markouts)
        out.append(line)
    return out


def rolling_walk_forward(rows: List[dict], combos: List[Dict[str, object]], lookback: int,
                         choose_by: str = "pnl") -> dict:
    """Each day, trade the config that did best over the previous `lookback` days.

    choose_by: "pnl", or "markout" to pick on the less noisy 30-second mark
    (see row_markout). Results are P&L either way.

    This is how settings would really be chosen: from recent results only,
    then lived with for a day. Returns the day-by-day choices and the
    combined P&L of those choices, next to the best single config in
    hindsight (which no one could have picked in advance).
    """
    days = sorted({r["day"] for r in rows})
    if not 0 < lookback < len(days):
        raise ValueError(f"lookback must be between 1 and {len(days) - 1} days")
    value = {"pnl": row_pnl, "markout": row_markout}[choose_by]
    daily: Dict[tuple, float] = {}
    score: Dict[tuple, float] = {}
    for r in rows:
        if r.get("error") or r.get("pnl") is None:
            continue
        key = (int(r["config_id"]), r["day"])
        daily[key] = daily.get(key, 0.0) + r["pnl"]
        score[key] = score.get(key, 0.0) + value(r)
    steps = []
    for i in range(lookback, len(days)):
        window = days[i - lookback:i]
        best = max(range(len(combos)), key=lambda c: sum(score.get((c, d), 0.0) for d in window))
        pnl = daily.get((best, days[i]), 0.0)
        steps.append({"day": days[i], "config_id": best, "params": combos[best], "pnl": round(pnl, 2)})
    test_days = days[lookback:]
    hindsight = max(range(len(combos)), key=lambda c: sum(daily.get((c, d), 0.0) for d in test_days))
    return {
        "steps": steps,
        "pnl": round(sum(s["pnl"] for s in steps), 2),
        "t": t_stat([s["pnl"] for s in steps]),
        "hindsight": {"config_id": hindsight, "params": combos[hindsight],
                      "pnl": round(sum(daily.get((hindsight, d), 0.0) for d in test_days), 2)},
    }


def row_pnl(row: dict) -> float:
    return row["pnl"] or 0.0


def row_markout(row: dict) -> float:
    """Dollars made on the row's fills, each marked to the mid 30 seconds later.

    P&L also carries whatever the inventory did afterwards, which is mostly
    noise. This keeps the part the quoting controls, so it separates settings
    with far fewer days.
    """
    return (row.get("markout_30s") or 0.0) * (row.get("shares") or 0) / 100


def day_totals(rows: Iterable[dict], value: Callable[[dict], float]) -> List[float]:
    totals: Dict[str, float] = {}
    for r in rows:
        totals[r["day"]] = totals.get(r["day"], 0.0) + value(r)
    return [totals[d] for d in sorted(totals)]


def t_stat(values: Sequence[float]) -> Optional[float]:
    """Mean over its standard error: how many standard errors the total is from zero.

    Pass one value per day (see day_totals), not per symbol: symbols share the
    market's moves within a day, so they aren't independent. Treat |t| below
    ~2 as no evidence either way.
    """
    if len(values) < 2:
        return None
    sd = statistics.stdev(values)
    return round(statistics.fmean(values) / (sd / math.sqrt(len(values))), 2) if sd else None


def combine_curves(curves: Sequence[List[list]]) -> List[list]:
    """Add up several symbols' [[time, P&L, exposure], ...] curves into one portfolio curve.

    Each symbol holds its last value between its own points (and 0 before its
    first), so the sum at each time is what the whole book showed then.
    """
    times = sorted({p[0] for c in curves for p in c})
    total = [[t, 0.0, 0.0] for t in times]
    for c in curves:
        j, last = 0, (0.0, 0.0)
        for point in total:
            while j < len(c) and c[j][0] <= point[0]:
                last = (c[j][1], c[j][2])
                j += 1
            point[1] += last[0]
            point[2] += last[1]
    return [[t, round(p, 4), round(e, 2)] for t, p, e in total]


def portfolio_summary(rows: List[dict], bankroll: float) -> dict:
    """Totals for trading every symbol in `rows` at once, from a starting bankroll.

    Days run back to back: each day's P&L adds to the bankroll the next starts
    with. With curves (run_configs(curve=True)) the drawdown and the capital
    in use are measured on the whole book at once; without them, peak
    exposure is the sum of each symbol's own peak, an upper bound.
    """
    ok = [r for r in rows if not r.get("error")]
    days = []
    for day in sorted({r["day"] for r in ok}):
        day_rows = [r for r in ok if r["day"] == day]
        curves = [r["curve"] for r in day_rows if r.get("curve")]
        curve = combine_curves(curves) if curves else []
        peak, dd = 0.0, 0.0
        for _, pnl, _ in curve:
            peak = max(peak, pnl)
            dd = max(dd, peak - pnl)
        days.append({
            "day": day,
            "pnl": round(sum(r["pnl"] or 0 for r in day_rows), 2),
            "shares": sum(r["shares"] or 0 for r in day_rows),
            "fills": sum(r["fills"] or 0 for r in day_rows),
            "symbols": len(day_rows),
            "up_symbols": sum(1 for r in day_rows if (r["pnl"] or 0) > 0),
            "max_drawdown": round(dd, 2) if curve else None,
            "peak_exposure": round(max((p[2] for p in curve), default=0.0) if curve
                                   else sum(r.get("peak_exposure") or 0 for r in day_rows), 2),
            "curve": curve,
        })

    # The whole run as one account: bankroll, plus each day's P&L in turn.
    equity, high, max_dd, max_dd_pct = bankroll, bankroll, 0.0, 0.0
    for d in days:
        start = equity
        path = [p[1] for p in d["curve"]] or [d["pnl"]]
        for pnl in path + [d["pnl"]]:
            value = start + pnl
            high = max(high, value)
            max_dd = max(max_dd, high - value)
            if high > 0:
                max_dd_pct = max(max_dd_pct, (high - value) / high * 100)
        equity = start + d["pnl"]
        d["ending_bankroll"] = round(equity, 2)

    total = sum(d["pnl"] for d in days)
    shares = sum(d["shares"] for d in days)
    peak_exposure = max((d["peak_exposure"] for d in days), default=0.0)
    daily = [d["pnl"] for d in days]
    return {
        "bankroll": bankroll,
        "total_pnl": round(total, 2),
        "ending_bankroll": round(bankroll + total, 2),
        "return_pct": round(total / bankroll * 100, 4) if bankroll else None,
        "days": days,
        "day_count": len(days),
        "up_days": sum(1 for v in daily if v > 0),
        "best_day": max(days, key=lambda d: d["pnl"])["day"] if days else None,
        "best_day_pnl": max(daily, default=0.0),
        "worst_day": min(days, key=lambda d: d["pnl"])["day"] if days else None,
        "worst_day_pnl": min(daily, default=0.0),
        "avg_day_pnl": round(total / len(days), 2) if days else 0.0,
        "t_days": t_stat(daily),
        "max_drawdown": round(max_dd, 2),
        "max_drawdown_pct": round(max_dd_pct, 4),
        "peak_exposure": round(peak_exposure, 2),
        "peak_exposure_pct": round(peak_exposure / bankroll * 100, 2) if bankroll else None,
        "exposure_measured": all(d["curve"] for d in days),
        "shares": shares,
        "fills": sum(d["fills"] for d in days),
        "cents_per_share": round(total / shares * 100, 3) if shares else None,
        "symbols": len({r["symbol"] for r in ok}),
        "replays": len(rows),
        "errors": len(rows) - len(ok),
    }


def format_portfolio(summary: dict) -> str:
    s = summary
    pct = lambda v: "-" if v is None else f"{v:+.3f}%"
    lines = [
        f"Starting bankroll  ${s['bankroll']:,.2f}",
        f"Total P&L          ${s['total_pnl']:,.2f} ({pct(s['return_pct'])} on the bankroll)",
        f"Ending bankroll    ${s['ending_bankroll']:,.2f}",
        f"Days               {s['day_count']} ({s['up_days']} up), average ${s['avg_day_pnl']:,.2f}/day"
        + (f", t = {s['t_days']:.2f}" if s["t_days"] is not None else ""),
        f"Max drawdown       ${s['max_drawdown']:,.2f} ({s['max_drawdown_pct']:.3f}% from the high)",
        f"Peak capital used  ${s['peak_exposure']:,.2f}"
        + (f" ({s['peak_exposure_pct']:.0f}% of the bankroll)" if s["peak_exposure_pct"] is not None else "")
        + ("" if s["exposure_measured"] else " (upper bound)"),
        "",
        f"{'Day':<12}{'P&L':>11}{'Bankroll':>14}{'Shares':>9}{'Symbols up':>12}{'Peak used':>12}",
    ]
    for d in s["days"]:
        lines.append(f"{d['day']:<12}{d['pnl']:>11,.2f}{d['ending_bankroll']:>14,.2f}{int(d['shares']):>9}"
                     f"{d['up_symbols']:>6}/{d['symbols']:<5}{d['peak_exposure']:>12,.0f}")
    return "\n".join(lines)


def format_sweep(summary: List[dict], params: Sequence[str]) -> str:
    lines = ["  ".join(f"{p:>14}" for p in params) +
             f"{'Train P&L':>11}{'c/sh':>7}{'Up':>7}{'Test P&L':>11}{'c/sh':>7}{'Up':>7}{'Test t':>8}{'30s mark':>11}{'Mark t':>8}"]
    def t(v):
        return f"{v:8.2f}" if v is not None else f"{'-':>8}"

    for line in sorted(summary, key=lambda l: l["train_pnl"], reverse=True):
        def cps(v):
            return f"{v:7.2f}" if v is not None else f"{'-':>7}"
        lines.append("  ".join(f"{str(line[p]):>14}" for p in params) +
                     f"{line['train_pnl']:>11.2f}{cps(line['train_cents_per_share'])}"
                     f"{line['train_symbols_up']:>4}/{line['train_symbols']:<2}"
                     f"{line['test_pnl']:>11.2f}{cps(line['test_cents_per_share'])}"
                     f"{line['test_symbols_up']:>4}/{line['test_symbols']:<2}"
                     f"{t(line['test_t'])}{line['test_markout']:>11.2f}{t(line['test_markout_t'])}")
    return "\n".join(lines)


# --- CLI ---------------------------------------------------------------------------------

RISK_KEYS = {"max_position_size", "max_position_per_symbol", "max_daily_loss", "max_daily_profit",
             "max_inventory_skew"}


ACCOUNT_KEYS = {"starting_bankroll"}
COST_KEYS = {"commission_plan", "maker_rebate", "taker_fee"}


def section_for_key(key: str) -> str:
    """Which config section a flat parameter name lives in."""
    if key in ACCOUNT_KEYS:
        return "account"
    if key in COST_KEYS:
        return "costs"
    return "risk_parameters" if key in RISK_KEYS else "market_making"


def _section_for(key: str, value) -> dict:
    return {section_for_key(key): {key: value}}


def _parse_value(text: str):
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


def _parse_override(text: str):
    key, _, value = text.partition("=")
    if not value:
        raise argparse.ArgumentTypeError(f"expected key=value, got {text!r}")
    return _section_for(key, _parse_value(value))


def _parse_grid(text: str):
    key, _, values = text.partition("=")
    if not values:
        raise argparse.ArgumentTypeError(f"expected key=v1,v2,..., got {text!r}")
    return key, [_parse_value(v) for v in values.split(",")]


def _load_config(path: str, overrides: List[dict]) -> dict:
    config = {}
    if os.path.exists(path):
        with open(path) as f:
            config = json.load(f)
    config.pop("api", None)  # workers don't need credentials
    config.pop("symbols", None)
    for o in overrides:
        config = deep_merge(config, o)
    return config


def main(argv=None):
    parser = argparse.ArgumentParser(description="Market making across a universe of symbols and days.")
    sub = parser.add_subparsers(dest="command", required=True)

    d = sub.add_parser("download", help="download quotes and trades for many symbols and days")
    d.add_argument("--days", nargs=2, metavar=("FIRST", "LAST"), required=True,
                   help="first and last day, e.g. 2026-12-14 2026-12-18 (weekdays in between)")
    d.add_argument("--window", nargs=2, metavar=("START", "END"), default=["10:00", "10:30"],
                   help="New York time window each day (default 10:00 10:30)")
    d.add_argument("--symbols", nargs="+", default=DEFAULT_UNIVERSE)
    d.add_argument("--root", default=ROOT)
    d.add_argument("--workers", type=int, default=6, help="parallel download processes")
    d.add_argument("--batch", type=int, default=1,
                   help="symbols per request; 20-30 is much faster for thinly traded symbols")
    d.add_argument("--no-benchmark", action="store_true",
                   help="skip SPY (over full days it is most of the download); turns the market-bias signal off")
    d.add_argument("--feed", choices=("sip",) + VIEW_FEEDS, default="sip",
                   help="sip (default): quotes and trades to trade against; iex: just IEX quotes, "
                        "what a live bot on Alpaca's free plan sees (for backtest --view iex)")
    d.add_argument("--config", default="config.json", help="for the API keys")

    b = sub.add_parser("backtest", help="backtest every downloaded (symbol, day) in parallel")
    b.add_argument("--root", default=ROOT)
    b.add_argument("--config", default="config.json", help="strategy/risk parameters")
    b.add_argument("--set", dest="overrides", type=_parse_override, action="append", default=[],
                   metavar="KEY=VALUE", help="override a parameter, e.g. --set order_size=1 (repeatable)")
    b.add_argument("--days", nargs="+", help="only these days")
    b.add_argument("--symbols", nargs="+", help="only these symbols")
    b.add_argument("--latency", type=float, default=0.2, help="order-entry latency, seconds (default 0.2)")
    b.add_argument("--fee-per-share", type=float, default=0.0)
    b.add_argument("--no-trades", action="store_true")
    b.add_argument("--view", choices=VIEW_FEEDS,
                   help="the strategy decides from this feed's quotes (as live on the free plan); fills use SIP")
    b.add_argument("--workers", type=int, help="processes (default: cores - 1)")
    b.add_argument("--out", default=os.path.join(ROOT, "results.csv"))
    b.add_argument("--sort", default="pnl", help="column to sort the summary by")
    b.add_argument("--bankroll", type=float,
                   help="starting capital to measure returns against (default: account.starting_bankroll)")
    b.add_argument("--db", default=DEFAULT_DB, help="SQLite file the run is saved to (default %(default)s)")
    b.add_argument("--no-db", action="store_true", help="don't save the run to the database")

    w = sub.add_parser("sweep", help="try a grid of parameters; choose on early days, check on later ones")
    w.add_argument("--grid", type=_parse_grid, action="append", required=True, metavar="KEY=V1,V2,...",
                   help="parameter values to try, e.g. --grid spread_factor=0,0.2,0.5 (repeatable)")
    w.add_argument("--train-days", type=int, required=True, help="days to choose on; the rest are the test")
    w.add_argument("--root", default=ROOT)
    w.add_argument("--config", default="config.json", help="base parameters")
    w.add_argument("--set", dest="overrides", type=_parse_override, action="append", default=[],
                   metavar="KEY=VALUE", help="fixed override on top of the base config (repeatable)")
    w.add_argument("--days", nargs="+", help="only these days (default: all downloaded)")
    w.add_argument("--symbols", nargs="+")
    w.add_argument("--latency", type=float, default=0.2)
    w.add_argument("--fee-per-share", type=float, default=0.0)
    w.add_argument("--workers", type=int)
    w.add_argument("--view", choices=VIEW_FEEDS, help="as for backtest")
    w.add_argument("--out", default=os.path.join(ROOT, "sweep.csv"), help="every row, with config_id")
    w.add_argument("--lookback", type=int,
                   help="also walk forward: each day, use the config that did best over this many prior days")
    w.add_argument("--choose-by", choices=("pnl", "markout"), default="pnl",
                   help="what 'did best' means for --lookback: P&L, or fills marked 30 seconds later (less noisy)")

    s = sub.add_parser("select", help="walk-forward symbol selection from a results CSV")
    s.add_argument("--results", default=os.path.join(ROOT, "results.csv"))
    s.add_argument("--train-days", type=int, required=True)
    s.add_argument("--rule", choices=sorted(SELECTION_RULES), default="pnl")
    s.add_argument("--top", type=int, help="keep at most this many symbols")
    s.add_argument("--config-id", type=int, default=0, help="which config, for a sweep's CSV")

    args = parser.parse_args(argv)

    if args.command == "download":
        api = ConfigManager(config_file=args.config).get_api_config()
        days = trading_days(*args.days)
        print(f"Downloading {len(args.symbols)} symbols x {len(days)} days, "
              f"{args.window[0]}-{args.window[1]} New York time, into {args.root}")
        counts = download_universe(api, args.symbols, days, *args.window, root=args.root,
                                   workers=args.workers, feed=args.feed, batch=args.batch,
                                   benchmark=not args.no_benchmark)
        got = sum(1 for n in counts.values() if n)
        print(f"Done: {got} new symbol-days, {sum(counts.values()):,} quotes.")

    elif args.command == "backtest":
        config = _load_config(args.config, args.overrides)
        bankroll = args.bankroll or ConfigManager.from_dict(config).get_account().get("starting_bankroll") or 0
        started = time.perf_counter()
        rows = run_universe(config, root=args.root, days=args.days, symbols=args.symbols,
                            latency=args.latency, fee_per_share=args.fee_per_share,
                            use_trades=not args.no_trades, workers=args.workers, view=args.view, curve=True)
        write_results(rows, args.out)
        summary = portfolio_summary(rows, bankroll)
        saved = ""
        if not args.no_db:
            from market_maker.store import ResultStore

            store = ResultStore(args.db)
            run_id = store.create_run(config=config, days=sorted({r["day"] for r in rows}), symbols=args.symbols,
                                      bankroll=bankroll, feed=args.view or "sip", latency=args.latency,
                                      fee_per_share=args.fee_per_share, name="universe backtest (CLI)")
            store.finish_run(run_id, rows, summary)
            store.close()
            saved = f"; saved as run {run_id} in {args.db}"
        errors = [r for r in rows if r.get("error")]
        for r in errors:
            print(f"  {r['day']} {r['symbol']}: {r['error']}", file=sys.stderr)
        print(f"\n{len(rows)} replays in {time.perf_counter() - started:.0f}s; results in {args.out}{saved}\n")
        print("Per symbol, all days (spread/vol columns are averages; markouts in cents/share):")
        print(format_table(by_symbol(rows), sort_key=args.sort))
        print("\nAll symbols traded together, day by day:")
        print(format_portfolio(summary))

    elif args.command == "sweep":
        base = _load_config(args.config, args.overrides)
        grid = dict(args.grid)
        combos = expand_grid(grid)
        configs = [apply_params(base, c) for c in combos]
        started = time.perf_counter()
        print(f"{len(combos)} parameter combinations over every downloaded symbol-day...")
        rows = run_configs(configs, root=args.root, days=args.days, symbols=args.symbols, latency=args.latency,
                           fee_per_share=args.fee_per_share, workers=args.workers, view=args.view)
        write_results(rows, args.out)
        summary = summarize_sweep(rows, combos, args.train_days)
        days = sorted({r["day"] for r in rows})
        print(f"\nDone in {time.perf_counter() - started:.0f}s; rows in {args.out}")
        print(f"Train: {', '.join(days[:args.train_days])}   Test: {', '.join(days[args.train_days:])}")
        print("Sorted by training P&L. 'Up' = symbols with positive P&L. '30s mark' = test-day fills marked to\n"
              "the mid 30 seconds later, in dollars: less noisy than P&L. Each t is the total before it in\n"
              "standard errors from zero, over days; below about 2 is indistinguishable from luck.\n")
        print(format_sweep(summary, list(grid)))
        if args.lookback:
            wf = rolling_walk_forward(rows, combos, args.lookback, args.choose_by)
            print(f"\nWalk forward, choosing each day by {args.choose_by} over the previous {args.lookback}:")
            for step in wf["steps"]:
                params = ", ".join(f"{k}={v}" for k, v in step["params"].items())
                print(f"  {step['day']}  {params:<50} {step['pnl']:>9.2f}")
            t = f"t = {wf['t']:.2f}" if wf["t"] is not None else "t = -"
            print(f"  Total {wf['pnl']:.2f} ({t}).  Best single config in hindsight: "
                  f"{wf['hindsight']['params']} {wf['hindsight']['pnl']:.2f}")

    elif args.command == "select":
        rows = [r for r in read_results(args.results) if int(r.get("config_id") or 0) == args.config_id]
        wf = walk_forward(rows, args.train_days, SELECTION_RULES[args.rule], top=args.top)
        print(f"Train: {', '.join(wf['train_days'])}   Test: {', '.join(wf['test_days'])}")
        print(f"Rule '{args.rule}' chose {len(wf['chosen'])}: {', '.join(wf['chosen']) or '(none)'}")
        for label, t in (("Train, chosen", wf["train_chosen"]), ("Test, chosen", wf["test_chosen"]),
                         ("Test, every symbol", wf["test_all"])):
            cps = f"{t['cents_per_share']:+.2f}c/share" if t["cents_per_share"] is not None else "-"
            print(f"  {label:<20} {t['symbols']:>3} symbols  P&L ${t['pnl']:>9.2f}  "
                  f"{int(t['shares']):>7} shares  {cps}")
        if wf["test_stats"]:
            print("\nChosen symbols on the test days:")
            print(format_table(wf["test_stats"]))


if __name__ == "__main__":
    main()
