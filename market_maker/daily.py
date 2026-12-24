"""Backtests of slower rules: pick stocks at one day's close, trade at the next open, hold for weeks.

    python -m market_maker.daily download             # about 30 minutes, into data/daily/
    python -m market_maker.daily backtest             # 6-month momentum against SPY
    python -m market_maker.daily backtest --rule random --start 2022-01-01

Alpaca's list of assets leaves out many companies that were bought or went
bust, though it still serves their prices. Testing only what the list has
makes a rule look better than it was, so `download` also asks for every
possible ticker of up to four letters.
"""

import argparse
import itertools
import json
import os
import re
import string
import threading
import time
from collections import Counter, defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from typing import Dict, Optional, Sequence

import numpy as np
import pandas as pd

from .costs import CostModel

ROOT = os.path.join("data", "daily")
FIELDS = ("open", "high", "low", "close", "volume")
BARS_URL = "https://data.alpaca.markets/v2/stocks/bars"
ASSETS_URL = "https://paper-api.alpaca.markets/v2/assets"
BENCHMARK, CASH = "SPY", "BIL"

FUND_NAME = re.compile(
    r"\b(ETFs?|ETNs?|Funds?|iShares|SPDR|ProShares|Direxion|Invesco|Vanguard|WisdomTree|VanEck|Trust Units|Warrants?"
    r"|Units?|Rights?|Preferred|Notes|Bear|Bull|2X|3X|Daily|Index|Ultra|Grayscale|Bitcoin Trust"
    r"|Shares of Beneficial Interest in)\b", re.I)


# --- download -----------------------------------------------------------------

class AlpacaBars:
    """Daily and monthly bars for many symbols at once, under the free plan's request limit."""

    def __init__(self, key: str, secret: str, per_minute: int = 180):
        self._headers = {"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": secret}
        self._per_minute, self._sent, self._lock = per_minute, deque(), threading.Lock()

    def _wait_turn(self):
        while True:
            with self._lock:
                now = time.monotonic()
                while self._sent and now - self._sent[0] >= 60:
                    self._sent.popleft()
                if len(self._sent) < self._per_minute:
                    self._sent.append(now)
                    return
                wait = 60 - (now - self._sent[0])
            time.sleep(wait)

    def get(self, url: str, params: dict):
        import requests
        for _ in range(12):
            self._wait_turn()
            try:
                r = requests.get(url, params=params, headers=self._headers, timeout=60)
            except requests.RequestException:
                time.sleep(3)
                continue
            if r.status_code == 429 or r.status_code >= 500:
                time.sleep(5)
                continue
            if r.status_code >= 400:
                raise ValueError(f"{r.status_code}: {r.text[:200]}")
            return r.json()
        raise RuntimeError(f"gave up on {url} after 12 tries")

    def bars(self, symbols: Sequence[str], timeframe: str, start: str, end: str) -> Dict[str, list]:
        """Rows of (day, open, high, low, close, volume), adjusted for splits and dividends."""
        out, params = {}, dict(symbols=",".join(symbols), timeframe=timeframe, start=start, end=end,
                               adjustment="all", feed="sip", limit=10000)
        while True:
            try:
                page = self.get(BARS_URL, params)
            except ValueError:  # one bad symbol fails the whole request, so narrow it down
                if len(symbols) == 1:
                    return {}
                half = len(symbols) // 2
                return {**self.bars(symbols[:half], timeframe, start, end),
                        **self.bars(symbols[half:], timeframe, start, end)}
            for s, rows in (page.get("bars") or {}).items():
                out.setdefault(s, []).extend((b["t"][:10], b["o"], b["h"], b["l"], b["c"], b["v"]) for b in rows)
            if not page.get("next_page_token"):
                return out
            params["page_token"] = page["next_page_token"]

    def many(self, symbols: Sequence[str], timeframe: str, start: str, end: str, batch: int) -> Dict[str, list]:
        out = {}
        groups = [symbols[i:i + batch] for i in range(0, len(symbols), batch)]
        with ThreadPoolExecutor(8) as pool:
            for i, rows in enumerate(pool.map(lambda g: self.bars(g, timeframe, start, end), groups), 1):
                out.update(rows)
                if i % 50 == 0 or i == len(groups):
                    print(f"{timeframe}: {i}/{len(groups)} requests, {len(out)} symbols found", flush=True)
        return out


def every_ticker() -> list:
    """Every possible ticker of one to four letters."""
    return ["".join(t) for n in range(1, 5) for t in itertools.product(string.ascii_uppercase, repeat=n)]


def split_companies(symbol: str, days: np.ndarray, rows: np.ndarray, max_gap: int = 20, min_days: int = 60) -> dict:
    """Cut a ticker's history where another company took it over.

    A gap of weeks, or a price that jumps more than 8x or falls 96% overnight,
    means the ticker was reused, not that anyone made or lost that much.
    The latest company keeps the plain symbol; earlier ones become SYMBOL#0, #1...
    """
    close = rows[:, 3]
    ratio = close[1:] / np.maximum(close[:-1], 1e-9)
    cuts = np.flatnonzero((np.diff(days) > np.timedelta64(max_gap, "D")) | (ratio > 8) | (ratio < 0.04)) + 1
    edges = [0, *cuts.tolist(), len(days)]
    out = {}
    for k, (i, j) in enumerate(zip(edges, edges[1:])):
        if j - i >= min_days:
            out[symbol if j == len(days) else f"{symbol}#{k}"] = (days[i:j], rows[i:j])
    return out


def find_duplicates(close: pd.DataFrame, volume: pd.DataFrame) -> set:
    """Columns that repeat another one: a company that changed ticker is served under both.

    The same share volume on the same days gives it away. The one with the
    later last day, then the longer history, is kept.
    """
    last, length = close.apply(lambda c: c.last_valid_index()), close.notna().sum()
    owner, drop = {}, set()
    for s in sorted(close.columns, key=lambda s: (-last[s].value, -length[s])):
        v = volume[s].values
        keys = [(i, v[i]) for i in np.flatnonzero(v > 1000)[::7]]
        hits = Counter(owner[k] for k in keys if k in owner)
        if hits and hits.most_common(1)[0][1] > 0.5 * len(keys):
            drop.add(s)
            continue
        for k in keys:
            owner.setdefault(k, s)
    return drop


def build_panel(history: Dict[str, tuple], names: Dict[str, str], benchmark: pd.Series, top: int = 1000) -> dict:
    """Tables of day by company for each field, plus `rank`: 1 = most traded over the last 60 days.

    `rank` uses only what was known that day, so a universe such as "the 500
    most traded" holds the companies that were big then, not those that are now.
    """
    companies, unnamed = {}, set()
    for symbol, (days, rows) in history.items():
        for name, part in split_companies(symbol, days, rows).items():
            current = name == symbol
            if current and FUND_NAME.search(names.get(symbol) or ""):
                continue
            if not current or not names.get(symbol):
                unnamed.add(name)
            companies[name] = part
    index = np.unique(np.concatenate([d for d, _ in companies.values()]))
    cube = np.full((len(FIELDS), len(index), len(companies)), np.nan)
    for j, (days, rows) in enumerate(companies.values()):
        cube[:, np.searchsorted(index, days), j] = rows.T
    panel = {f: pd.DataFrame(cube[i], index=pd.to_datetime(index), columns=list(companies))
             for i, f in enumerate(FIELDS)}
    close, volume = panel["close"], panel["volume"]

    # Funds without a name on file give themselves away by barely moving or tracking the market.
    check = close[sorted(unnamed)].pct_change(fill_method=None)
    market = benchmark.pct_change().reindex(close.index)
    vol = check.std() * 252 ** 0.5
    funds = [s for s in check if not vol[s] >= 0.10 or check[s].corr(market) > 0.85]
    drop = find_duplicates(close, volume) | set(funds)
    traded = (close * volume).drop(columns=list(drop)).rolling(60, min_periods=40).median()
    rank = traded.rank(axis=1, ascending=False)
    keep = rank.columns[(rank <= top).any()]
    return {**{f: panel[f][keep] for f in FIELDS}, "rank": rank[keep]}


def download(client: AlpacaBars, root: str = ROOT, start: str = "2016-01-01", end: Optional[str] = None,
             top: int = 1500) -> dict:
    """Daily history of every stock that was ever among the `top` most traded in a month."""
    end = end or (date.today() - timedelta(days=1)).isoformat()
    names: Dict[str, str] = {}
    for status in ("inactive", "active"):  # active last: its name wins for a reused ticker
        for a in client.get(ASSETS_URL, dict(status=status, asset_class="us_equity")):
            names[a["symbol"]] = a.get("name") or ""
    listed = sorted(s for s in names if re.fullmatch(r"[A-Z]{1,5}(\.[A-Z])?", s))
    monthly = client.many(listed, "1Month", start, end, 150)
    monthly.update(client.many([s for s in every_ticker() if s not in names], "1Month", start, end, 1000))
    by_month = defaultdict(list)
    for s, rows in monthly.items():
        for day, _, _, _, close, volume in rows:
            by_month[day[:7]].append((close * volume, s))
    wanted = sorted({s for rows in by_month.values() for _, s in sorted(rows, reverse=True)[:top]} | {BENCHMARK, CASH})
    history = {s: (np.array([r[0] for r in rows], "datetime64[D]"), np.array([r[1:] for r in rows], float))
               for s, rows in client.many(wanted, "1Day", start, end, 40).items()}

    def closes(s):
        return pd.Series(history[s][1][:, 3], index=pd.to_datetime(history[s][0]))

    panel = build_panel(history, names, closes(BENCHMARK))
    panel["reference"] = pd.DataFrame({s: closes(s) for s in (BENCHMARK, CASH)}).reindex(panel["close"].index)
    save_panel(panel, root)
    return panel


def save_panel(panel: dict, root: str = ROOT):
    os.makedirs(root, exist_ok=True)
    arrays = {f: panel[f].values.astype("float32") for f in (*FIELDS, "rank")}
    path = os.path.join(root, "stocks.npz")
    with open(path + ".part", "wb") as f:
        np.savez_compressed(f, days=panel["close"].index.values.astype("datetime64[D]"),
                            symbols=np.array(panel["close"].columns, dtype=str),
                            reference=panel["reference"][[BENCHMARK, CASH]].values, **arrays)
    os.replace(path + ".part", path)


def load_panel(root: str = ROOT) -> dict:
    with np.load(os.path.join(root, "stocks.npz")) as z:
        index, symbols = pd.to_datetime(z["days"]), z["symbols"]
        panel = {f: pd.DataFrame(z[f].astype(float), index=index, columns=symbols) for f in (*FIELDS, "rank")}
        panel["reference"] = pd.DataFrame(z["reference"], index=index, columns=[BENCHMARK, CASH])
    return panel


# --- rules: a score per company per day, using that day's close and earlier ---

def momentum(panel: dict, months: int = 6) -> pd.DataFrame:
    """Return over the last `months`, leaving out the latest month, which tends to reverse."""
    close = panel["close"]
    return close.shift(21) / close.shift(21 * months) - 1


def random_picks(panel: dict) -> pd.DataFrame:
    """The control: what the same trading earns with no idea behind it."""
    close = panel["close"]
    return pd.DataFrame(np.random.default_rng(0).random(close.shape), index=close.index, columns=close.columns)


RULES = {"momentum": momentum, "random": random_picks}


# --- backtest -----------------------------------------------------------------

def final_prices(close: pd.DataFrame) -> pd.DataFrame:
    """Closes carried past a company's last day, or 0 if it stopped trading after a collapse.

    A takeover pays out near the last price. A stock that lost 40% within its
    last 20 days most likely failed, and is counted as a total loss.
    """
    filled = close.ffill()
    for s in close:
        i = close.index.get_loc(close[s].last_valid_index())
        if i < len(close) - 1 and close[s].iloc[i] < 0.6 * close[s].iloc[max(0, i - 20):i + 1].max():
            filled.iloc[i + 1:, filled.columns.get_loc(s)] = 0.0
    return filled


def choose(rank: np.ndarray, scores: np.ndarray, closes: np.ndarray, held, holdings: int = 20,
           universe: int = 500, keep_within: float = 2.0) -> list:
    """Column numbers to hold next, from one day's values. The paper trial uses this too."""
    usable = (rank <= universe) & ~np.isnan(closes) & ~np.isnan(scores)
    best = np.flatnonzero(usable)
    best = best[np.argsort(-scores[best], kind="stable")]
    keep = [j for j in best[:int(holdings * keep_within)] if j in held][:holdings]
    return keep + [j for j in best if j not in keep][:holdings - len(keep)]


def backtest(panel: dict, score: pd.DataFrame, start: str, end: str, holdings: int = 20, universe: int = 500,
             keep_within: float = 2.0, slippage_bps: float = 5.0, bankroll: float = 10_000.0, every: str = "month", offset: int = 0,
             costs: Optional[dict] = None, final: Optional[pd.DataFrame] = None) -> dict:
    """Hold the best `holdings` scores in equal amounts, reviewed `every` month, week or day.

    Chosen at the close `offset` trading days after the period's end and bought
    at the next open. A holding is kept while it ranks within `keep_within` x
    `holdings`, and small drifts are left alone, to save fees.
    """
    close, opens, rank = panel["close"], panel["open"].values, panel["rank"].values
    index, closes, scores = close.index, close.values, score.values
    final = (final_prices(close) if final is None else final).values
    model = CostModel(costs or {"commission_plan": "ibkr_tiered"})
    if every == "day":
        review = np.ones(len(index), bool)
    else:
        period = index.to_period({"month": "M", "week": "W"}[every])
        review = np.append(period[1:] != period[:-1], False)
    review = np.concatenate([np.zeros(offset, bool), review[:len(review) - offset]])
    first, stop = index.searchsorted(pd.Timestamp(start)), index.searchsorted(pd.Timestamp(end), side="right")
    if first < 1 or first >= stop:
        raise ValueError(f"no data between {start} and {end}")
    cash, held, chosen, equity, paid, trades = bankroll, {}, None, [], 0.0, 0
    for i in range(first - 1, stop):
        if chosen is not None:
            def price(j):
                return opens[i, j] if opens[i, j] == opens[i, j] else final[i, j]

            each = (cash + sum(q * price(j) for j, q in held.items())) / holdings
            for j in sorted(set(held) | set(chosen), key=lambda j: j in chosen):  # sells first
                p, target = price(j), each if j in chosen else 0.0
                change = target - held.get(j, 0.0) * p
                if j in held and target and abs(change) < 0.25 * target:
                    continue
                if not p > 0:
                    held.pop(j, None)
                    continue
                if change > 0 and opens[i, j] != opens[i, j]:
                    continue  # no longer trading
                fee = model.charge(0, 0.0, abs(change) / p, p, passive=False) + abs(change) * slippage_bps / 1e4
                cash, paid, trades = cash - change - fee, paid + fee, trades + 1
                if target:
                    held[j] = target / p
                else:
                    del held[j]
            chosen = None
        equity.append(cash + sum(q * final[i, j] for j, q in held.items()))
        if review[i]:
            chosen = choose(rank[i], scores[i], closes[i], held, holdings, universe, keep_within)
    curve = pd.Series(equity, index=index[first - 1:stop])
    return {"returns": curve.pct_change().iloc[1:], "equity": curve, "costs": paid, "trades": trades}


def summarize(returns: pd.Series, reference: pd.DataFrame) -> dict:
    """Yearly return, risk, and what is left after the market's part is taken out (`alpha`, with its t-stat)."""
    ref = reference.pct_change(fill_method=None).reindex(returns.index).fillna(0)
    excess, market = (returns - ref[CASH]).values, (ref[BENCHMARK] - ref[CASH]).values
    n, curve = len(returns), (1 + returns).cumprod()
    x = np.column_stack([np.ones(n), market])
    coef = np.linalg.lstsq(x, excess, rcond=None)[0]
    left = excess - x @ coef
    error = np.sqrt(np.linalg.inv(x.T @ x)[0, 0] * (left @ left) / (n - 2))
    return {"yearly": curve.iloc[-1] ** (252 / n) - 1, "volatility": returns.std() * 252 ** 0.5,
            "sharpe": excess.mean() / excess.std() * 252 ** 0.5,
            "drawdown": (curve / curve.cummax().clip(lower=1) - 1).min(),
            "beta": coef[1], "alpha": coef[0] * 252, "t": coef[0] / error if error > 1e-12 else 0.0}


OFFSETS = {"month": (0, 5, 10, 15), "week": (0, 1, 2, 3), "day": (0,)}


def compare(panel: dict, rule: str, start: str, end: str, every: str = "month", **options) -> dict:
    """A rule against SPY. Copies reviewed on different days stop one lucky date deciding the result."""
    score, final = RULES[rule](panel), final_prices(panel["close"])
    runs = [backtest(panel, score, start, end, every=every, offset=o, final=final, **options)
            for o in OFFSETS[every]]
    returns = pd.concat([r["returns"] for r in runs], axis=1).mean(axis=1)
    reference = panel["reference"]
    market = reference[BENCHMARK].pct_change(fill_method=None).reindex(returns.index).fillna(0)
    return {rule: summarize(returns, reference), BENCHMARK: summarize(market, reference)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    d = sub.add_parser("download", help="daily prices since 2016, delisted companies included")
    d.add_argument("--config", default="config.json")
    b = sub.add_parser("backtest", help="a rule against buying and holding SPY")
    b.add_argument("--rule", choices=sorted(RULES), default="momentum")
    b.add_argument("--start", default="2017-01-01")
    b.add_argument("--end", default="2100-01-01")
    b.add_argument("--every", choices=sorted(OFFSETS), default="month", help="how often holdings are reviewed")
    b.add_argument("--holdings", type=int, default=20)
    b.add_argument("--universe", type=int, default=500, help="choose among this many most-traded stocks")
    b.add_argument("--slippage-bps", type=float, default=5.0)
    b.add_argument("--bankroll", type=float, default=10_000.0)
    for p in (d, b):
        p.add_argument("--root", default=ROOT)
    args = parser.parse_args(argv)
    if args.command == "download":
        with open(args.config) as f:
            api = json.load(f)["api"]
        panel = download(AlpacaBars(api["key"], api["secret"]), args.root)
        print(f"{panel['close'].shape[1]} companies, {panel['close'].shape[0]} days in {args.root}")
        return
    table = compare(load_panel(args.root), args.rule, args.start, args.end, every=args.every, holdings=args.holdings,
                    universe=args.universe, slippage_bps=args.slippage_bps, bankroll=args.bankroll)
    print(f"{'':10}{'yearly':>9}{'swings':>9}{'worst':>9}{'sharpe':>8}{'alpha':>9}{'t':>6}")
    for name, s in table.items():
        print(f"{name:10}{s['yearly']:>9.1%}{s['volatility']:>9.1%}{s['drawdown']:>9.1%}{s['sharpe']:>8.2f}"
              f"{s['alpha']:>9.1%}{s['t']:>6.1f}")


if __name__ == "__main__":
    main()
