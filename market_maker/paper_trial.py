"""Runs the 6-month momentum rule in an Alpaca paper account, to test it on days no backtest has seen.

    python -m market_maker.paper_trial serve     # runs by itself, once every trading day (what the container does)
    python -m market_maker.paper_trial preview   # what it would trade now; sends nothing
    python -m market_maker.paper_trial run       # one day's trades, now
    python -m market_maker.paper_trial status    # result so far, after IBKR's fees, against SPY; changes nothing

The rule's settings are fixed below. Tuning them mid-trial would make the
result meaningless. The trial keeps its own books in data/paper_trial.json and
stops trading if they ever disagree with the account. It can only reach
Alpaca's paper address, never a live account.

Keys come from MARKET_MAKER_API_KEY and MARKET_MAKER_API_SECRET, or config.json.
"""

import argparse
import copy
import json
import os
import time
import traceback
from datetime import date, datetime, timedelta
from datetime import time as clock_time
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from . import daily
from .costs import CostModel

PAPER_URL = "https://paper-api.alpaca.markets/v2"  # deliberately not configurable
TRADES_URL = "https://data.alpaca.markets/v2/stocks/trades/latest"
BOOKS = os.path.join("data", "paper_trial.json")
BANKROLL, HOLDINGS, UNIVERSE, KEEP_WITHIN, DRIFT = 10_000.0, 20, 500, 2.0, 0.25
START_AT = clock_time(9, 35)  # a few minutes in, once opening prices have settled
MAX_ATTEMPTS = 3  # a day, for orders that were refused or never arrived
CLOSED = ("filled", "canceled", "expired", "rejected", "done_for_day")
EASTERN = ZoneInfo("America/New_York")


class Mismatch(RuntimeError):
    """The books and the account disagree, so trading on either would be a guess."""


class Broker(daily.AlpacaBars):
    def market_order(self, symbol: str, qty: float, side: str, order_id: str):
        """Send a day market order. An order ID Alpaca already has is not sent twice."""
        import requests
        self._wait_turn()
        body = dict(symbol=symbol, qty=str(qty), side=side, type="market", time_in_force="day",
                    client_order_id=order_id)
        r = requests.post(f"{PAPER_URL}/orders", json=body, headers=self._headers, timeout=60)
        if r.status_code >= 400 and "client_order_id must be unique" not in r.text:
            return f"{r.status_code}: {r.text[:200]}"
        return None

    def order(self, order_id: str):
        """The order, or None if Alpaca never received it."""
        try:
            return self.get(f"{PAPER_URL}/orders:by_client_order_id", dict(client_order_id=order_id))
        except ValueError as e:
            if str(e).startswith("404"):
                return None
            raise


# --- books ----------------------------------------------------------------------

def load_books(path: str = BOOKS) -> dict:
    books = {"started": None, "cash": BANKROLL, "shares": {}, "as_of": None, "last_run": None, "attempt": 0, "attempt_day": None,
             "spy_start": None, "pending": [], "fills": [], "fees": 0.0, "ids": {}, "prices": {}, "history": []}
    if os.path.exists(path):
        with open(path) as f:
            saved = json.load(f)
        if saved.pop("month", None):  # written when the trial still traded monthly
            saved.setdefault("last_run", saved["as_of"])
        books.update(saved)
    return books


def save_books(books: dict, path: str = BOOKS):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path + ".part", "w") as f:
        json.dump(books, f, indent=1)
    os.replace(path + ".part", path)


def record_fills(books: dict, broker) -> list:
    """Move finished orders from pending into the books. Returns those still working."""
    model, working = CostModel({"commission_plan": "ibkr_tiered"}), []
    for p in books["pending"]:
        o = broker.order(p["id"])
        if o is not None and o["status"] not in CLOSED:
            working.append(p)
            continue
        if o is None:
            books["last_run"] = None  # a crash or refusal: let the next run finish the job
        qty = float(o["filled_qty"] or 0) if o else 0.0
        if not qty:
            print(f"{p['side']} {p['symbol']}: nothing filled ({o['status'] if o else 'never reached Alpaca'})")
            continue
        price, sign = float(o["filled_avg_price"]), 1 if p["side"] == "buy" else -1
        fee = model.charge(0, 0.0, qty, price, passive=False)
        books["cash"] -= sign * qty * price + fee
        books["fees"] += fee
        books["prices"][p["symbol"]] = price
        left = books["shares"].get(p["symbol"], 0.0) + sign * qty
        if left > 1e-6:
            books["shares"][p["symbol"]] = round(left, 9)
            books["ids"][p["symbol"]] = o["asset_id"]
        else:
            forget(books, p["symbol"])
        books["fills"].append(dict(p, qty=qty, price=price, fee=round(fee, 4), at=o["filled_at"]))
    books["pending"] = working
    return working


def forget(books: dict, symbol: str):
    for table in ("shares", "ids", "prices"):
        books[table].pop(symbol, None)


def apply_splits(books: dict, broker, today: str):
    """Restate held shares for splits since the books were last updated."""
    since = books["as_of"]
    if books["shares"] and since and since < today:
        week_before = (date.fromisoformat(since) - timedelta(days=7)).isoformat()

        def last_close(adjustment):  # the week before, because `since` may be a weekend or holiday
            page = broker.get(daily.BARS_URL, dict(symbols=",".join(books["shares"]), timeframe="1Day",
                                                   start=week_before, end=since, adjustment=adjustment, feed="sip",
                                                   limit=10000))
            return {s: rows[-1]["c"] for s, rows in (page.get("bars") or {}).items()}

        raw, adjusted = last_close("raw"), last_close("split")
        for s in books["shares"]:
            factor = raw[s] / adjusted[s] if s in raw and s in adjusted else 1.0
            if abs(factor - 1) > 0.01:
                print(f"{s}: split, {books['shares'][s]} shares become {books['shares'][s] * factor:.4f}")
                books["shares"][s] = round(books["shares"][s] * factor, 9)
                if s in books["prices"]:
                    books["prices"][s] /= factor
    books["as_of"] = today


def match_account(books: dict, broker):
    """Follow ticker changes and buyouts, and refuse to go on if the share counts differ from the account's."""
    if not books["shares"]:
        return
    positions = broker.get(f"{PAPER_URL}/positions", {})
    by_symbol, by_id = {p["symbol"]: p for p in positions}, {p["asset_id"]: p for p in positions}
    for s in list(books["shares"]):
        position, asset = by_symbol.get(s), books["ids"].get(s)
        if position is None and asset in by_id:
            position = by_id[asset]
            print(f"{s} is now called {position['symbol']}")
            for table in ("shares", "ids", "prices"):
                if s in books[table]:
                    books[table][position["symbol"]] = books[table].pop(s)
            s = position["symbol"]
        if position is None:
            if broker.get(f"{PAPER_URL}/assets/{asset or s}", {})["status"] == "active" or s not in books["prices"]:
                raise Mismatch(f"the books hold {books['shares'][s]} {s}, the account holds none")
            print(f"{s} was bought out or delisted: closed at its last price, ${books['prices'][s]:,.2f}")
            books["cash"] += books["shares"][s] * books["prices"][s]
            forget(books, s)
            continue
        if abs(float(position["qty"]) - books["shares"][s]) > max(0.001, 0.001 * books["shares"][s]):
            raise Mismatch(f"the books hold {books['shares'][s]} {s}, the account holds {position['qty']}")
        books["ids"][s] = position["asset_id"]


# --- one day's trading ------------------------------------------------------------

def live_panel(broker, today: date):
    """The backtest's tables, from the last completed day back far enough for the rule. Listed stocks only."""
    assets = [a for a in broker.get(daily.ASSETS_URL, dict(status="active", asset_class="us_equity"))
              if a["exchange"] != "OTC" and a["tradable"] and not daily.FUND_NAME.search(a["name"] or "")]
    start, end = (today - timedelta(days=230)).isoformat(), (today - timedelta(days=1)).isoformat()
    symbols = sorted({a["symbol"] for a in assets} | {daily.BENCHMARK})
    rows = broker.many(symbols, "1Day", start, end, 100)
    history = {s: (np.array([r[0] for r in v], "datetime64[D]"), np.array([r[1:] for r in v], float))
               for s, v in rows.items()}
    days, spy = history[daily.BENCHMARK]
    names = {a["symbol"]: a["name"] for a in assets}
    names[daily.BENCHMARK] = "SPDR ETF"
    panel = daily.build_panel(history, names, pd.Series(spy[:, 3], index=pd.to_datetime(days)))
    return panel, {a["symbol"] for a in assets if not a["fractionable"]}


def pick(panel: dict, held) -> list:
    columns = list(panel["close"].columns)
    score = daily.momentum(panel).values[-1]
    keep = {columns.index(s) for s in held if s in columns}
    return [columns[j] for j in daily.choose(panel["rank"].values[-1], score, panel["close"].values[-1], keep,
                                             HOLDINGS, UNIVERSE, KEEP_WITHIN)]


def last_prices(broker, symbols) -> dict:
    page = broker.get(TRADES_URL, dict(symbols=",".join(sorted(symbols)), feed="iex"))
    return {s: t["p"] for s, t in page["trades"].items()}


def plan(books: dict, target: list, price: dict, whole_only=frozenset()) -> list:
    """Orders that bring the books to equal amounts of `target`, sells first. Small drifts are left alone."""
    value = books["cash"] + sum(q * price[s] for s, q in books["shares"].items())
    each, sells, buys = value / HOLDINGS, [], []
    for s in sorted(set(books["shares"]) | set(target)):
        have = books["shares"].get(s, 0.0)
        if s not in target:
            sells.append(dict(symbol=s, side="sell", qty=have))
            continue
        if have and abs(each - have * price[s]) < DRIFT * each:
            continue
        qty = each / price[s] - have
        qty = float(int(qty)) if s in whole_only else round(qty, 4)
        if qty:
            (buys if qty > 0 else sells).append(dict(symbol=s, side="buy" if qty > 0 else "sell", qty=abs(qty)))
    return sells + buys


def run(broker, books: dict, send: bool, path: str = BOOKS, now: datetime = None) -> list:
    """Bring the books up to date, then trade if today's trading hasn't been done."""
    now = now or datetime.now(EASTERN)
    today = now.date().isoformat()
    if send and not broker.get(f"{PAPER_URL}/clock", {})["is_open"]:
        print("The market is closed.")
        return []
    working = record_fills(books, broker)
    if send:
        save_books(books, path)
    if working:
        print(f"{len(working)} orders are still working; run again once they finish.")
        return []
    if books["last_run"] == today:
        print("Already traded today.")
        return []
    apply_splits(books, broker, today)
    match_account(books, broker)
    panel, whole_only = live_panel(broker, now.date())
    target = pick(panel, books["shares"])
    price = last_prices(broker, set(target) | set(books["shares"]) | {daily.BENCHMARK})
    unpriced = set(books["shares"]) - set(price)  # halted, perhaps: value it at the last known price, don't trade it
    price.update({s: books["prices"][s] for s in unpriced})
    target = [s for s in target if s in price]
    books["attempt"] = books["attempt"] + 1 if books["attempt_day"] == today else 1
    books["attempt_day"] = today
    # The same books give the same IDs, so a second copy of the trial can't trade twice.
    orders = [dict(o, id=f"trial-{today}-{books['attempt']}-{o['side']}-{o['symbol']}", expected=price[o["symbol"]])
              for o in plan(books, target, price, whole_only) if o["symbol"] not in unpriced]
    print(f"Chosen on the close of {panel['close'].index[-1].date()}: {len(orders)} orders")
    for o in orders:
        print(f"  {o['side']:4} {o['qty']:>10.4f} {o['symbol']:6} at about ${o['expected']:,.2f}")
    if not send:
        return orders
    if not books["started"]:
        books["started"], books["spy_start"] = today, price[daily.BENCHMARK]
    books["prices"].update({s: price[s] for s in books["shares"]})
    value = books["cash"] + sum(q * price[s] for s, q in books["shares"].items())
    books["history"] = [h for h in books["history"] if h[0] != today]
    books["history"].append([today, round(value, 2), price[daily.BENCHMARK]])
    # Saved before sending: after a crash the IDs say which orders exist, and none is sent twice.
    books["last_run"], books["pending"] = today, orders
    save_books(books, path)
    for o in orders:
        error = broker.market_order(o["symbol"], o["qty"], o["side"], o["id"])
        if error:
            print(f"  {o['symbol']} was refused: {error}")
    return orders


def status(broker, books: dict):
    """Print the result so far. Works on a copy, so it is safe while the service is running."""
    books = copy.deepcopy(books)
    if not books["started"]:
        print("The trial hasn't started.")
        return
    working = record_fills(books, broker)
    apply_splits(books, broker, datetime.now(EASTERN).date().isoformat())
    price = last_prices(broker, set(books["shares"]) | {daily.BENCHMARK})
    held = {s: q * price.get(s, books["prices"].get(s, 0.0)) for s, q in books["shares"].items()}
    for s in sorted(held, key=held.get, reverse=True):
        note = "" if s in price else "  (last known price)"
        print(f"  {s:6}{books['shares'][s]:>11.4f} shares  ${held[s]:>9,.2f}{note}")
    total = books["cash"] + sum(held.values())
    traded = sum(f["qty"] * f["price"] for f in books["fills"])
    slip = sum((f["price"] - f["expected"]) * f["qty"] * (1 if f["side"] == "buy" else -1) for f in books["fills"])
    print(f"Since {books['started']}: ${total:,.2f} from ${BANKROLL:,.0f} ({total / BANKROLL - 1:+.2%}), "
          f"SPY {price[daily.BENCHMARK] / books['spy_start'] - 1:+.2%} (both without dividends)")
    print(f"Cash ${books['cash']:,.2f}, {len(books['fills'])} fills, IBKR fees ${books['fees']:.2f} (estimated), "
          f"slippage {slip / traded * 1e4 if traded else 0:+.1f} bps, {len(working)} orders working")
    print(f"Last traded {books['last_run']}")


# --- running by itself --------------------------------------------------------------

def tick(broker, path: str, now: datetime = None) -> int:
    """One look at the clock, trading if it is time to. Returns the seconds to wait before the next."""
    now = now or datetime.now(EASTERN)
    books = load_books(path)
    if books["pending"]:
        if not record_fills(books, broker):
            print(f"All orders finished. Fees so far ${books['fees']:.2f}, {len(books['shares'])} stocks held.")
        save_books(books, path)
        if books["pending"]:
            return 60
    today = now.date().isoformat()
    due = (now.weekday() < 5 and now.time() >= START_AT and books["last_run"] != today
           and not (books["attempt_day"] == today and books["attempt"] >= MAX_ATTEMPTS))
    if due and broker.get(f"{PAPER_URL}/clock", {})["is_open"]:
        print(f"--- {now:%Y-%m-%d %H:%M} New York time")
        return 30 if run(broker, books, True, path, now) else 300
    return 300


def serve(broker, path: str):
    """Trade once every trading day, for as long as the process lives."""
    print(f"Paper trial running. It trades each trading day at {START_AT:%H:%M} New York time.")
    heartbeat = os.path.join(os.path.dirname(path) or ".", "paper_trial.alive")
    os.makedirs(os.path.dirname(heartbeat), exist_ok=True)
    while True:
        try:
            wait = tick(broker, path)
            with open(heartbeat, "w") as f:  # left to go stale on errors, which marks the container unhealthy
                f.write(datetime.now(EASTERN).isoformat())
        except Mismatch as e:
            print(f"NOT TRADING: {e}. Checking again in 30 minutes.")
            wait = 1800
        except Exception:
            traceback.print_exc()
            print("Trying again in 10 minutes.")
            wait = 600
        time.sleep(wait)


def keys(config: str):
    key, secret = os.getenv("MARKET_MAKER_API_KEY"), os.getenv("MARKET_MAKER_API_SECRET")
    if not (key and secret):
        if not os.path.exists(config):
            raise SystemExit(f"Set MARKET_MAKER_API_KEY and MARKET_MAKER_API_SECRET, or provide {config}.")
        with open(config) as f:
            api = json.load(f)["api"]
        key, secret = api["key"], api["secret"]
    return key, secret


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("serve", "preview", "run", "status"))
    parser.add_argument("--config", default="config.json")
    parser.add_argument("--books", default=BOOKS)
    args = parser.parse_args(argv)
    broker = Broker(*keys(args.config))
    if args.command == "serve":
        serve(broker, args.books)
    elif args.command == "status":
        status(broker, load_books(args.books))
    else:
        run(broker, load_books(args.books), send=args.command == "run", path=args.books)


if __name__ == "__main__":
    main()
