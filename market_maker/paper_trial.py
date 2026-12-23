"""Runs the 6-month momentum rule in an Alpaca paper account, to test it on days no backtest has seen.

    python -m market_maker.paper_trial preview   # what it would trade now; sends nothing
    python -m market_maker.paper_trial run       # once a month: record fills, then trade if this month is due
    python -m market_maker.paper_trial status    # result so far, after IBKR's fees, against SPY

The rule's settings are fixed below. Changing them mid-trial would make the
result meaningless. The trial keeps its own books in data/paper_trial.json, so
it can share an account, but don't also run the live bot on the same symbols.
It can only reach Alpaca's paper address, never a live account.
"""

import argparse
import json
import os
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from . import daily
from .costs import CostModel

PAPER_URL = "https://paper-api.alpaca.markets/v2"  # deliberately not configurable
BOOKS = os.path.join("data", "paper_trial.json")
BANKROLL, HOLDINGS, UNIVERSE, KEEP_WITHIN, DRIFT = 10_000.0, 20, 500, 2.0, 0.25
CLOSED = ("filled", "canceled", "expired", "rejected", "done_for_day")
EASTERN = ZoneInfo("America/New_York")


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


def load_books(path: str = BOOKS) -> dict:
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return {"started": None, "cash": BANKROLL, "shares": {}, "as_of": None, "month": None, "spy_start": None,
            "pending": [], "fills": [], "fees": 0.0}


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
        qty = float(o["filled_qty"] or 0) if o else 0.0
        if o is None:
            books["month"] = None  # a crash or refusal: let the next run finish the job
        if not qty:
            print(f"{p['side']} {p['symbol']}: nothing filled ({o['status'] if o else 'never reached Alpaca'})")
            continue
        price, sign = float(o["filled_avg_price"]), 1 if p["side"] == "buy" else -1
        fee = model.charge(0, 0.0, qty, price, passive=False)
        books["cash"] -= sign * qty * price + fee
        books["fees"] += fee
        left = books["shares"].get(p["symbol"], 0.0) + sign * qty
        if left > 1e-6:
            books["shares"][p["symbol"]] = round(left, 9)
        else:
            books["shares"].pop(p["symbol"], None)
        books["fills"].append(dict(p, qty=qty, price=price, fee=round(fee, 4), at=o["filled_at"]))
    books["pending"] = working
    return working


def apply_splits(books: dict, broker, today: str):
    """Restate held shares for splits since the books were last updated."""
    since = books["as_of"]
    if books["shares"] and since and since < today:
        week_before = (date.fromisoformat(since) - timedelta(days=7)).isoformat()

        def last_close(adjustment):  # the week before, because `since` may be a weekend or holiday
            page = broker.get(daily.BARS_URL, dict(symbols=",".join(books["shares"]), timeframe="1Day",
                                                   start=week_before, end=since, adjustment=adjustment, feed="sip", limit=10000))
            return {s: rows[-1]["c"] for s, rows in (page.get("bars") or {}).items()}

        raw, adjusted = last_close("raw"), last_close("split")
        for s in books["shares"]:
            factor = raw[s] / adjusted[s] if s in raw and s in adjusted else 1.0
            if abs(factor - 1) > 0.01:
                print(f"{s}: split, {books['shares'][s]} shares become {books['shares'][s] * factor:.4f}")
                books["shares"][s] = round(books["shares"][s] * factor, 9)
    books["as_of"] = today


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
    if not symbols:
        return {}
    page = broker.get("https://data.alpaca.markets/v2/stocks/trades/latest",
                      dict(symbols=",".join(sorted(symbols)), feed="iex"))
    return {s: t["p"] for s, t in page["trades"].items()}


def run(broker, books: dict, send: bool, path: str = BOOKS, now: datetime = None) -> list:
    now = now or datetime.now(EASTERN)
    today = now.date().isoformat()
    if send and not broker.get(f"{PAPER_URL}/clock", {})["next_close"].startswith(today):
        print("The market is closed for today. Run this on a trading day before 16:00 New York time.")
        return []
    working = record_fills(books, broker)
    if send:
        save_books(books, path)
    if working:
        print(f"{len(working)} orders are still working; run again once they finish.")
        return []
    if books["month"] == today[:7]:
        print(f"Already traded for {today[:7]}. Next review: first trading day of next month.")
        return []
    apply_splits(books, broker, today)
    panel, whole_only = live_panel(broker, now.date())
    target = pick(panel, books["shares"])
    price = last_prices(broker, set(target) | set(books["shares"]) | {daily.BENCHMARK})
    missing = (set(target) | set(books["shares"])) - set(price)
    if missing:
        raise RuntimeError(f"no price for {', '.join(sorted(missing))}; nothing was sent")
    orders = [dict(o, id=f"trial-{now:%Y%m%d%H%M%S}-{o['side']}-{o['symbol']}", expected=price[o["symbol"]])
              for o in plan(books, target, price, whole_only)]
    print(f"Chosen on the close of {panel['close'].index[-1].date()}")
    for o in orders:
        print(f"  {o['side']:4} {o['qty']:>10.4f} {o['symbol']:6} at about ${o['expected']:,.2f}")
    if not send:
        return orders
    # Saved before sending: after a crash the IDs say which orders exist, and none is sent twice.
    if not books["started"]:
        books["started"], books["spy_start"] = today, price[daily.BENCHMARK]
    books["month"], books["pending"] = today[:7], orders
    save_books(books, path)
    for o in orders:
        error = broker.market_order(o["symbol"], o["qty"], o["side"], o["id"])
        if error:
            print(f"  {o['symbol']} was refused: {error}")
    return orders


def status(broker, books: dict):
    if not books["started"]:
        print("The trial hasn't started.")
        return
    working = record_fills(books, broker)
    apply_splits(books, broker, datetime.now(EASTERN).date().isoformat())
    price = last_prices(broker, set(books["shares"]) | {daily.BENCHMARK})
    held = {s: q * price[s] for s, q in books["shares"].items() if s in price}
    for s in sorted(held, key=held.get, reverse=True):
        print(f"  {s:6}{books['shares'][s]:>11.4f} shares  ${held[s]:>9,.2f}")
    for s in set(books["shares"]) - set(held):
        print(f"  {s}: no price, left out of the total")
    total = books["cash"] + sum(held.values())
    traded = sum(f["qty"] * f["price"] for f in books["fills"])
    slip = sum((f["price"] - f["expected"]) * f["qty"] * (1 if f["side"] == "buy" else -1) for f in books["fills"])
    print(f"Since {books['started']}: ${total:,.2f} from ${BANKROLL:,.0f} ({total / BANKROLL - 1:+.2%}), "
          f"SPY {price[daily.BENCHMARK] / books['spy_start'] - 1:+.2%} (both without dividends)")
    print(f"Cash ${books['cash']:,.2f}, {len(books['fills'])} fills, IBKR fees ${books['fees']:.2f} (estimated), "
          f"slippage {slip / traded * 1e4 if traded else 0:+.1f} bps, {len(working)} orders working")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("preview", "run", "status"))
    parser.add_argument("--config", default="config.json")
    parser.add_argument("--books", default=BOOKS)
    args = parser.parse_args(argv)
    with open(args.config) as f:
        api = json.load(f)["api"]
    broker, books = Broker(api["key"], api["secret"]), load_books(args.books)
    if args.command == "status":
        status(broker, books)
        save_books(books, args.books) if books["started"] else None
    else:
        run(broker, books, send=args.command == "run", path=args.books)


if __name__ == "__main__":
    main()
