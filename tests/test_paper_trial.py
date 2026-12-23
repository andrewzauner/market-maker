from datetime import datetime

import pandas as pd
import pytest

from market_maker import daily, paper_trial as pt

NOW = datetime(2026, 12, 23, 13, 0, tzinfo=pt.EASTERN)


class FakeBroker:
    """Fills every order it receives in full, at $100."""

    def __init__(self, closes="2026-12-23T16:00:00-05:00", refuse=(), raw=100.0, split=100.0):
        self.closes, self.refuse, self.raw, self.split = closes, set(refuse), raw, split
        self.orders = {}

    def market_order(self, symbol, qty, side, order_id):
        if symbol in self.refuse:
            return "403: no"
        assert order_id not in self.orders
        self.orders[order_id] = dict(status="filled", filled_qty=str(qty), filled_avg_price="100", filled_at="now")

    def order(self, order_id):
        return self.orders.get(order_id)

    def get(self, url, params):
        if url.endswith("/clock"):
            return {"next_close": self.closes}
        close = self.raw if params["adjustment"] == "raw" else self.split
        return {"bars": {s: [{"c": close}] for s in params["symbols"].split(",")}}


@pytest.fixture
def books(tmp_path):
    return pt.load_books(str(tmp_path / "none.json"))


@pytest.fixture
def picks(monkeypatch):
    chosen = [f"S{i}" for i in range(pt.HOLDINGS)]
    panel = {"close": pd.DataFrame(index=pd.to_datetime(["2026-12-22"]))}
    monkeypatch.setattr(pt, "live_panel", lambda broker, today: (panel, set()))
    monkeypatch.setattr(pt, "pick", lambda panel, held: list(chosen))
    monkeypatch.setattr(pt, "last_prices", lambda broker, symbols: {s: 100.0 for s in symbols})
    return chosen


def go(broker, books, tmp_path, now=NOW, send=True):
    return pt.run(broker, books, send, str(tmp_path / "books.json"), now)


def test_only_ever_talks_to_the_paper_address():
    assert pt.PAPER_URL.startswith("https://paper-api.alpaca.markets")


def test_first_run_buys_equal_amounts_and_books_the_fills(books, picks, tmp_path):
    broker = FakeBroker()
    orders = go(broker, books, tmp_path)
    assert len(orders) == 20 and {o["qty"] for o in orders} == {5.0}
    assert pt.record_fills(books, broker) == []
    assert books["shares"] == {s: 5.0 for s in picks}
    assert books["fees"] == pytest.approx(20 * 0.35)
    assert books["cash"] == pytest.approx(-20 * 0.35)


def test_trades_once_a_month(books, picks, tmp_path):
    broker = FakeBroker()
    go(broker, books, tmp_path)
    assert go(broker, books, tmp_path) == []
    assert len(broker.orders) == 20
    picks[0] = "NEW"
    broker.closes = "2027-01-04T16:00:00-05:00"
    orders = go(broker, books, tmp_path, datetime(2027, 1, 4, 10, 0, tzinfo=pt.EASTERN))
    assert [(o["side"], o["symbol"]) for o in orders] == [("sell", "S0"), ("buy", "NEW")]


def test_preview_and_closed_market_send_nothing(books, picks, tmp_path):
    broker = FakeBroker()
    assert len(go(broker, books, tmp_path, send=False)) == 20
    broker.closes = "2026-12-24T13:00:00-05:00"  # after today's close
    assert go(broker, books, tmp_path) == []
    assert broker.orders == {} and not (tmp_path / "books.json").exists()


def test_order_that_never_arrived_is_retried_without_repeating_the_others(books, picks, tmp_path):
    broker = FakeBroker(refuse=["S3"])
    go(broker, books, tmp_path)
    broker.refuse = set()
    orders = go(broker, books, tmp_path, NOW.replace(minute=5))
    assert [o["symbol"] for o in orders] == ["S3"]
    pt.record_fills(books, broker)
    assert len(books["shares"]) == 20 and all(q == pytest.approx(5, abs=0.01) for q in books["shares"].values())


def test_waits_for_working_orders(books, picks, tmp_path):
    broker = FakeBroker()
    go(broker, books, tmp_path)
    next(iter(broker.orders.values()))["status"] = "new"
    assert len(pt.record_fills(books, broker)) == 1
    assert len(books["shares"]) == 19


def test_split_changes_the_share_count(books):
    books.update(shares={"A": 2.0}, as_of="2026-12-23")
    pt.apply_splits(books, FakeBroker(raw=100.0, split=10.0), "2027-01-04")
    assert books["shares"] == {"A": 20.0} and books["as_of"] == "2027-01-04"


def test_whole_shares_only_where_fractions_are_not_allowed(books):
    prices = {f"S{i}": 300.0 for i in range(20)}
    orders = {o["symbol"]: o["qty"] for o in pt.plan(books, list(prices), prices, {"S0"})}
    assert orders["S0"] == 1.0 and orders["S1"] == pytest.approx(1.6667)


def test_backtest_and_trial_share_the_picking_code():
    assert pt.daily.choose is daily.choose
