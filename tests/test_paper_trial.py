from datetime import datetime

import pandas as pd
import pytest

from market_maker import daily, paper_trial as pt

NOW = datetime(2026, 12, 23, 13, 0, tzinfo=pt.EASTERN)


class FakeBroker:
    """Fills every order it receives in full, at $100."""

    def __init__(self, is_open=True, refuse=(), raw=100.0, split=100.0):
        self.is_open, self.refuse, self.raw, self.split = is_open, set(refuse), raw, split
        self.orders, self.positions, self.inactive = {}, {}, set()

    def market_order(self, symbol, qty, side, order_id):
        if symbol in self.refuse:
            return "403: no"
        assert order_id not in self.orders
        self.orders[order_id] = dict(status="filled", filled_qty=str(qty), filled_avg_price="100", filled_at="now",
                                     asset_id=f"id-{symbol}")
        self.positions[symbol] = self.positions.get(symbol, 0) + (qty if side == "buy" else -qty)

    def order(self, order_id):
        return self.orders.get(order_id)

    def get(self, url, params):
        if url.endswith("/clock"):
            return {"is_open": self.is_open}
        if url.endswith("/positions"):
            return [dict(symbol=s, qty=str(q), asset_id=f"id-{s}") for s, q in self.positions.items() if q]
        if "/assets/" in url:
            return {"status": "inactive" if url.rsplit("/", 1)[1] in self.inactive else "active"}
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


def test_trades_once_a_day(books, picks, tmp_path):
    broker = FakeBroker()
    go(broker, books, tmp_path)
    assert go(broker, books, tmp_path) == []
    assert len(broker.orders) == 20
    picks[0] = "NEW"
    orders = go(broker, books, tmp_path, NOW.replace(day=24))
    assert [(o["side"], o["symbol"]) for o in orders] == [("sell", "S0"), ("buy", "NEW")]
    assert [h[0] for h in books["history"]] == ["2026-12-23", "2026-12-24"]


def test_preview_and_closed_market_send_nothing(books, picks, tmp_path):
    broker = FakeBroker()
    assert len(go(broker, books, tmp_path, send=False)) == 20
    broker.is_open = False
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


def test_books_from_the_monthly_version_still_load(tmp_path):
    path = tmp_path / "books.json"
    path.write_text('{"started": "2026-12-23", "month": "2026-12", "as_of": "2026-12-23", "shares": {"A": 1.0}}')
    books = pt.load_books(str(path))
    assert books["last_run"] == "2026-12-23" and "month" not in books and books["ids"] == {}


@pytest.fixture
def holding(books):
    books.update(shares={"A": 5.0}, ids={"A": "id-A"}, prices={"A": 90.0}, cash=100.0)
    return books


def test_buyout_is_closed_at_the_last_price(holding):
    broker = FakeBroker()
    broker.inactive = {"id-A"}
    pt.match_account(holding, broker)
    assert holding["shares"] == {} and holding["cash"] == 100 + 5 * 90


def test_ticker_change_is_followed(holding):
    broker = FakeBroker()
    broker.get = lambda url, params: [dict(symbol="B", qty="5", asset_id="id-A")]
    pt.match_account(holding, broker)
    assert holding["shares"] == {"B": 5.0} and holding["ids"] == {"B": "id-A"} and holding["cash"] == 100


@pytest.mark.parametrize("in_account", [{}, {"A": 4.0}, {"A": 10.0}])
def test_stops_when_the_account_disagrees(holding, in_account):
    broker = FakeBroker()
    broker.positions = in_account
    with pytest.raises(pt.Mismatch):
        pt.match_account(holding, broker)
    assert holding["shares"] == {"A": 5.0}


def test_halted_holding_is_kept_not_sold(books, picks, tmp_path, monkeypatch):
    broker = FakeBroker()
    go(broker, books, tmp_path)
    picks[0] = "NEW"
    monkeypatch.setattr(pt, "last_prices", lambda broker, symbols: {s: 100.0 for s in symbols if s != "S0"})
    orders = go(broker, books, tmp_path, NOW.replace(day=24))
    assert [o["symbol"] for o in orders] == ["NEW"] and books["shares"]["S0"] == 5.0


def test_service_waits_for_the_open_then_trades_once(picks, tmp_path):
    broker, path = FakeBroker(), str(tmp_path / "books.json")
    pt.tick(broker, path, NOW.replace(hour=9, minute=31))
    assert broker.orders == {}
    pt.tick(broker, path, NOW.replace(hour=9, minute=36))
    assert len(broker.orders) == 20
    for minute in (37, 42, 47):
        pt.tick(broker, path, NOW.replace(hour=9, minute=minute))
    assert len(broker.orders) == 20 and len(pt.load_books(path)["shares"]) == 20


def test_service_gives_up_on_a_refused_order_after_three_tries(picks, tmp_path, monkeypatch):
    broker, path, sent = FakeBroker(refuse=["S3"]), str(tmp_path / "books.json"), []
    send = broker.market_order
    monkeypatch.setattr(broker, "market_order", lambda s, *a: (sent.append(s), send(s, *a))[1])
    for minute in range(10):
        pt.tick(broker, path, NOW.replace(minute=minute))
    assert sent.count("S3") == pt.MAX_ATTEMPTS and len(sent) == 19 + pt.MAX_ATTEMPTS


def test_status_changes_nothing(books, picks, tmp_path, capsys):
    broker = FakeBroker()
    go(broker, books, tmp_path)
    before = (tmp_path / "books.json").read_text()
    pt.status(broker, books)
    assert "$9,993.00" in capsys.readouterr().out
    assert books["pending"] and (tmp_path / "books.json").read_text() == before


def test_keys_come_from_the_environment_first(monkeypatch):
    monkeypatch.setenv("MARKET_MAKER_API_KEY", "k")
    monkeypatch.setenv("MARKET_MAKER_API_SECRET", "s")
    assert pt.keys("missing.json") == ("k", "s")
