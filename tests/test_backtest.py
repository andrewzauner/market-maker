import csv
import json
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from market_maker import backtest
from market_maker.backtest import (
    BacktestResult,
    EquityPoint,
    QuoteEvent,
    ReplayClock,
    load_quotes_csv,
    run_backtest,
)
from market_maker.config_manager import ConfigManager
from market_maker.download_quotes import fetch_quotes, quotes_to_rows

T0 = 1_765_000_000.0


@pytest.fixture
def config(tmp_path):
    path = tmp_path / "config.json"
    path.write_text(json.dumps({
        "market_making": {
            "allow_short": True,
            "spread_factor": 0.2,
            "order_size": 2,
            "order_refresh_seconds": 1,
            "min_spread_bps": 5,
            "max_quote_age_seconds": 15,
        },
    }))
    return ConfigManager(config_file=str(path))


def q(dt, bid, ask, symbol="AAPL", size=100):
    return QuoteEvent(T0 + dt, symbol, bid, ask, size, size)


def test_load_quotes_csv_parses_iso_and_epoch_and_sorts(tmp_path):
    path = tmp_path / "quotes.csv"
    path.write_text(
        "timestamp,symbol,bid,ask,bid_size,ask_size\n"
        "2026-12-01T14:30:01.500000000Z,MSFT,400.10,400.20,1,2\n"
        f"{datetime(2026, 12, 1, 14, 30, tzinfo=timezone.utc).timestamp()},AAPL,190.00,190.02,3,4\n"
    )

    quotes = load_quotes_csv(str(path))

    assert [x.symbol for x in quotes] == ["AAPL", "MSFT"]
    assert quotes[1].timestamp - quotes[0].timestamp == pytest.approx(1.5)
    assert quotes[0].bid_size == 3 and quotes[0].ask_size == 4


def test_load_quotes_csv_reports_bad_rows(tmp_path):
    path = tmp_path / "quotes.csv"
    path.write_text("timestamp,symbol,bid,ask\n2026-12-01T14:30:00Z,AAPL,oops,1\n")

    with pytest.raises(ValueError, match=":2:"):
        load_quotes_csv(str(path))


def test_replay_clock_never_goes_backwards():
    clock = ReplayClock(10.0)
    clock.advance_to(12.0)
    assert clock() == 12.0
    with pytest.raises(ValueError):
        clock.advance_to(11.0)


async def test_round_trip_through_the_real_strategy(config):
    # mid 100, quoted spread 0.10 -> strategy quotes buy 99.95 / sell 100.05.
    quotes = [
        q(0.0, 99.95, 100.05),
        q(0.5, 100.06, 100.16),  # bid lifts through our 100.05 offer -> sell 2
        # (the 1s status poll at +1.0s applies the sell to the position)
        q(1.5, 99.84, 99.94),    # ask drops through our 99.95 bid -> buy 2, then requote
    ]

    result = await run_backtest(quotes, config)

    assert [(f.symbol, f.quantity, f.price) for f in result.fills] == [
        ("AAPL", -2, pytest.approx(100.05)),
        ("AAPL", 2, pytest.approx(99.95)),
    ]
    assert result.realized_pnl == pytest.approx(2 * 0.10)
    assert result.final_positions == {}
    assert result.unrealized_pnl == 0.0
    assert result.orders_placed == 4  # initial pair + the requote at +1.5s
    assert result.shares_traded == 4
    assert result.per_symbol["AAPL"] == {"fills": 2, "bought": 2, "sold": 2}
    # Fills are stamped in replay time, when the bot learns of them (its 1s
    # status poll, or the cancel before a requote), as it would live.
    assert result.fills[0].timestamp == pytest.approx(T0 + 1.0)
    assert result.fills[1].timestamp == pytest.approx(T0 + 1.5)
    # Both fills came from the market running through our quotes: each is 6c
    # worse than the mid when it happened. Only the sell (at +0.5s) has a
    # quote 1s later; it was still marked at that 100.11 mid.
    assert result.markouts["fill"] == pytest.approx(-0.06)
    assert result.markouts["1s"] == pytest.approx(-0.06)
    assert "5s" not in result.markouts
    assert "Markout/share" in result.summary()


async def test_fees_reduce_realized_pnl(config):
    quotes = [q(0.0, 99.95, 100.05), q(0.5, 100.06, 100.16), q(0.8, 99.84, 99.94)]

    result = await run_backtest(quotes, config, fee_per_share=0.01)

    assert result.total_fees == pytest.approx(4 * 0.01)
    assert result.realized_pnl == pytest.approx(0.20 - 0.04)


async def test_latency_is_measured_in_replay_time(config):
    # With 1s of order-entry latency, the crossing quotes at +0.5s/+0.8s
    # arrive before the orders are live, so nothing fills.
    quotes = [q(0.0, 99.95, 100.05), q(0.5, 100.06, 100.16), q(0.8, 99.84, 99.94)]

    result = await run_backtest(quotes, config, fill_delay=1.0)

    assert result.fills == []


async def test_spy_feeds_bias_but_is_not_traded_by_default(config):
    quotes = [q(0.0, 99.95, 100.05), q(0.1, 600.0, 600.02, symbol="SPY")]

    result = await run_backtest(quotes, config)

    assert result.symbols == ["AAPL"]


async def test_stale_quotes_cancel_orders_during_replay(config):
    # AAPL quotes stop for 30s (only SPY keeps ticking): its orders must be
    # pulled by the stale-quote guard instead of resting at the old price.
    quotes = [q(0.0, 99.95, 100.05)] + [q(t, 600.0, 600.02, symbol="SPY") for t in range(1, 31)]
    quotes.append(q(31.0, 101.00, 101.10))  # would have crossed the stale 100.05 offer

    result = await run_backtest(quotes, config)

    assert result.fills == []


async def test_long_gaps_do_not_tick_through_every_second(config, monkeypatch):
    calls = []
    real = backtest.run_risk_checks

    async def counting(*args, **kwargs):
        calls.append(1)
        return await real(*args, **kwargs)

    monkeypatch.setattr(backtest, "run_risk_checks", counting)
    quotes = [q(0.0, 99.95, 100.05), q(17 * 3600.0, 99.95, 100.05)]  # overnight gap

    await run_backtest(quotes, config)

    assert len(calls) < 200


def test_max_drawdown_and_exposure():
    result = BacktestResult(
        symbols=["AAPL"], start=T0, end=T0 + 3, quote_count=0, orders_placed=0, fills=[],
        equity=[
            EquityPoint(T0, 0.0, 5.0, 100.0),
            EquityPoint(T0 + 1, 2.0, 8.0, 300.0),   # peak total 10
            EquityPoint(T0 + 2, 2.0, -1.0, 200.0),  # trough total 1 -> drawdown 9
            EquityPoint(T0 + 3, 6.0, 0.0, 0.0),
        ],
        final_positions={}, realized_pnl=6.0, unrealized_pnl=0.0, total_fees=0.0,
    )

    assert result.max_drawdown == pytest.approx(9.0)
    assert result.peak_gross_exposure == pytest.approx(300.0)
    assert "Total P&L:         $6.00" in result.summary()


def test_cli_writes_summary_and_csvs(tmp_path, config, capsys):
    quotes_path = tmp_path / "quotes.csv"
    with open(quotes_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["timestamp", "symbol", "bid", "ask", "bid_size", "ask_size"])
        for event in [q(0.0, 99.95, 100.05), q(0.5, 100.06, 100.16), q(2.0, 99.84, 99.94)]:
            writer.writerow([event.timestamp, event.symbol, event.bid, event.ask, 100, 100])
    equity_path, fills_path = tmp_path / "equity.csv", tmp_path / "fills.csv"

    backtest.main(["--quotes", str(quotes_path), "--config", config.config_file,
                   "--equity-csv", str(equity_path), "--fills-csv", str(fills_path)])

    out = capsys.readouterr().out
    assert "=== Backtest summary ===" in out
    assert "AAPL" in out
    assert equity_path.read_text().startswith("timestamp,realized_pnl")
    assert len(fills_path.read_text().strip().splitlines()) >= 2  # header + fills


# --- download_quotes --------------------------------------------------------

def _alpaca_quote(symbol, ts, bid, ask):
    return SimpleNamespace(symbol=symbol, timestamp=ts, bid_price=bid, ask_price=ask,
                           bid_size=1.0, ask_size=2.0)


def test_quotes_to_rows_round_trips_through_the_loader(tmp_path):
    from market_maker.download_quotes import write_rows

    t = datetime(2026, 12, 1, 14, 30, tzinfo=timezone.utc)
    rows = quotes_to_rows([
        _alpaca_quote("MSFT", t.replace(second=2), 400.1, 400.2),
        _alpaca_quote("AAPL", t, 190.0, 190.02),
    ])
    path = tmp_path / "quotes.csv"
    write_rows(rows, str(path))

    quotes = load_quotes_csv(str(path))

    assert [(x.symbol, x.bid, x.ask, x.bid_size, x.ask_size) for x in quotes] == [
        ("AAPL", 190.0, 190.02, 1, 2),
        ("MSFT", 400.1, 400.2, 1, 2),
    ]
    assert quotes[0].timestamp == pytest.approx(t.timestamp())


def test_fetch_quotes_builds_request_and_flattens_symbols():
    from alpaca.data.enums import DataFeed

    t = datetime(2026, 12, 1, 14, 30, tzinfo=timezone.utc)

    class _FakeClient:
        def get_stock_quotes(self, request):
            self.request = request
            return SimpleNamespace(data={
                "AAPL": [_alpaca_quote("AAPL", t, 1, 2)],
                "SPY": [_alpaca_quote("SPY", t, 3, 4)],
            })

    client = _FakeClient()
    quotes = fetch_quotes({}, ["AAPL", "SPY"], t, t.replace(hour=15), client=client)

    assert [x.symbol for x in quotes] == ["AAPL", "SPY"]
    assert client.request.symbol_or_symbols == ["AAPL", "SPY"]
    assert client.request.feed == DataFeed.SIP


def test_download_to_csv_writes_chunks_in_order_and_falls_back_to_iex(tmp_path):
    from datetime import timedelta

    from alpaca.data.enums import DataFeed
    from market_maker.download_quotes import download_to_csv

    t = datetime(2026, 12, 1, 14, 30, tzinfo=timezone.utc)

    class _FakeClient:
        def __init__(self):
            self.requests = []

        def get_stock_quotes(self, request):
            if request.feed == DataFeed.SIP:
                raise RuntimeError("subscription does not permit querying recent SIP data")
            self.requests.append(request)
            mid = request.start + (request.end - request.start) / 2
            return SimpleNamespace(data={"AAPL": [_alpaca_quote("AAPL", mid, 1.0, 1.01)]})

        def get_stock_trades(self, request):
            assert request.feed == DataFeed.IEX
            mid = request.start + (request.end - request.start) / 2
            return SimpleNamespace(data={"AAPL": [SimpleNamespace(
                symbol="AAPL", timestamp=mid.replace(tzinfo=timezone.utc), price=1.0, size=100,
                exchange="V", conditions=["@"])]})

    client = _FakeClient()
    path = tmp_path / "quotes.csv"

    rows, feed = download_to_csv({}, ["AAPL"], t, t + timedelta(minutes=12), str(path),
                                 chunk=timedelta(minutes=5), client=client)

    assert feed == "iex"
    assert rows == 3  # 0-5, 5-10, 10-12 minutes
    from market_maker.download_quotes import NO_LIMIT
    assert all(r.limit == NO_LIMIT for r in client.requests)  # 10,000-row pages, not the 1,000 default
    t = t.replace(tzinfo=None)  # alpaca-py stores request times as naive UTC
    assert [(r.start, r.end) for r in client.requests] == [
        (t, t + timedelta(minutes=5)),
        (t + timedelta(minutes=5), t + timedelta(minutes=10)),
        (t + timedelta(minutes=10), t + timedelta(minutes=12)),
    ]
    quotes = load_quotes_csv(str(path))
    assert [q.timestamp for q in quotes] == sorted(q.timestamp for q in quotes)

    from market_maker.backtest import TradeEvent, load_events
    assert (tmp_path / "quotes.trades.csv").exists()
    events = load_events(str(path))
    assert sum(isinstance(e, TradeEvent) for e in events) == 3
    assert [e.timestamp for e in events] == sorted(e.timestamp for e in events)
    assert len(load_events(str(path), use_trades=False)) == 3


async def test_trade_prints_fill_orders_resting_at_the_touch(config):
    from market_maker.backtest import TradeEvent

    # Strategy joins the 99.95 / 100.05 market, behind 100 shares on each side.
    events = [
        q(0.0, 99.95, 100.05),
        TradeEvent(T0 + 0.2, "AAPL", 100.05, 60),   # 60 of the 100 ahead of our offer
        TradeEvent(T0 + 0.3, "AAPL", 100.05, 60),   # last 40 ahead, then 2 for us
        q(1.5, 99.95, 100.05),
    ]

    result = await run_backtest(events, config)

    assert [(f.quantity, f.price) for f in result.fills] == [(-2, pytest.approx(100.05))]
    assert result.trade_count == 2
    assert result.markouts["fill"] == pytest.approx(0.05)  # half the spread, captured
    assert result.markouts["1s"] == pytest.approx(0.05)


async def test_strategy_can_decide_from_a_view_feed_while_fills_use_the_market():
    from market_maker.backtest import ViewQuoteEvent

    config = ConfigManager.from_dict({
        "market_making": {"allow_short": True, "spread_factor": 0.0, "min_spread_bps": 0, "order_size": 1,
                          "order_refresh_seconds": 1000},
        "risk_parameters": {"max_position_per_symbol": 1000, "max_inventory_skew": 1},
    })
    t0 = 1_800_000_000.0
    events = [
        QuoteEvent(t0, "X", 99.90, 99.92, 100, 100),          # the whole market (SIP)
        ViewQuoteEvent(t0 + 0.1, "X", 100.00, 100.10, 1, 1),  # stale IEX book, bid above the real ask
        QuoteEvent(t0 + 5, "X", 99.90, 99.92, 100, 100),
    ]
    result = await run_backtest(events, config, symbols=["X"])

    # Quoting the IEX bid of 100.00 was marketable against the real 99.92 ask:
    # it filled at once, at the market's price, as it would have live.
    assert [(f.quantity, f.price) for f in result.fills] == [(1, 99.92)]
    # Marked against the real book (mid 99.91), not the IEX one.
    assert result.unrealized_pnl == pytest.approx(99.91 - 99.92)
    assert result.quote_count == 2


def test_load_events_merges_a_view_file(tmp_path):
    from market_maker.backtest import ViewQuoteEvent, load_events

    sip, iex = tmp_path / "X.csv", tmp_path / "X.iex.csv"
    sip.write_text("timestamp,symbol,bid,ask,bid_size,ask_size\n1,X,1,1.01,1,1\n3,X,1,1.01,1,1\n")
    iex.write_text("timestamp,symbol,bid,ask,bid_size,ask_size\n2,X,0.99,1.02,1,1\n")
    events = load_events(str(sip), view_path=str(iex))
    assert [(e.timestamp, type(e).__name__) for e in events] == [
        (1.0, "QuoteEvent"), (2.0, "ViewQuoteEvent"), (3.0, "QuoteEvent")]
    assert isinstance(events[1], ViewQuoteEvent)
