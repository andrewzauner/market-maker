"""Passive fills from trade prints: the simulator's queue-position model and the trades file."""

from market_maker.backtest import TradeEvent, load_events, load_trades_csv
from market_maker.order_manager import SimulatedTradingClient


class _StubMarketData:
    def __init__(self, quotes=None):
        self.quotes = dict(quotes or {})

    def get_market_data(self, symbol):
        return self.quotes.get(symbol)


def _quote(bid, ask, bid_size=300, ask_size=300):
    return {"bid": bid, "ask": ask, "bid_size": bid_size, "ask_size": ask_size}


async def _client_with_order(side, price, quote, qty=100):
    client = SimulatedTradingClient(market_data=_StubMarketData({"AAPL": quote}), fill_delay=None)
    order = await client.submit_order({"symbol": "AAPL", "qty": qty, "side": side, "type": "limit",
                                       "limit_price": price, "time_in_force": "day"})
    return client, order


async def test_order_joining_the_bid_waits_behind_the_displayed_size():
    client, order = await _client_with_order("buy", 100.00, _quote(100.00, 100.02, bid_size=300))

    await client.on_trade("AAPL", 100.00, 200)  # 300 ahead -> 100 ahead
    assert order.filled_qty == 0
    await client.on_trade("AAPL", 100.00, 150)  # last 100 ahead, then 50 for us
    assert order.filled_qty == 50
    assert order.filled_avg_price == 100.00
    assert order.status == "partially_filled"


async def test_order_improving_the_price_fills_on_the_first_trade_there():
    client, order = await _client_with_order("sell", 100.01, _quote(99.99, 100.02))

    await client.on_trade("AAPL", 100.01, 100)
    assert order.filled_qty == 100
    assert order.status == "filled"


async def test_cancels_ahead_shrink_the_queue():
    client, order = await _client_with_order("buy", 100.00, _quote(100.00, 100.02, bid_size=500))

    await client.on_quote("AAPL", _quote(100.00, 100.02, bid_size=100))  # 400 canceled ahead of us
    await client.on_trade("AAPL", 100.00, 150)
    assert order.filled_qty == 50


async def test_trades_away_from_the_limit_do_not_fill():
    client, order = await _client_with_order("buy", 99.99, _quote(100.00, 100.02))

    await client.on_trade("AAPL", 100.00, 1000)  # at a better bid than ours
    await client.on_trade("AAPL", 99.99, 1000)   # at our price, but we are behind an unknown queue
    assert order.filled_qty == 0


async def test_trade_through_the_limit_fills_at_the_limit():
    client, order = await _client_with_order("buy", 100.00, _quote(100.00, 100.02, bid_size=300))

    await client.on_trade("AAPL", 99.98, 40)
    assert order.filled_qty == 40
    assert order.filled_avg_price == 100.00


async def test_canceled_and_filled_orders_ignore_trades():
    client, order = await _client_with_order("sell", 100.01, _quote(99.99, 100.02), qty=10)
    await client.on_trade("AAPL", 100.01, 10)
    assert order.status == "filled"
    await client.on_trade("AAPL", 100.01, 10)
    assert order.filled_qty == 10

    _, other = await _client_with_order("sell", 100.01, _quote(99.99, 100.02))
    await client.cancel_order(other.id)
    await client.on_trade("AAPL", 100.01, 10)
    assert other.filled_qty == 0


def test_load_trades_drops_off_exchange_and_non_book_prints(tmp_path):
    path = tmp_path / "q.trades.csv"
    path.write_text(
        "timestamp,symbol,price,size,exchange,conditions\n"
        "2026-12-01T14:30:00.000002Z,AAPL,100.00,100,V,@ F\n"
        "2026-12-01T14:30:00.000001Z,AAPL,100.01,100,Q,@ I\n"
        "2026-12-01T14:30:00.000003Z,AAPL,99.50,5000,D,@\n"       # TRF (off-exchange)
        "2026-12-01T14:30:00.000004Z,AAPL,99.70,800,K,@ 4 W\n"    # average/derivative price
    )
    trades = load_trades_csv(str(path))
    assert [(t.price, t.size) for t in trades] == [(100.01, 100), (100.00, 100)]


def test_load_events_merges_quotes_and_trades_in_time_order(tmp_path):
    (tmp_path / "q.csv").write_text(
        "timestamp,symbol,bid,ask,bid_size,ask_size\n"
        "1.0,AAPL,100.00,100.02,100,100\n"
        "3.0,AAPL,100.00,100.02,100,100\n"
    )
    (tmp_path / "q.trades.csv").write_text(
        "timestamp,symbol,price,size,exchange,conditions\n"
        "2.0,AAPL,100.01,10,V,@\n"
        "3.0,AAPL,100.01,10,V,@\n"
    )
    events = load_events(str(tmp_path / "q.csv"))
    assert [(e.timestamp, type(e).__name__) for e in events] == [
        (1.0, "QuoteEvent"), (2.0, "TradeEvent"), (3.0, "QuoteEvent"), (3.0, "TradeEvent")]
    assert isinstance(events[1], TradeEvent)


async def test_an_order_can_still_fill_until_its_cancel_arrives():
    now = [0.0]
    quote = {"bid": 100.0, "ask": 100.1, "bid_size": 0, "ask_size": 100}
    client = SimulatedTradingClient(market_data=_StubMarketData({"AAPL": quote}), fill_delay=0.2, clock=lambda: now[0])
    order = await client.submit_order({"symbol": "AAPL", "qty": 10, "side": "buy", "type": "limit",
                                       "limit_price": 100.0, "time_in_force": "day"})
    now[0] = 1.0
    await client.on_quote("AAPL", dict(quote))
    await client.cancel_order(order.id)
    assert order.status == "pending_cancel"

    now[0] = 1.1
    await client.on_trade("AAPL", 99.99, 4)
    assert (order.filled_qty, order.status) == (4, "pending_cancel")

    now[0] = 1.3
    await client.on_trade("AAPL", 99.99, 100)
    assert (order.filled_qty, order.status) == (4, "canceled")
