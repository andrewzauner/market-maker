"""The strategy must only send orders Alpaca accepts.

The rules below were observed on a paper account: with no position it takes a
buy or a short sale but not both at once, and with one it rejects any order
larger than the position on the closing side. It also rejects an order priced
to trade against our own resting one, as a potential wash trade.
"""

import pytest

from market_maker.config_manager import ConfigManager
from market_maker.order_manager import OrderManager, SimulatedTradingClient
from market_maker.position_manager import PositionManager
from market_maker.risk_manager import RiskManager
from market_maker.strategy import MarketMakingStrategy


class _Market:
    def __init__(self):
        self.quotes = {}
        self.callbacks = []

    def register_callback(self, callback):
        self.callbacks.append(callback)

    def get_market_data(self, symbol):
        return self.quotes.get(symbol)

    def get_current_price(self, symbol):
        q = self.quotes.get(symbol)
        return (q["bid"] + q["ask"]) / 2 if q else None

    async def quote(self, symbol, bid, ask):
        self.quotes[symbol] = {"bid": bid, "ask": ask, "bid_size": 100, "ask_size": 100}
        for callback in self.callbacks:
            await callback(symbol, self.quotes[symbol])


class _AlpacaRules(SimulatedTradingClient):
    def __init__(self, market, positions):
        super().__init__(market_data=market, fill_delay=None)
        self.positions, self.rejected, self.refuse = positions, [], set()

    async def submit_order(self, r):
        symbol, side, qty = r["symbol"], r["side"], r["qty"]
        held = self.positions.get_position(symbol)
        live = [o for o in self.orders.values()
                if o.symbol == symbol and o.status in ("new", "partially_filled")]
        opposite = any(o.side != side for o in live)
        reserved = sum(o.qty - o.filled_qty for o in live if o.side == side)
        closing = held > 0 and side == "sell" or held < 0 and side == "buy"
        price = r["limit_price"]
        wash = any(o.side != side and (price >= o.limit_price if side == "buy" else price <= o.limit_price)
                   for o in live)
        if symbol in self.refuse or wash or (held == 0 and opposite) or (closing and qty + reserved > abs(held)):
            self.rejected.append((symbol, side, qty))
            raise RuntimeError("rejected by broker")
        return await super().submit_order(r)


@pytest.fixture
def bot():
    return _bot()


def _bot(**params):
    config = ConfigManager.from_dict({
        "symbols": ["AAPL", "MSFT"],
        "market_making": {"order_size": 2, "order_refresh_seconds": 10, "min_spread_bps": 5,
                          "allow_short": False, **params},
    })
    now = [1000.0]
    market = _Market()
    positions = PositionManager({"debug": True})
    client = _AlpacaRules(market, positions)
    orders = OrderManager({}, positions, client=client)
    risk = RiskManager(config, positions, clock=lambda: now[0])
    strategy = MarketMakingStrategy(config, market, positions, orders, risk, clock=lambda: now[0])
    market.register_callback(strategy.on_market_data_update)
    return market, client, orders, positions, now


def _resting(orders, symbol="AAPL"):
    return sorted((o["side"], o["quantity"]) for o in orders.get_active_orders(symbol))


async def test_flat_bot_only_bids_then_offers_what_it_bought(bot):
    market, client, orders, positions, now = bot
    await market.quote("AAPL", 99.9, 100.1)
    assert _resting(orders) == [("buy", 2)]

    await market.quote("AAPL", 99.5, 99.7)  # crosses our bid
    await orders.update_order_status()
    assert positions.get_position("AAPL") == 2

    now[0] += 1  # well before the 10s refresh: the fill alone triggers a requote
    await market.quote("AAPL", 99.5, 99.7)
    assert ("sell", 2) in _resting(orders)

    await market.quote("AAPL", 100.3, 100.5)  # crosses our offer
    await orders.update_order_status()
    assert positions.get_position("AAPL") == 0
    assert client.rejected == []


@pytest.mark.parametrize("jump", [1.0, -1.0])
async def test_requote_after_a_jump_does_not_cross_our_own_old_order(jump):
    market, client, orders, positions, now = _bot(order_refresh_seconds=0)
    positions.update_position("AAPL", 4, 100.0)
    await market.quote("AAPL", 99.9, 100.1)
    assert len(orders.get_active_orders()) == 2

    # Only the strategy sees the jump, so the old orders are still resting.
    client.market_data = None
    market.callbacks.remove(client.on_quote)
    now[0] += 1
    await market.quote("AAPL", 99.9 + jump, 100.1 + jump)

    assert client.rejected == []
    assert len(orders.get_active_orders()) == 2


async def test_no_order_is_rejected_over_a_long_volatile_run(bot):
    market, client, orders, positions, now = bot
    peak = 0
    for i in range(400):
        now[0] += 3
        mid = 100 + (i % 40 if i % 80 < 40 else 40 - i % 40) * 0.05
        await market.quote("AAPL", mid - 0.05, mid + 0.05)
        await orders.update_order_status()
        peak = max(peak, positions.get_position("AAPL"))
        assert positions.get_position("AAPL") >= 0

    assert peak > 0
    assert client.rejected == []


async def test_existing_short_is_only_bought_back(bot):
    market, client, orders, positions, _ = bot
    positions.update_position("AAPL", -1, 100.0)
    await market.quote("AAPL", 99.9, 100.1)
    assert _resting(orders) == [("buy", 1)]


async def test_two_sided_quoting_from_flat_is_what_alpaca_rejects():
    market, client, orders, _, _ = _bot(allow_short=True)
    await market.quote("AAPL", 99.9, 100.1)
    assert client.rejected == [("AAPL", "sell", 2)]


async def test_rejected_order_does_not_stop_other_symbols_or_retry_every_quote(bot):
    market, client, orders, _, now = bot
    client.refuse.add("AAPL")
    for _ in range(5):
        await market.quote("AAPL", 99.9, 100.1)
        await market.quote("MSFT", 199.9, 200.1)
        now[0] += 0.1

    assert _resting(orders, "MSFT") == [("buy", 2)]
    assert len(client.rejected) == 1

    client.refuse.clear()
    now[0] += 11
    await market.quote("AAPL", 99.9, 100.1)
    assert _resting(orders) == [("buy", 2)]


async def test_position_can_be_sold_even_over_every_limit(bot):
    market, _, orders, positions, _ = bot
    positions.update_position("AAPL", 500, 100.0)  # $50k against $1k / $10k limits
    await market.quote("AAPL", 99.9, 100.1)
    assert [side for side, _ in _resting(orders)] == ["sell"]


async def test_holding_one_symbol_does_not_block_buying_another(bot):
    market, _, orders, positions, _ = bot
    positions.update_position("AAPL", 2, 100.0)
    await market.quote("MSFT", 199.9, 200.1)
    assert _resting(orders, "MSFT") == [("buy", 2)]


async def test_tight_market_only_works_off_inventory():
    market, _, orders, positions, now = _bot(min_market_spread_bps=50)
    await market.quote("AAPL", 99.9, 100.1)  # 20 bps
    assert _resting(orders) == []

    now[0] += 11
    await market.quote("AAPL", 99.5, 100.5)  # 100 bps
    assert _resting(orders) == [("buy", 2)]

    positions.update_position("AAPL", -1, 100.0)
    now[0] += 11
    await market.quote("AAPL", 99.9, 100.1)
    assert _resting(orders) == [("buy", 1)]


async def test_opens_only_after_the_price_has_been_calm():
    market, _, orders, _, now = _bot(calm_seconds=15)
    await market.quote("AAPL", 99.5, 100.5)
    assert _resting(orders) == []

    now[0] += 16
    await market.quote("AAPL", 99.5, 100.5)
    assert _resting(orders) == [("buy", 2)]

    # A move pulls the quote right away, without waiting for the next refresh.
    now[0] += 1
    await market.quote("AAPL", 99.2, 100.2)
    assert _resting(orders) == []
