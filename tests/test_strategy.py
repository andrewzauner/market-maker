import pytest

from market_maker.strategy import MarketMakingStrategy


MM_PARAMS = {
    "spread_factor": 0.2,
    "allow_short": True,
    "order_size": 2,
    "order_refresh_seconds": 10,
    "min_spread_bps": 5,
    "market_bias_threshold": 0.005,
    "max_bias_adjustment": 0.2,
}


class _FakeConfigManager:
    def __init__(self, symbols):
        self._symbols = symbols

    def get_symbols(self):
        return self._symbols

    def get_market_making_params(self):
        return MM_PARAMS


class _FakeMarketDataService:
    def __init__(self, bid, ask):
        self._data = {"bid": bid, "ask": ask}
        self.callback = None

    def get_market_data(self, symbol):
        return self._data

    def register_callback(self, callback):
        self.callback = callback


class _FakePositionManager:
    def __init__(self, position=0):
        self._position = position

    def get_position(self, symbol):
        return self._position


class _FakeRiskManager:
    """Always allows the requested quantity, unchanged."""

    def get_market_bias(self):
        return 0

    def check_position_limits(self, symbol, price, quantity, market_data_service=None):
        return True, quantity


class _RecordingOrderManager:
    def __init__(self):
        self.placed = []
        self.cancelled = []
        self.cancelled_ids = []
        self.active = {}

    async def cancel_all_orders(self, symbol=None):
        self.cancelled.append(symbol)

    async def update_order_status(self, symbol=None):
        pass

    async def cancel_order(self, order_id):
        self.cancelled_ids.append(order_id)
        self.active.pop(order_id, None)

    def get_active_orders(self, symbol=None):
        return [o for o in self.active.values() if symbol is None or o["symbol"] == symbol]

    async def place_limit_order(self, symbol, side, quantity, price):
        self.placed.append((symbol, side, quantity, price))
        order_id = f"o{len(self.placed)}"
        self.active[order_id] = {"id": order_id, "symbol": symbol, "side": side,
                                 "quantity": quantity, "price": price}


def make_strategy(bid=99.0, ask=101.0, position=0):
    config_manager = _FakeConfigManager(["AAPL"])
    market_data_service = _FakeMarketDataService(bid, ask)
    position_manager = _FakePositionManager(position)
    order_manager = _RecordingOrderManager()
    risk_manager = _FakeRiskManager()

    strategy = MarketMakingStrategy(
        config_manager, market_data_service, position_manager, order_manager, risk_manager
    )
    return strategy, order_manager


async def test_initialize_registers_market_data_callback():
    strategy, _ = make_strategy()

    await strategy.initialize()

    assert strategy.market_data_service.callback == strategy.on_market_data_update


async def test_refresh_orders_quotes_symmetric_spread_around_mid():
    # mid=100, spread=2, spread_factor=0.2 -> half_spread = max(2*0.8/2, min_half_spread) = 0.8
    strategy, order_manager = make_strategy(bid=99.0, ask=101.0, position=0)

    await strategy.refresh_orders("AAPL")

    assert ("AAPL", "buy", 2, 99.2) in order_manager.placed
    assert ("AAPL", "sell", 2, 100.8) in order_manager.placed


async def test_refresh_orders_skews_size_toward_flattening_a_long_position():
    # current_position=10, base_order_size=2 -> position_skew = min(10/(2*10), 0.9) = 0.5
    strategy, order_manager = make_strategy(bid=99.0, ask=101.0, position=10)

    await strategy.refresh_orders("AAPL")

    buy_order = next(o for o in order_manager.placed if o[1] == "buy")
    sell_order = next(o for o in order_manager.placed if o[1] == "sell")
    assert buy_order[2] == 1  # buy size reduced
    assert sell_order[2] == 3  # sell size increased to unwind the long


async def test_refresh_orders_skips_missing_market_data():
    strategy, order_manager = make_strategy()
    strategy.market_data_service._data = None

    await strategy.refresh_orders("AAPL")

    assert order_manager.placed == []
    assert order_manager.cancelled == []


async def test_market_data_update_does_not_requote_when_trading_halted():
    strategy, order_manager = make_strategy()
    strategy.risk_manager.trading_allowed = False

    await strategy.on_market_data_update("AAPL", {"bid": 99.0, "ask": 101.0})

    assert order_manager.placed == []
    assert order_manager.cancelled == []


async def test_refresh_orders_does_not_quote_on_stale_data(monkeypatch):
    monkeypatch.setitem(MM_PARAMS, "max_quote_age_seconds", 15)
    strategy, order_manager = make_strategy()
    strategy.market_data_service.get_quote_age = lambda symbol: 20.0

    await strategy.refresh_orders("AAPL")

    assert order_manager.placed == []
    assert order_manager.cancelled == ["AAPL"]


async def test_unchanged_quotes_keep_their_orders_and_queue_place():
    strategy, order_manager = make_strategy(bid=99.0, ask=101.0)

    await strategy.refresh_orders("AAPL")
    await strategy.refresh_orders("AAPL")

    assert len(order_manager.placed) == 2
    assert order_manager.cancelled_ids == []


async def test_moved_quote_replaces_only_that_side():
    strategy, order_manager = make_strategy(bid=99.0, ask=101.0)
    await strategy.refresh_orders("AAPL")
    strategy.market_data_service._data = {"bid": 99.5, "ask": 101.0}

    await strategy.refresh_orders("AAPL")

    sides = {o["side"]: o["price"] for o in order_manager.get_active_orders("AAPL")}
    # mid 100.25, spread 1.5 -> half spread 0.6
    assert sides == {"buy": 99.65, "sell": 100.85}
    assert len(order_manager.cancelled_ids) == 2  # both prices moved with the mid
    assert len(order_manager.get_active_orders("AAPL")) == 2


async def test_inventory_skew_shifts_both_quotes_against_the_position(monkeypatch):
    monkeypatch.setitem(MM_PARAMS, "inventory_skew_bps", 1.0)
    strategy, _ = make_strategy()

    flat = strategy.quote_prices(99.0, 101.0, 0)
    long = strategy.quote_prices(99.0, 101.0, 10)    # 5 lots of 2 -> 5 bps = $0.05 lower
    short = strategy.quote_prices(99.0, 101.0, -10)

    assert flat == (99.2, 100.8)
    assert long == (99.15, 100.75)
    assert short == (99.25, 100.85)


async def test_quotes_never_cross_and_round_away_from_mid():
    strategy, _ = make_strategy()

    # Rounding goes outward: 100.005 -/+ 0.05 -> 99.955 / 100.055.
    assert strategy.quote_prices(100.00, 100.01, 0) == (99.95, 100.06)
    # A big long skew can't push our ask through the bid.
    MM_PARAMS["inventory_skew_bps"] = 50.0
    try:
        buy, sell = strategy.quote_prices(100.00, 100.04, 100)
    finally:
        del MM_PARAMS["inventory_skew_bps"]
    assert sell >= 100.01 and buy < sell


async def test_large_mid_move_requotes_before_the_refresh_timer(monkeypatch):
    monkeypatch.setitem(MM_PARAMS, "requote_threshold_bps", 2.0)
    now = [1000.0]
    strategy, order_manager = make_strategy(bid=99.0, ask=101.0)
    strategy._now = lambda: now[0]

    await strategy.on_market_data_update("AAPL", {})
    assert len(order_manager.placed) == 2

    now[0] += 1  # well inside order_refresh_seconds
    strategy.market_data_service._data = {"bid": 99.01, "ask": 101.01}  # 1 bp: not enough
    await strategy.on_market_data_update("AAPL", {})
    assert len(order_manager.placed) == 2

    strategy.market_data_service._data = {"bid": 99.05, "ask": 101.05}  # 5 bps
    await strategy.on_market_data_update("AAPL", {})
    assert len(order_manager.placed) == 4


async def test_order_notional_sizes_orders_in_dollars(monkeypatch):
    monkeypatch.setitem(MM_PARAMS, "order_notional", 1000)
    strategy, order_manager = make_strategy(bid=24.99, ask=25.01)

    await strategy.refresh_orders("AAPL")

    assert {(side, qty) for _, side, qty, _ in order_manager.placed} == {("buy", 40), ("sell", 40)}
    assert strategy.order_size("AAPL", 5000.0) == 1  # never below one share


async def test_symbol_overrides_apply_only_to_their_symbol():
    strategy, order_manager = make_strategy(bid=99.0, ask=101.0)
    strategy.symbol_overrides = {"AAPL": {"order_size": 5, "spread_factor": 0.0}, "MSFT": {"order_size": 9}}

    await strategy.refresh_orders("AAPL")

    # spread_factor 0 -> quote at the touch; order_size 5 from the override.
    assert sorted(order_manager.placed) == [("AAPL", "buy", 5, 99.0), ("AAPL", "sell", 5, 101.0)]
    assert strategy.params("TSLA") is MM_PARAMS


def test_config_manager_reads_symbol_overrides():
    from market_maker.config_manager import ConfigManager

    config = ConfigManager.from_dict({"symbol_overrides": {"F": {"order_size": 20}}})
    assert config.get_symbol_overrides() == {"F": {"order_size": 20}}
    assert ConfigManager.from_dict({}).get_symbol_overrides() == {}


async def test_volatility_estimate_widens_quotes_in_a_fast_market(monkeypatch):
    clock = {"t": 0.0}
    strategy, _ = make_strategy(bid=99.99, ask=100.01)
    strategy._now = lambda: clock["t"]
    monkeypatch.setitem(MM_PARAMS, "spread_factor", 0.0)
    monkeypatch.setitem(MM_PARAMS, "min_spread_bps", 0)
    monkeypatch.setitem(MM_PARAMS, "vol_spread_factor", 1.0)
    monkeypatch.setitem(MM_PARAMS, "vol_horizon_seconds", 10)

    # No estimate yet: quote at the touch.
    assert strategy.quote_prices(99.99, 100.01, 0, symbol="AAPL") == (99.99, 100.01)

    # The mid alternates 100.00 / 100.10 each second: ~10 bps a second.
    for i in range(1, 200):
        clock["t"] = float(i)
        mid = 100.10 if i % 2 else 100.00
        strategy._update_volatility("AAPL", {"bid": mid - 0.01, "ask": mid + 0.01})
        # Quotes in between samples are ignored.
        clock["t"] = i + 0.5
        strategy._update_volatility("AAPL", {"bid": 50.0, "ask": 50.02})

    sigma = strategy.volatility("AAPL", 10)
    assert sigma == pytest.approx(0.001 * 10 ** 0.5, rel=0.05)  # 10 bps/s over 10 s
    buy, sell = strategy.quote_prices(99.99, 100.01, 0, symbol="AAPL")
    half = sigma * 100
    assert buy == pytest.approx(100 - half, abs=0.011) and sell == pytest.approx(100 + half, abs=0.011)

    monkeypatch.setitem(MM_PARAMS, "vol_spread_factor", 0)
    assert strategy.quote_prices(99.99, 100.01, 0, symbol="AAPL") == (99.99, 100.01)
