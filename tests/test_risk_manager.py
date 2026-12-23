from datetime import timedelta, date

import pytest

from market_maker.position_manager import PositionManager
from market_maker.risk_manager import RiskManager


DEFAULT_RISK_PARAMS = {
    "max_position_size": 100_000,
    "max_position_per_symbol": 100_000,
    "max_daily_loss": 500,
    "max_daily_profit": 1000,
    "max_inventory_skew": 0.3,
}

DEFAULT_MM_PARAMS = {
    "allow_short": True,
    "market_bias_threshold": 0.005,
    "max_bias_adjustment": 0.2,
}


class _FakeConfigManager:
    """Minimal stand-in exposing only what RiskManager reads."""

    def __init__(self, risk_params=None, market_making_params=None):
        self._risk_params = {**DEFAULT_RISK_PARAMS, **(risk_params or {})}
        self._mm_params = {**DEFAULT_MM_PARAMS, **(market_making_params or {})}

    def get_risk_parameters(self):
        return self._risk_params

    def get_market_making_params(self):
        return self._mm_params


class _StubMarketData:
    def __init__(self, prices):
        self._prices = prices

    def get_current_price(self, symbol):
        return self._prices.get(symbol)


def make_risk_manager(risk_params=None, market_making_params=None):
    position_manager = PositionManager({"provider": "alpaca", "debug": True})
    config_manager = _FakeConfigManager(risk_params, market_making_params)
    return RiskManager(config_manager, position_manager), position_manager


def test_allows_initial_trade_with_no_exposure():
    risk_manager, _ = make_risk_manager()

    allowed, qty = risk_manager.check_position_limits(
        "AAPL", price=100.0, quantity=10, market_data_service=_StubMarketData({})
    )

    assert allowed is True
    assert qty == 10


def test_trading_disallowed_flag_blocks_every_trade():
    risk_manager, _ = make_risk_manager()
    risk_manager.trading_allowed = False

    allowed, qty = risk_manager.check_position_limits(
        "AAPL", price=100.0, quantity=10, market_data_service=_StubMarketData({})
    )

    assert (allowed, qty) == (False, 0)


def test_adjusts_quantity_when_symbol_limit_exceeded():
    risk_manager, _ = make_risk_manager(risk_params={"max_position_per_symbol": 1000})

    # No existing position; 50 shares @ $100 = $5000 > $1000 cap -> clipped to 10 shares.
    allowed, qty = risk_manager.check_position_limits(
        "AAPL", price=100.0, quantity=50, market_data_service=_StubMarketData({"AAPL": 100.0})
    )

    assert allowed is True
    assert qty == 10


def test_rejects_trade_when_symbol_limit_already_maxed():
    risk_manager, position_manager = make_risk_manager(risk_params={"max_position_per_symbol": 1000})
    position_manager.update_position("AAPL", 10, 100.0)  # already at the $1000 cap

    allowed, qty = risk_manager.check_position_limits(
        "AAPL", price=100.0, quantity=1, market_data_service=_StubMarketData({"AAPL": 100.0})
    )

    assert (allowed, qty) == (False, 0)


def test_scales_down_quantity_when_total_position_limit_exceeded():
    risk_manager, position_manager = make_risk_manager(risk_params={"max_position_size": 1500})
    position_manager.update_position("AAPL", 10, 100.0)  # $1000 of existing exposure

    allowed, qty = risk_manager.check_position_limits(
        "MSFT", price=100.0, quantity=10, market_data_service=_StubMarketData({"AAPL": 100.0, "MSFT": 100.0})
    )

    assert allowed is True
    assert qty == 5  # scaled down to fit the remaining $500 of headroom


def test_update_pnl_limits_stops_trading_on_max_loss():
    risk_manager, position_manager = make_risk_manager(risk_params={"max_daily_loss": 500})
    position_manager.update_position("AAPL", 10, 100.0)
    position_manager.update_position("AAPL", -10, 40.0)  # realizes -$600

    trading_allowed = risk_manager.update_pnl_limits(_StubMarketData({}))

    assert trading_allowed is False
    assert risk_manager.trading_allowed is False


def test_update_pnl_limits_stops_trading_on_max_profit():
    risk_manager, position_manager = make_risk_manager(risk_params={"max_daily_profit": 500})
    position_manager.update_position("AAPL", 10, 100.0)
    position_manager.update_position("AAPL", -10, 160.0)  # realizes +$600

    trading_allowed = risk_manager.update_pnl_limits(_StubMarketData({}))

    assert trading_allowed is False


def test_check_daily_reset_restores_trading_on_new_day():
    risk_manager, _ = make_risk_manager()
    risk_manager.trading_allowed = False
    risk_manager.daily_high_pnl = 123.0
    risk_manager.daily_low_pnl = -123.0
    risk_manager.last_reset = date.today() - timedelta(days=1)

    risk_manager.check_daily_reset()

    assert risk_manager.trading_allowed is True
    assert risk_manager.last_reset == date.today()
    assert risk_manager.daily_high_pnl == float("-inf")
    assert risk_manager.daily_low_pnl == float("inf")


def test_check_daily_reset_is_a_no_op_on_the_same_day():
    risk_manager, _ = make_risk_manager()
    risk_manager.daily_high_pnl = 123.0

    risk_manager.check_daily_reset()

    assert risk_manager.daily_high_pnl == 123.0


def test_update_market_bias_computes_capped_adjustment():
    risk_manager, _ = make_risk_manager(
        market_making_params={"market_bias_threshold": 0.005, "max_bias_adjustment": 0.2}
    )
    risk_manager.last_spy_price = 100.0

    # SPY up 2% -> change/threshold = 0.02 / 0.005 = 4, capped to max_bias_adjustment.
    risk_manager.update_market_bias(_StubMarketData({"SPY": 102.0}))

    assert risk_manager.get_market_bias() == pytest.approx(0.2)
    assert risk_manager.last_spy_price == pytest.approx(102.0)


def test_update_market_bias_handles_missing_market_data_service():
    risk_manager, _ = make_risk_manager()

    risk_manager.update_market_bias(None)  # should not raise

    assert risk_manager.get_market_bias() == 0.0


def test_daily_loss_limit_is_measured_from_start_of_day():
    from market_maker.risk_manager import RiskManager

    now = [1_700_000_000.0]  # some afternoon, local time
    config = _FakeConfigManager()
    position_manager = PositionManager({"provider": "alpaca", "debug": True})
    risk_manager = RiskManager(config, position_manager, clock=lambda: now[0])

    # Day 1: lose $600, past the $500 limit -> halted.
    position_manager.realized_pnl = -600.0
    assert risk_manager.update_pnl_limits(_StubMarketData({})) is False

    # Day 2: limits reset, and yesterday's loss no longer counts against today.
    now[0] += 24 * 3600
    risk_manager.check_daily_reset()
    assert risk_manager.update_pnl_limits(_StubMarketData({})) is True

    # Losing another $400 today is still within the limit; $501 is not.
    position_manager.realized_pnl = -1000.0
    assert risk_manager.update_pnl_limits(_StubMarketData({})) is True
    position_manager.realized_pnl = -1101.0
    assert risk_manager.update_pnl_limits(_StubMarketData({})) is False


@pytest.mark.parametrize("quantity, expected", [(5, (False, 0)), (-5, (False, 0)), (0, (False, 0))])
def test_nothing_opens_once_the_total_limit_is_passed(quantity, expected):
    risk_manager, positions = make_risk_manager(risk_params={"max_position_size": 1000})
    positions.update_position("MSFT", 12, 100.0)

    assert risk_manager.check_position_limits("AAPL", 100.0, quantity, _StubMarketData({"MSFT": 100.0})) == expected


def test_a_short_sale_is_cut_to_the_room_left():
    risk_manager, positions = make_risk_manager(risk_params={"max_position_size": 1000})
    positions.update_position("MSFT", 7, 100.0)

    assert risk_manager.check_position_limits("AAPL", 100.0, -5, _StubMarketData({"MSFT": 100.0})) == (True, -3)
