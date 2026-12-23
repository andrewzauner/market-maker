import pytest

from main import apply_broker_rules
from market_maker.config_manager import ConfigManager
from market_maker.costs import CostModel
from market_maker.backtest import QuoteEvent, run_backtest

TIERED = {"commission_plan": "ibkr_tiered", "maker_rebate": 0.002, "taker_fee": 0.003}


def test_no_plan_is_free_apart_from_the_flat_fee():
    assert CostModel().charge(0, 0, 100, 50.0, True) == 0
    assert CostModel(fee_per_share=0.01).charge(0, 0, 100, 50.0, True) == pytest.approx(1.0)


def test_tiered_minimum_applies_once_per_order():
    model = CostModel({**TIERED, "maker_rebate": 0})
    assert model.charge(0, 0, 10, 100.0, True) == pytest.approx(0.35)
    assert model.charge(10, 1000, 50, 100.0, True) == pytest.approx(0)  # 60 shares: still under the minimum
    assert model.charge(60, 6000, 140, 100.0, True) == pytest.approx(200 * 0.0035 - 0.35)


def test_commission_is_capped_as_a_share_of_trade_value():
    model = CostModel({**TIERED, "maker_rebate": 0})
    assert model.charge(0, 0, 1, 5.0, True) == pytest.approx(0.05)


def test_tiered_passes_on_exchange_fees_and_fixed_does_not():
    assert CostModel(TIERED).charge(0, 0, 1000, 50.0, True) == pytest.approx(3.5 - 2.0)
    assert CostModel(TIERED).charge(0, 0, 1000, 50.0, False) == pytest.approx(3.5 + 3.0)
    fixed = CostModel({**TIERED, "commission_plan": "ibkr_fixed"})
    assert fixed.charge(0, 0, 1000, 50.0, True) == pytest.approx(5.0)


def test_unknown_plan_is_refused():
    with pytest.raises(ValueError, match="ibkr_tiered"):
        CostModel({"commission_plan": "ibkr"})


async def test_backtest_takes_commission_out_of_pnl():
    quotes = [QuoteEvent(1000.0 + i, "AAPL", bid, bid + 0.1, 100, 100)
              for i, bid in enumerate([100.0, 99.0, 99.0, 101.0, 101.0, 101.0])]
    params = {"order_size": 2, "order_refresh_seconds": 60, "min_spread_bps": 5}

    async def run(costs):
        return await run_backtest(quotes, ConfigManager.from_dict({"market_making": params, "costs": costs}))

    free, charged = await run({}), await run({"commission_plan": "ibkr_tiered"})

    assert len(charged.fills) == len(free.fills) > 0
    orders = len(charged.fills)  # each order filled in one go
    assert charged.total_fees == pytest.approx(0.35 * orders)
    assert charged.total_pnl == pytest.approx(free.total_pnl - charged.total_fees)
    assert sum(f.fee for f in charged.fills) == pytest.approx(charged.total_fees)


def test_two_sided_quoting_is_turned_off_only_on_alpaca():
    def config(provider):
        return ConfigManager.from_dict({"api": {"provider": provider},
                                        "symbol_overrides": {"F": {"allow_short": True}}})

    alpaca, ibkr = config("alpaca"), config("ibkr")
    apply_broker_rules(alpaca)
    apply_broker_rules(ibkr)

    assert alpaca.get_market_making_params()["allow_short"] is False
    assert alpaca.get_symbol_overrides()["F"]["allow_short"] is False
    assert ibkr.get_market_making_params()["allow_short"] is True
