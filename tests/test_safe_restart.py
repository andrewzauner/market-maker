"""Restarting the live bot must not lose the daily stop, orders or positions."""

from types import SimpleNamespace

import pytest

from main import connect_live
from market_maker.order_manager import AlpacaTradingClient
from market_maker.position_manager import PositionManager
from market_maker.risk_manager import RiskManager

DAY = 1_766_000_000  # some fixed moment
API = {"provider": "alpaca", "debug": False}


class _Config:
    def get_risk_parameters(self):
        return {"max_position_size": 1e6, "max_position_per_symbol": 1e6, "max_daily_loss": 100,
                "max_daily_profit": 1000, "max_inventory_skew": 1}

    def get_market_making_params(self):
        return {"market_bias_threshold": 0.005, "max_bias_adjustment": 0.2}


class _Prices(dict):
    get_current_price = dict.get


class _Alpaca:
    """The parts of alpaca-py's TradingClient used at startup."""

    def __init__(self, orders=(), positions=(), error=None, cancels_work=True):
        self.orders, self.positions = list(orders), list(positions)
        self.error, self.cancels_work = error, cancels_work
        self.log = []

    def get_orders(self, request):
        assert request.status.value == "open"
        still_open = list(self.orders)
        # A pending cancel completes after being seen once.
        self.orders = [o for o in self.orders if o.status != "pending_cancel"]
        return still_open

    def cancel_order_by_id(self, order_id):
        self.log.append(f"cancel {order_id}")
        if self.cancels_work:
            next(o for o in self.orders if o.id == order_id).status = "pending_cancel"

    def get_account(self):
        if self.error:
            raise self.error
        return SimpleNamespace(cash="1000")

    def get_all_positions(self):
        self.log.append(f"positions, {len(self.orders)} open")
        return self.positions


def _order(id, client_order_id):
    return SimpleNamespace(id=id, client_order_id=client_order_id, symbol="AAPL", status="new")


def _held(symbol, qty, price):
    return SimpleNamespace(symbol=symbol, qty=str(qty), avg_entry_price=str(price))


def _start(path, *positions, now=DAY):
    book = PositionManager(API, client=_Alpaca(positions=positions))
    return RiskManager(_Config(), book, clock=lambda: now, state_path=str(path)), book


@pytest.fixture
def path(tmp_path):
    return tmp_path / "data" / "risk.json"


def test_daily_halt_survives_a_restart(path):
    risk, book = _start(path)
    risk.update_pnl_limits(_Prices())
    book.realized_pnl = -150
    assert risk.update_pnl_limits(_Prices()) is False

    risk, _ = _start(path)

    assert risk.trading_allowed is False  # before the first check, too
    assert risk.update_pnl_limits(_Prices()) is False


def test_losses_before_and_after_a_restart_add_up(path):
    risk, book = _start(path)
    risk.update_pnl_limits(_Prices())
    book.realized_pnl = -60
    assert risk.update_pnl_limits(_Prices()) is True

    risk, book = _start(path)
    assert risk.update_pnl_limits(_Prices()) is True
    book.realized_pnl = -60

    assert risk.update_pnl_limits(_Prices()) is False


def test_halt_does_not_carry_into_the_next_day(path):
    risk, book = _start(path)
    risk.update_pnl_limits(_Prices())
    book.realized_pnl = -150
    risk.update_pnl_limits(_Prices())

    risk, book = _start(path, now=DAY + 86400)
    assert risk.update_pnl_limits(_Prices()) is True
    book.realized_pnl = -60
    assert risk.update_pnl_limits(_Prices()) is True


@pytest.mark.parametrize("quote_arrives_late", [True, False])
def test_old_profit_or_loss_on_held_positions_is_not_todays(path, quote_arrives_late):
    risk, _ = _start(path, _held("AAPL", 10, 100))  # down $500 since it was bought
    if quote_arrives_late:
        assert risk.update_pnl_limits(_Prices()) is True
    assert risk.update_pnl_limits(_Prices(AAPL=50)) is True
    assert risk.update_pnl_limits(_Prices(AAPL=41)) is True  # -$90 today
    assert risk.update_pnl_limits(_Prices(AAPL=39)) is False  # -$110 today


def test_unreadable_state_stops_startup(path):
    path.parent.mkdir()
    path.write_text("{not json")
    with pytest.raises(RuntimeError, match="Delete the file"):
        _start(path)


def test_no_state_file_without_a_path(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    RiskManager(_Config(), PositionManager({"debug": True})).update_pnl_limits(_Prices())
    assert list(tmp_path.iterdir()) == []


async def test_startup_cancels_only_the_bots_orders_before_loading_positions():
    alpaca = _Alpaca([_order("bot", "mmbot-1"), _order("mine", "manual"), _order("odd", None)],
                     [_held("AAPL", -5, 100)])

    _, book = await connect_live(API, AlpacaTradingClient({}, client=alpaca))

    assert alpaca.log == ["cancel bot", "positions, 2 open"]
    assert [o.id for o in alpaca.orders] == ["mine", "odd"]
    assert book.get_position("AAPL") == -5
    assert book.short_exposure == 500


async def test_startup_fails_if_a_leftover_order_will_not_cancel():
    client = AlpacaTradingClient({}, client=_Alpaca([_order("bot", "mmbot-1")], cancels_work=False))
    with pytest.raises(RuntimeError, match="still open.*bot"):
        await client.cancel_leftover_orders(timeout=0.05, poll_seconds=0.01)


def test_bot_orders_carry_a_unique_recognizable_id():
    order = {"symbol": "AAPL", "qty": 1, "side": "buy", "limit_price": 1.0, "time_in_force": "day"}
    ids = {AlpacaTradingClient.build_order_request(order).client_order_id for _ in range(2)}
    assert len(ids) == 2
    assert all(i.startswith("mmbot-") and len(i) <= 48 for i in ids)


def test_account_that_cannot_be_loaded_stops_startup():
    with pytest.raises(RuntimeError, match="network down"):
        PositionManager(API, client=_Alpaca(error=ConnectionError("network down")))


def test_fractional_shares_do_not_block_startup():
    book = PositionManager(API, client=_Alpaca(positions=[_held("AAPL", 2.5, 100), _held("F", 0.5, 10)]))
    assert book.get_positions() == {"AAPL": 2}
