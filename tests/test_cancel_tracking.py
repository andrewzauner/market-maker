"""Orders must stay tracked until the broker confirms they can no longer fill.

Alpaca cancels asynchronously: the request is accepted, the order sits in
``pending_cancel``, and it can still fill until it turns ``canceled``. The
request itself can also fail while the order keeps working.
"""

import asyncio
from types import SimpleNamespace

import pytest

from market_maker.order_manager import OrderManager, TradingClientInterface
from market_maker.position_manager import PositionManager
from market_maker.runtime import shutdown
from market_maker.strategy import MarketMakingStrategy


class _AsyncCancelBroker(TradingClientInterface):
    """Confirms cancels only when told to, and can refuse them."""

    def __init__(self):
        self.orders = {}
        self.cancel_requests = []
        self.cancel_error = None
        self.lookup_error = None
        self.submit_gate = None  # an asyncio.Event submissions wait for

    async def submit_order(self, order_request):
        order = SimpleNamespace(id=f"o{len(self.orders) + 1}", status="new",
                                filled_qty="0", filled_avg_price=None, **order_request)
        self.orders[order.id] = order
        if self.submit_gate:
            await self.submit_gate.wait()
        return order

    async def cancel_order(self, order_id):
        self.cancel_requests.append(order_id)
        if self.cancel_error:
            raise self.cancel_error
        if self.orders[order_id].status in ("new", "partially_filled"):
            self.orders[order_id].status = "pending_cancel"

    async def get_order(self, order_id):
        if self.lookup_error:
            raise self.lookup_error
        return self.orders[order_id]

    def finish(self, order_id, status="canceled", filled=0, price=None):
        order = self.orders[order_id]
        order.status = status
        if filled:
            order.filled_qty, order.filled_avg_price = str(filled), str(price)


@pytest.fixture
def setup():
    positions = PositionManager({"provider": "alpaca", "debug": True})
    broker = _AsyncCancelBroker()
    return OrderManager({}, positions, client=broker), broker, positions


def _strategy(manager):
    """Just enough strategy to exercise _replace_quotes."""
    strategy = MarketMakingStrategy.__new__(MarketMakingStrategy)
    strategy.order_manager = manager
    return strategy


async def test_fill_while_cancel_is_pending_reaches_position(setup):
    manager, broker, positions = setup
    order = await manager.place_limit_order("AAPL", "buy", 10, 100.0)

    await manager.cancel_order(order["id"])
    broker.finish(order["id"], filled=4, price=100.0)  # filled 4 before the cancel landed
    await manager.update_order_status()

    assert positions.get_position("AAPL") == 4
    assert manager.get_active_orders() == []


async def test_failed_cancel_keeps_order_tracked_and_is_retried(setup):
    manager, broker, positions = setup
    order = await manager.place_limit_order("AAPL", "buy", 10, 100.0)

    broker.cancel_error = ConnectionError("network down")
    await manager.cancel_all_orders()
    assert [o["id"] for o in manager.get_active_orders()] == [order["id"]]

    broker.cancel_error = None
    await manager.cancel_all_orders()
    assert broker.cancel_requests == [order["id"]] * 2
    broker.finish(order["id"])
    await manager.update_order_status()
    assert manager.get_active_orders() == []


async def test_failed_lookup_after_cancel_keeps_order_tracked(setup):
    manager, broker, positions = setup
    order = await manager.place_limit_order("AAPL", "sell", 10, 100.0)

    broker.lookup_error = ConnectionError("network down")
    await manager.cancel_order(order["id"])
    broker.lookup_error = None
    broker.finish(order["id"], filled=10, price=100.0, status="filled")
    await manager.update_order_status()

    assert positions.get_position("AAPL") == -10


async def test_pending_cancel_is_not_requested_again(setup):
    manager, broker, _ = setup
    order = await manager.place_limit_order("AAPL", "buy", 10, 100.0)

    await manager.cancel_order(order["id"])
    await manager.cancel_order(order["id"])

    assert broker.cancel_requests == [order["id"]]


async def test_requote_goes_ahead_once_cancel_is_accepted(setup):
    manager, broker, _ = setup
    await manager.place_limit_order("AAPL", "buy", 10, 100.0)

    await _strategy(manager)._replace_quotes("AAPL", buy=(10, 99.0))

    assert [(o.status, o.limit_price) for o in broker.orders.values()] == [
        ("pending_cancel", 100.0), ("new", 99.0)]


async def test_requote_does_not_stack_orders_when_cancels_fail(setup):
    manager, broker, _ = setup
    await manager.place_limit_order("AAPL", "buy", 10, 100.0)
    broker.cancel_error = ConnectionError("network down")

    for price in (99.0, 98.0, 97.0):
        await _strategy(manager)._replace_quotes("AAPL", buy=(10, price))

    assert len(broker.orders) == 1


async def test_requote_does_not_stack_orders_behind_a_stuck_cancel(setup):
    manager, broker, _ = setup
    await manager.place_limit_order("AAPL", "buy", 10, 100.0)

    for price in (99.0, 98.0, 97.0):
        await _strategy(manager)._replace_quotes("AAPL", buy=(10, price))

    assert len(broker.orders) == 2


async def test_requote_does_not_reuse_an_order_being_cancelled(setup):
    manager, broker, _ = setup
    order = await manager.place_limit_order("AAPL", "buy", 10, 100.0)
    await manager.cancel_order(order["id"])
    broker.finish(order["id"])

    await _strategy(manager)._replace_quotes("AAPL", buy=(10, 100.0))

    assert [o.status for o in broker.orders.values()] == ["canceled", "new"]


class _MarketData:
    stopped = False

    def stop(self):
        self.stopped = True


async def test_shutdown_retries_until_cancels_are_confirmed(setup):
    manager, broker, positions = setup
    order = await manager.place_limit_order("AAPL", "buy", 10, 100.0)
    broker.cancel_error = ConnectionError("network down")

    task = asyncio.create_task(shutdown(manager, _MarketData(), timeout=5, poll_seconds=0.01))
    await asyncio.sleep(0.03)
    assert not task.done()
    broker.cancel_error = None
    await asyncio.sleep(0.03)
    assert not task.done()  # accepted, but still able to fill
    broker.finish(order["id"], filled=2, price=100.0)
    await asyncio.wait_for(task, 2)

    assert manager.get_active_orders() == []
    assert positions.get_position("AAPL") == 2


async def test_shutdown_gives_up_after_timeout_and_names_the_orders(setup, caplog):
    manager, broker, _ = setup
    order = await manager.place_limit_order("AAPL", "buy", 10, 100.0)
    broker.cancel_error = ConnectionError("network down")
    market_data = _MarketData()

    await asyncio.wait_for(shutdown(manager, market_data, timeout=0.05, poll_seconds=0.01), 2)

    assert market_data.stopped
    errors = [r.getMessage() for r in caplog.records if r.levelname == "ERROR"]
    assert any(order["id"] in message and "AAPL" in message for message in errors)


async def test_shutdown_catches_an_order_still_being_submitted(setup):
    manager, broker, _ = setup
    broker.submit_gate = asyncio.Event()
    submit = asyncio.create_task(manager.place_limit_order("AAPL", "buy", 10, 100.0))
    await asyncio.sleep(0)

    task = asyncio.create_task(shutdown(manager, _MarketData(), timeout=5, poll_seconds=0.01))
    await asyncio.sleep(0.03)
    broker.submit_gate.set()
    await submit
    await asyncio.sleep(0.03)
    assert broker.orders["o1"].status == "pending_cancel"
    broker.finish("o1")
    await asyncio.wait_for(task, 2)

    # The strategy may still be running; it must not add orders now.
    assert await manager.place_limit_order("AAPL", "buy", 10, 100.0) is None
    assert len(broker.orders) == 1
