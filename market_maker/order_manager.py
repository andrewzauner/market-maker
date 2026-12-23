from market_maker.position_manager import PositionManager
import logging
from typing import List, Optional, Dict
import time
from abc import ABC, abstractmethod
import asyncio
import itertools
import random
import uuid

# Logging is configured once in main.py; just use the shared logger here.
logger = logging.getLogger("MarketMaker")

# Order statuses after which an order can never fill any further.
TERMINAL_STATUSES = {"filled", "canceled", "expired", "rejected", "done_for_day", "replaced", "stopped", "suspended"}


def _status_str(status) -> str:
    """Normalize an order status (a plain string or Alpaca's OrderStatus enum) to a lowercase string."""
    if status is None:
        return ""
    return str(getattr(status, "value", status)).lower()


class TradingClientInterface(ABC):
    """Async interface OrderManager uses to talk to a broker (real or simulated)."""

    @abstractmethod
    async def submit_order(self, order_request: dict): pass

    @abstractmethod
    async def cancel_order(self, order_id): pass

    @abstractmethod
    async def get_order(self, order_id): pass


class AlpacaTradingClient(TradingClientInterface):
    """Adapts alpaca-py's synchronous TradingClient to the async interface.

    Blocking HTTP calls run in a worker thread so they don't stall the event loop
    (and with it, the market data websocket).
    """

    # Starts the client_order_id of every order the bot places, so orders left
    # by a crash can be told apart from ones placed by hand.
    ORDER_ID_PREFIX = "mmbot-"

    def __init__(self, api_config: dict, client=None):
        if client is None:
            from alpaca.trading.client import TradingClient
            client = TradingClient(
                api_key=api_config["key"],
                secret_key=api_config["secret"],
                paper=api_config.get("paper_trading", True),
            )
        self.client = client

    @staticmethod
    def build_order_request(order_request: dict):
        from alpaca.trading.requests import LimitOrderRequest
        from alpaca.trading.enums import OrderSide, TimeInForce

        return LimitOrderRequest(
            symbol=order_request["symbol"],
            qty=order_request["qty"],
            side=OrderSide(order_request["side"]),
            limit_price=order_request["limit_price"],
            time_in_force=TimeInForce(order_request["time_in_force"]),
            client_order_id=f"{AlpacaTradingClient.ORDER_ID_PREFIX}{uuid.uuid4().hex}",
        )

    async def submit_order(self, order_request: dict):
        request = self.build_order_request(order_request)
        return await asyncio.to_thread(self.client.submit_order, request)

    async def cancel_order(self, order_id):
        await asyncio.to_thread(self.client.cancel_order_by_id, order_id)

    async def get_order(self, order_id):
        return await asyncio.to_thread(self.client.get_order_by_id, order_id)

    async def cancel_leftover_orders(self, timeout: float = 15, poll_seconds: float = 0.5) -> int:
        """Cancel orders an earlier run left open, e.g. after a crash.

        Only touches orders this bot placed. Returns how many there were, once
        the broker confirms they are gone; raises RuntimeError if any is still
        open after `timeout` seconds.
        """
        from alpaca.trading.enums import QueryOrderStatus
        from alpaca.trading.requests import GetOrdersRequest

        request = GetOrdersRequest(status=QueryOrderStatus.OPEN, limit=500)
        deadline = time.monotonic() + timeout
        seen = set()
        while True:
            orders = [o for o in await asyncio.to_thread(self.client.get_orders, request)
                      if (o.client_order_id or "").startswith(self.ORDER_ID_PREFIX)]
            if not orders:
                return len(seen)
            if time.monotonic() >= deadline:
                raise RuntimeError("Orders from an earlier run are still open: "
                                   + ", ".join(f"{o.symbol} (id {o.id})" for o in orders))
            for order in orders:
                if order.id not in seen:
                    logger.warning(f"Cancelling an order left by an earlier run: {order.symbol} (id {order.id})")
                    seen.add(order.id)
                if _status_str(order.status) != "pending_cancel":
                    try:
                        await self.cancel_order(order.id)
                    except Exception as e:
                        logger.warning(f"Error cancelling order {order.id}: {e}")
            await asyncio.sleep(poll_seconds)


class SimulatedOrder:
    _ids = itertools.count(1)

    def __init__(self, symbol, qty, side, type, limit_price, time_in_force):
        self.id = f"sim-{next(self._ids)}"
        self.symbol = symbol
        self.qty = qty
        self.side = side
        self.type = type
        self.limit_price = limit_price
        self.time_in_force = time_in_force
        self.status = "new"
        self.filled_qty = 0
        self.filled_avg_price = None
        # Earliest time (time.monotonic()) the order is live on the simulated book.
        self.active_at = 0.0
        # Last quote this order was matched against, so one quote's displayed
        # size is never consumed twice by the same order.
        self.last_quote = None
        # Shares estimated to be ahead of this order at its price (time
        # priority), consumed by trade prints there. None = not yet known,
        # because the order has not been at the best price.
        self.queue_ahead: Optional[float] = None
        # When a requested cancel takes effect; until then it can still fill.
        self.cancel_at: Optional[float] = None


class SimulatedTradingClient(TradingClientInterface):
    """Simulated broker whose limit orders fill only when the market crosses them.

    Orders rest as ``new`` and are matched against quotes as they arrive:

    * a buy fills when the ask drops to or below its limit,
    * a sell fills when the bid rises to or above its limit.

    Each quote can fill at most its displayed size on the opposite side
    (``ask_size`` for buys, ``bid_size`` for sells), so large orders fill
    across several quotes and pass through ``partially_filled`` like they do on
    Alpaca. ``filled_qty``/``filled_avg_price`` are cumulative over all fills.

    Fill price: an order that is already marketable when it arrives (or when its
    ``fill_delay`` expires) takes the quote price, as a marketable limit order
    would; an order that was resting and gets crossed later fills at its limit
    price, as a passive order on the book would.

    Quotes come from ``market_data`` (anything with ``get_market_data(symbol)``,
    e.g. ``MarketDataService``). If it also has ``register_callback``, the client
    subscribes to quote updates so crossings between status polls are not missed.
    Quotes can also be pushed directly with :meth:`on_quote` (handy in tests).

    Trade prints (:meth:`on_trade`, fed by the backtester when a trades file
    is available) add the fills a passive order gets without the market
    moving through it: a seller hitting the bid we are quoting. Each order
    keeps a conservative estimate of the shares ahead of it in the queue at
    its price. It joins behind the displayed size when it matches the best
    price (or at the front when it improves on it). The estimate shrinks when
    the displayed size does (cancels ahead of us) and when trades print at
    our price. Once the queue ahead is used up, further trades at our price
    fill the order. A trade at a worse price than our limit (through it)
    fills it outright. Fills from trades are at the limit price.

    ``fill_delay`` simulates order-entry latency: a number of seconds, or a
    ``(min, max)`` range to draw from, before a new order can match. A cancel
    takes as long to arrive, and the order can still fill until it does.
    ``None`` makes both immediate, which keeps tests fast and deterministic.

    Orders are kept after they finish (like a real broker) so their final fill
    state can still be looked up after a cancel.
    """

    def __init__(self, market_data=None, fill_delay=(0.1, 1.0), clock=None):
        self.orders: Dict[str, SimulatedOrder] = {}
        # Orders that can still fill, by symbol; finished ones stay in
        # self.orders for lookups but are no longer matched.
        self._live: Dict[str, Dict[str, SimulatedOrder]] = {}
        # Called with the dollars charged for each fill, if a cost model is set.
        self.cost_model = None
        self.on_cost = None
        # Every fill as it happens: (time, symbol, side, qty, price). The
        # backtester reads it to measure markouts.
        self.fill_log: List[tuple] = []
        # Zero-arg callable returning seconds; backtests pass a replay clock so
        # fill_delay is measured in replayed time.
        self._now = clock or (lambda: time.monotonic())
        self.fill_delay = fill_delay
        self.market_data = market_data
        if market_data is not None and hasattr(market_data, "register_callback"):
            market_data.register_callback(self.on_quote)

    def _delay(self) -> float:
        if not self.fill_delay:
            return 0.0
        if isinstance(self.fill_delay, (tuple, list)):
            return random.uniform(*self.fill_delay)
        return float(self.fill_delay)

    def _latest_quote(self, symbol) -> Optional[dict]:
        if self.market_data is None:
            return None
        return self.market_data.get_market_data(symbol)

    async def submit_order(self, order_request: dict):
        order = SimulatedOrder(
            symbol=order_request["symbol"],
            qty=order_request["qty"],
            side=order_request["side"],
            type=order_request["type"],
            limit_price=order_request["limit_price"],
            time_in_force=order_request["time_in_force"],
        )
        order.active_at = self._now() + self._delay()
        self.orders[order.id] = order
        self._live.setdefault(order.symbol, {})[order.id] = order
        # A marketable order fills right away against the current quote.
        self._match(order, self._latest_quote(order.symbol), aggressive=True)
        return order

    async def on_quote(self, symbol: str, quote: dict):
        """Match every resting order for `symbol` against a new quote."""
        for order in list(self._live.get(symbol, {}).values()):
            self._match(order, quote)

    async def on_trade(self, symbol: str, price: float, size: float):
        """Fill resting orders that a trade print at `price` would have reached."""
        if price is None or price <= 0 or not size:
            return
        now = self._now()
        for order in list(self._live.get(symbol, {}).values()):
            if self._cancel_arrived(order):
                continue
            if now < order.active_at or order.last_quote is None:
                continue  # not on the book yet
            limit = order.limit_price
            if order.side == "buy":
                through, at_limit = price < limit, price == limit
            else:
                through, at_limit = price > limit, price == limit
            if through:
                available = size
            elif at_limit:
                ahead = order.queue_ahead if order.queue_ahead is not None else self._touch_size(order)
                used = min(ahead, size)
                order.queue_ahead = ahead - used
                available = size - used
            else:
                continue
            fill_qty = min(order.qty - order.filled_qty, int(available))
            if fill_qty > 0:
                self._fill(order, fill_qty, limit, f"trade {size:g} @ ${price:.2f}", passive=True)

    def _touch_size(self, order: SimulatedOrder) -> float:
        """Displayed size at the order's price in the last quote it saw (0 if it improves on it)."""
        quote = order.last_quote or {}
        if order.side == "buy":
            best, size = quote.get("bid"), quote.get("bid_size")
            if best is None or order.limit_price > best:
                return 0
        else:
            best, size = quote.get("ask"), quote.get("ask_size")
            if best is None or order.limit_price < best:
                return 0
        return float(size or 0) if order.limit_price == best else float("inf")

    def _update_queue(self, order: SimulatedOrder, quote: dict) -> None:
        """Track the queue ahead of a resting order as the displayed size changes."""
        if order.side == "buy":
            best, size = quote.get("bid"), quote.get("bid_size")
        else:
            best, size = quote.get("ask"), quote.get("ask_size")
        if best is None:
            return
        if best == order.limit_price:
            size = float(size or 0)
            # Joining a level puts us behind what is there; cancels ahead of
            # us can only shrink that.
            order.queue_ahead = size if order.queue_ahead is None else min(order.queue_ahead, size)
        elif (order.side == "buy" and order.limit_price > best) or (
                order.side == "sell" and order.limit_price < best):
            order.queue_ahead = 0  # we would be the best price on our own

    def _match(self, order: SimulatedOrder, quote: Optional[dict], aggressive: bool = False) -> None:
        if self._cancel_arrived(order) or not quote or _status_str(order.status) in TERMINAL_STATUSES:
            return
        if self._now() < order.active_at or quote is order.last_quote:
            return

        # The first quote an order sees once it is live finds it as an incoming
        # (aggressive) order; any later crossing hits it while resting.
        aggressive = aggressive or order.last_quote is None
        order.last_quote = quote

        if order.side == "buy":
            side_name, market_price, size = "ask", quote.get("ask"), quote.get("ask_size")
            crossed = market_price is not None and 0 < market_price <= order.limit_price
        else:
            side_name, market_price, size = "bid", quote.get("bid"), quote.get("bid_size")
            crossed = market_price is not None and market_price >= order.limit_price > 0
        if not crossed:
            self._update_queue(order, quote)
            return

        remaining = order.qty - order.filled_qty
        fill_qty = min(remaining, int(size)) if size else remaining
        if fill_qty <= 0:
            return
        fill_price = market_price if aggressive else order.limit_price
        self._fill(order, fill_qty, fill_price,
                   f"{side_name} ${market_price:.2f} crossed limit ${order.limit_price:.2f}", passive=not aggressive)

    def _fill(self, order: SimulatedOrder, fill_qty: int, fill_price: float, reason: str,
              passive: bool = True) -> None:
        prior_notional = order.filled_qty * (order.filled_avg_price or 0.0)
        if self.cost_model is not None:
            self.on_cost(self.cost_model.charge(order.filled_qty, prior_notional, fill_qty, fill_price, passive))
        order.filled_qty += fill_qty
        order.filled_avg_price = (prior_notional + fill_qty * fill_price) / order.filled_qty
        if order.filled_qty >= order.qty:
            order.status = "filled"
        elif order.cancel_at is None:
            order.status = "partially_filled"
        self.fill_log.append((self._now(), order.symbol, order.side, fill_qty, fill_price))
        if order.status == "filled":
            self._retire(order)
        logger.info(
            f"Simulated fill: {order.side} {fill_qty} {order.symbol} @ ${fill_price:.2f} "
            f"[{reason}] ({order.filled_qty}/{order.qty}, {order.status})"
        )

    def _retire(self, order: SimulatedOrder) -> None:
        self._live.get(order.symbol, {}).pop(order.id, None)

    async def cancel_order(self, order_id):
        order = self.orders.get(order_id)
        if order and order.cancel_at is None and _status_str(order.status) not in TERMINAL_STATUSES:
            order.cancel_at = self._now() + self._delay()
            order.status = "pending_cancel"
            self._cancel_arrived(order)

    def _cancel_arrived(self, order: SimulatedOrder) -> bool:
        """Finish `order` if its cancel has reached the exchange; returns whether it has."""
        if order.cancel_at is None or self._now() < order.cancel_at:
            return False
        if _status_str(order.status) not in TERMINAL_STATUSES:
            order.status = "canceled"
            self._retire(order)
        return True

    async def get_order(self, order_id):
        order = self.orders.get(order_id)
        if order is not None:
            # Catch up with the latest quote, e.g. once fill_delay has expired.
            self._match(order, self._latest_quote(order.symbol))
        return order


class OrderManager:
    def __init__(self, api_config: dict, position_manager: PositionManager, debug: bool = False,
                 client: Optional[TradingClientInterface] = None, market_data=None, clock=None):
        self.api_config = api_config
        self._now = clock or (lambda: time.time())
        self.position_manager = position_manager
        self.active_orders: Dict[str, dict] = {}
        self.debug = debug
        self._accepting_orders = True
        self._submitting = 0  # submissions sent to the broker but not yet answered

        if client is not None:
            self.client = client
        elif debug:
            # The simulated broker needs quotes to know when the market crosses an order.
            if market_data is None:
                logger.warning("Debug mode without market data: simulated orders will never fill")
            self.client = SimulatedTradingClient(market_data=market_data)
        else:
            self.client = AlpacaTradingClient(api_config)

    async def place_limit_order(self, symbol: str, side: str, quantity: int, price: float):
        """Place a limit order. Returns None without placing it after stop_accepting_orders()."""
        if not self._accepting_orders:
            logger.info(f"Shutting down: not placing {side} {quantity} {symbol} @ ${price:.2f}")
            return None
        self._submitting += 1
        try:
            order_request = {
                "symbol": symbol,
                "qty": quantity,
                "side": side,
                "type": "limit",
                "limit_price": price,
                "time_in_force": "day",
            }
            order = await self.client.submit_order(order_request)
            order_id = str(order.id)
            order_details = {
                "id": order_id,
                "symbol": symbol,
                "side": side,
                "quantity": quantity,
                "price": price,
                "status": "submitted",
                "submitted_at": self._now(),
                # Fill state already applied to PositionManager, so partial fills
                # are counted exactly once.
                "filled_quantity": 0,
                "filled_avg_price": 0.0,
            }
            self.active_orders[order_id] = order_details
            logger.info(f"Limit order placed: {side} {quantity} {symbol} @ ${price:.2f}")
            return order_details
        except Exception as e:
            logger.error(f"Error placing limit order: {e}")
            raise
        finally:
            self._submitting -= 1

    def stop_accepting_orders(self):
        """Refuse new orders from now on, so shutdown can't race a requote."""
        self._accepting_orders = False

    def has_open_orders(self) -> bool:
        """Whether any order may still be live at the broker, including one still being submitted."""
        return bool(self.active_orders) or self._submitting > 0

    def _apply_fills(self, order_details: dict, order) -> None:
        """Apply any fills on `order` not yet reflected in PositionManager."""
        filled_qty = int(float(getattr(order, "filled_qty", 0) or 0))
        already_filled = order_details["filled_quantity"]
        new_qty = filled_qty - already_filled
        if new_qty <= 0 or order.filled_avg_price is None:
            return

        # filled_avg_price is the average over *all* fills, so back out the
        # price of just the new shares.
        avg_price = float(order.filled_avg_price)
        new_notional = filled_qty * avg_price - already_filled * order_details["filled_avg_price"]
        new_price = new_notional / new_qty

        signed_qty = new_qty if order_details["side"] == "buy" else -new_qty
        self.position_manager.update_position(order_details["symbol"], signed_qty, new_price)
        order_details["filled_quantity"] = filled_qty
        order_details["filled_avg_price"] = avg_price

    async def update_order_status(self, symbol: Optional[str] = None):
        """Apply new (including partial) fills and drop orders that are finished"""
        for order_id, details in list(self.active_orders.items()):
            if symbol is not None and details["symbol"] != symbol:
                continue
            try:
                order = await self.client.get_order(order_id)
                if order is None:
                    continue
                order_details = details
                self._apply_fills(order_details, order)
                status = _status_str(order.status)
                order_details["status"] = status
                if status in TERMINAL_STATUSES:
                    self.active_orders.pop(order_id, None)
            except Exception as e:
                logger.error(f"Error updating order {order_id}: {e}")

    async def cancel_order(self, order_id: str) -> bool:
        """Ask the broker to cancel one order, and pick up any shares it filled first.

        The order stays in ``active_orders`` until the broker reports it
        finished: Alpaca cancels asynchronously, so it can still fill while
        ``pending_cancel``, and a request that fails leaves it working. Later
        update_order_status() calls pick up those fills and drop it.

        Returns whether it is reasonable to place a replacement: True if the
        order is finished or the broker just accepted the cancel, False if the
        request failed or an earlier accepted cancel still hasn't gone through.
        """
        order_details = self.active_orders.get(order_id)
        if order_details is None:
            return True
        already_requested = order_details.get("cancel_requested", False)
        accepted = already_requested
        if order_details["status"] != "pending_cancel":
            try:
                await self.client.cancel_order(order_id)
                accepted = order_details["cancel_requested"] = True
            except Exception as e:
                # Often means the order already finished; the lookup below tells.
                accepted = False
                logger.warning(f"Error cancelling order {order_id}: {e}")
        try:
            order = await self.client.get_order(order_id)
            if order is not None:
                self._apply_fills(order_details, order)
                order_details["status"] = _status_str(order.status)
            if order is None or order_details["status"] in TERMINAL_STATUSES:
                self.active_orders.pop(order_id, None)
                return True
        except Exception as e:
            logger.error(f"Error looking up order {order_id} after cancelling it: {e}")
        return accepted and not already_requested

    async def cancel_all_orders(self, symbol: Optional[str] = None):
        """Request a cancel for all active orders, optionally for a specific symbol.

        Orders the broker hasn't confirmed as finished stay active; call again
        to retry the ones whose request failed.
        """
        for order_id, order_details in list(self.active_orders.items()):
            if symbol is None or order_details["symbol"] == symbol:
                await self.cancel_order(order_id)
        scope = f" for {symbol}" if symbol else ""
        remaining = len(self.get_active_orders(symbol))
        if remaining:
            logger.info(f"Requested cancel of all orders{scope}; {remaining} not confirmed yet")
        else:
            logger.info(f"Cancelled all orders{scope}")

    def get_active_orders(self, symbol: Optional[str] = None) -> List[dict]:
        """Get all active orders, optionally filtered by symbol"""
        if symbol:
            return [order for order in self.active_orders.values() if order["symbol"] == symbol]
        return list(self.active_orders.values())
