import logging
from market_maker.config_manager import ConfigManager
from market_maker.position_manager import PositionManager
from market_maker.market_data_service import MarketDataService
from market_maker.order_manager import OrderManager
from market_maker.risk_manager import RiskManager
import math
import time

# Logger setup moved to main.py, so just use the existing logger
logger = logging.getLogger("MarketMaker")

class MarketMakingStrategy:
    """Implements the market making strategy logic"""
    
    def __init__(
        self, 
        config_manager: ConfigManager,
        market_data_service: MarketDataService,
        position_manager: PositionManager,
        order_manager: OrderManager,
        risk_manager: RiskManager,
        clock=None,
    ):
        # Zero-arg callable returning epoch seconds; backtests pass a replay clock.
        self._now = clock or (lambda: time.time())
        self.config_manager = config_manager
        self.market_data_service = market_data_service
        self.position_manager = position_manager
        self.order_manager = order_manager
        self.risk_manager = risk_manager
        
        self.symbols = config_manager.get_symbols()
        self.market_making_params = config_manager.get_market_making_params()
        # Per-symbol parameter overrides, e.g. {"F": {"order_size": 20}}.
        get_overrides = getattr(config_manager, "get_symbol_overrides", None)
        self.symbol_overrides = get_overrides() if get_overrides else {}
        
        self.last_order_refresh = {symbol: 0 for symbol in self.symbols}
        # Mid price each symbol was last quoted around, for requote_threshold_bps.
        self.last_quoted_mid = {}
        # Position each symbol was last quoted with, to requote after a fill.
        self._quoted_position = {}
        # Per symbol: [mid it has been calm around, since when], for calm_seconds.
        self._calm = {}
        # Per-symbol volatility estimate: [last sample time, last sample mid,
        # EWMA of squared log return per second].
        self._vol = {}
    
    async def initialize(self):
        """Initialize the strategy"""
        self.market_data_service.register_callback(self.on_market_data_update)
        logger.info("Market making strategy initialized")
    
    async def on_market_data_update(self, symbol: str, data: dict):
        """Handle market data updates"""
        if symbol not in self.symbols:
            return
        self._update_volatility(symbol, data)
        unsettled = self._update_calm(symbol, data)
        if not getattr(self.risk_manager, "trading_allowed", True):
            return  # halted by a risk limit; don't requote
        
        current_time = int(self._now() * 1000)  # Milliseconds
        refresh_seconds = self.params(symbol)["order_refresh_seconds"]

        due = current_time - self.last_order_refresh.get(symbol, 0) > refresh_seconds * 1000
        if due or self._market_moved(symbol) or self._position_changed(symbol) or unsettled:
            # Set first, so a refresh that fails waits its turn instead of
            # retrying on every quote.
            self.last_order_refresh[symbol] = current_time
            await self.refresh_orders(symbol)

    def _update_calm(self, symbol: str, data: dict) -> bool:
        """Track how long the mid has stayed put; returns whether a move just ended a calm spell.

        A move is a quarter of the current spread away from where the calm
        began, so ordinary flicker in a wide market doesn't count.
        """
        needed = self.params(symbol).get("calm_seconds") or 0
        bid, ask = (data or {}).get("bid"), (data or {}).get("ask")
        if not needed or not bid or not ask:
            return False
        now, mid = self._now(), (bid + ask) / 2
        state = self._calm.get(symbol)
        if state is not None and abs(mid - state[0]) <= (ask - bid) / 4:
            return False
        self._calm[symbol] = [mid, now]
        return state is not None and now - state[1] >= needed

    def is_calm(self, symbol: str) -> bool:
        """Whether the mid has stayed put for calm_seconds (always true when that is off)."""
        needed = self.params(symbol).get("calm_seconds") or 0
        if not needed:
            return True
        state = self._calm.get(symbol)
        return state is not None and self._now() - state[1] >= needed

    def _position_changed(self, symbol: str) -> bool:
        """Whether a fill since the last quote calls for a new one right away.

        Without short selling, shares just bought have no sell order resting
        until the next requote.
        """
        if self.params(symbol).get("allow_short") or symbol not in self._quoted_position:
            return False
        return self.position_manager.get_position(symbol) != self._quoted_position[symbol]

    VOL_SAMPLE_SECONDS = 1.0
    VOL_HALFLIFE_SECONDS = 60.0

    def _update_volatility(self, symbol: str, data: dict):
        """Keep a running estimate of how fast `symbol`'s mid moves.

        The mid is sampled at most once a second (sampling every quote would
        mostly measure bid/ask flicker) and squared log returns per second are
        averaged with a one-minute half-life.
        """
        bid, ask = (data or {}).get("bid"), (data or {}).get("ask")
        if not bid or not ask or ask < bid:
            return
        now, mid = self._now(), (bid + ask) / 2
        state = self._vol.get(symbol)
        if state is None:
            self._vol[symbol] = [now, mid, None]
            return
        dt = now - state[0]
        if dt < self.VOL_SAMPLE_SECONDS:
            return
        rate = math.log(mid / state[1]) ** 2 / dt
        weight = 1 - 0.5 ** (dt / self.VOL_HALFLIFE_SECONDS)
        state[2] = rate if state[2] is None else state[2] + weight * (rate - state[2])
        state[0], state[1] = now, mid

    def volatility(self, symbol: str, horizon_seconds: float) -> float:
        """Expected size of a `horizon_seconds` mid move, as a fraction of price (0 until known)."""
        state = self._vol.get(symbol)
        if not state or state[2] is None:
            return 0.0
        return math.sqrt(state[2] * horizon_seconds)

    def _market_moved(self, symbol: str) -> bool:
        """Whether the mid has moved requote_threshold_bps since we last quoted.

        Resting quotes left behind by a move are what faster traders pick off,
        so a big enough move requotes right away instead of waiting out
        order_refresh_seconds.
        """
        threshold = self.params(symbol).get("requote_threshold_bps")
        last_mid = self.last_quoted_mid.get(symbol)
        if not threshold or not last_mid:
            return False
        data = self.market_data_service.get_market_data(symbol)
        if not data or not data.get("bid") or not data.get("ask"):
            return False
        mid = (data["bid"] + data["ask"]) / 2
        return abs(mid - last_mid) / last_mid * 10000 >= threshold

    def params(self, symbol: str = None) -> dict:
        """The market making parameters for `symbol`: the defaults plus its overrides."""
        overrides = self.symbol_overrides.get(symbol) if symbol else None
        return {**self.market_making_params, **overrides} if overrides else self.market_making_params

    def order_size(self, symbol: str, price: float) -> int:
        """Shares per order: order_notional dollars' worth if set, else order_size.

        Across a universe a fixed share count means wildly different risk (one
        share of a $1,000 stock vs a $3 one); a dollar size evens it out.
        """
        params = self.params(symbol)
        notional = params.get("order_notional") or 0
        if notional and price > 0:
            return max(1, int(notional / price))
        return params["order_size"]

    async def refresh_orders(self, symbol: str):
        market_data = self.market_data_service.get_market_data(symbol)
        if not market_data:
            logger.warning(f"No market data available for {symbol}")
            return

        max_age = self.params(symbol).get("max_quote_age_seconds")
        get_age = getattr(self.market_data_service, "get_quote_age", None)
        age = get_age(symbol) if get_age else None
        if max_age is not None and age is not None and age > max_age:
            logger.warning(f"Quote for {symbol} is {age:.0f}s old; not quoting")
            await self.order_manager.cancel_all_orders(symbol)
            return
        
        # Pick up fills on our resting orders first, so prices, sizes and risk
        # checks see the position as it is now.
        await self.order_manager.update_order_status(symbol)

        bid_price = market_data["bid"]
        ask_price = market_data["ask"]
        buy_price, sell_price = self.quote_prices(bid_price, ask_price,
                                                  self.position_manager.get_position(symbol),
                                                  market_data.get("bid_size"), market_data.get("ask_size"),
                                                  symbol=symbol)
        self.last_quoted_mid[symbol] = (bid_price + ask_price) / 2

        base_order_size = self.order_size(symbol, (bid_price + ask_price) / 2)
        current_position = self.position_manager.get_position(symbol)
        self._quoted_position[symbol] = current_position
        
        try:
            market_bias = self.risk_manager.get_market_bias() or 0
        except AttributeError:
            market_bias = 0
            logger.warning("Market bias not implemented in RiskManager, using 0")
        
        buy_size = base_order_size
        sell_size = base_order_size
        
        if current_position > 0:
            position_skew = min(abs(current_position) / (base_order_size * 10), 0.9)
            sell_size = int(base_order_size * (1 + position_skew))
            buy_size = int(base_order_size * (1 - position_skew))
        elif current_position < 0:
            position_skew = min(abs(current_position) / (base_order_size * 10), 0.9)
            buy_size = int(base_order_size * (1 + position_skew))
            sell_size = int(base_order_size * (1 - position_skew))
        
        if market_bias != 0:
            bias_skew = min(max(market_bias, -0.5), 0.5)
            if bias_skew < 0:
                sell_size = int(sell_size * (1 + abs(bias_skew)))
                buy_size = int(buy_size * (1 - abs(bias_skew)))
            else:
                buy_size = int(buy_size * (1 + bias_skew))
                sell_size = int(sell_size * (1 - bias_skew))
        
        buy_size = max(buy_size, 1)
        sell_size = max(sell_size, 1)

        if not self.params(symbol).get("allow_short"):
            # Alpaca rejects a short sale while a buy is open, and any order
            # that would take a position through zero.
            sell_size = min(sell_size, max(current_position, 0))
            if current_position < 0:
                buy_size = min(buy_size, -current_position)
        
        # In a market too tight to pay for the risk, or one that just moved,
        # only work off what we hold.
        min_spread = self.params(symbol).get("min_market_spread_bps") or 0
        if (ask_price - bid_price) / (ask_price + bid_price) * 2 * 10000 < min_spread or not self.is_calm(symbol):
            buy_size = min(buy_size, max(-current_position, 0))
            sell_size = min(sell_size, max(current_position, 0))

        # Pass market_data_service to check_position_limits
        buy_allowed, adjusted_buy_size = self.risk_manager.check_position_limits(symbol, buy_price, buy_size, self.market_data_service)
        sell_allowed, adjusted_sell_size = self.risk_manager.check_position_limits(symbol, sell_price, -sell_size, self.market_data_service)
        
        buy_qty = adjusted_buy_size if buy_allowed and adjusted_buy_size > 0 else 0
        sell_qty = abs(adjusted_sell_size) if sell_allowed and adjusted_sell_size < 0 else 0
        await self._replace_quotes(symbol, buy=(buy_qty, buy_price), sell=(sell_qty, sell_price))

        logger.info(f"Orders refreshed for {symbol}: Buy {buy_qty} @ ${buy_price:.2f}, "
                    f"Sell {sell_qty} @ ${sell_price:.2f}")

    def quote_prices(self, bid: float, ask: float, position: int,
                     bid_size: float = None, ask_size: float = None, symbol: str = None):
        """Our bid and ask for a market of bid/ask while holding `position` shares.

        Quotes sit `half_spread` either side of a reservation price: a fair
        value, shifted against our inventory by inventory_skew_bps per order_size
        shares held, so a long position quotes lower (selling sooner, buying
        later) and a short one higher. Prices round away from the reservation
        price onto the penny tick and never cross the market, so both orders
        rest on the book as maker orders.

        The fair value is the mid, or with ``microprice_weight`` > 0 the mid
        moved toward the side with less size showing: the size-weighted
        microprice ``(bid * ask_size + ask * bid_size) / (bid_size + ask_size)``
        is the usual short-term predictor of where the mid goes next, and
        quoting around it means our order on the side about to be run over
        is less aggressive. 1 uses the full microprice, 0 the plain mid.
        """
        params = self.params(symbol)
        tick = 0.01
        mid = (bid + ask) / 2
        spread = ask - bid

        weight = params.get("microprice_weight", 0)
        fair = mid
        if weight and bid_size and ask_size:
            microprice = (bid * ask_size + ask * bid_size) / (bid_size + ask_size)
            fair = mid + weight * (microprice - mid)

        min_half_spread = max(params["min_spread_bps"] / 10000 * mid, tick)
        # Wider in a fast market: at least vol_spread_factor times the move
        # expected over vol_horizon_seconds, the risk a fill carries while we
        # hold it.
        vol_factor = params.get("vol_spread_factor") or 0
        if vol_factor and symbol is not None:
            horizon = params.get("vol_horizon_seconds") or 10
            min_half_spread = max(min_half_spread, vol_factor * self.volatility(symbol, horizon) * mid)
        half_spread = max(spread * (1 - params["spread_factor"]) / 2, min_half_spread)

        lots = position / max(self.order_size(symbol, mid), 1)
        skew = lots * params.get("inventory_skew_bps", 0) / 10000 * mid
        reservation = fair - skew

        # The small epsilon keeps e.g. 99.2 from flooring to 99.19 through float error.
        buy = math.floor((reservation - half_spread) / tick + 1e-6) * tick
        sell = math.ceil((reservation + half_spread) / tick - 1e-6) * tick
        buy = min(buy, ask - tick)
        sell = max(sell, bid + tick)
        return round(buy, 2), round(sell, 2)

    async def _replace_quotes(self, symbol: str, buy=(0, 0.0), sell=(0, 0.0)):
        """Make our resting orders match the (quantity, price) wanted on each side.

        Both sides' old orders are cancelled before anything new is placed:
        after a jump the new buy can be priced above the old sell, which
        Alpaca rejects as a potential wash trade.
        """
        to_place = []
        for side, (quantity, price) in (("buy", buy), ("sell", sell)):
            if await self._clear_side(symbol, side, quantity, price) and quantity > 0:
                to_place.append((side, quantity, price))
        for side, quantity, price in to_place:
            try:
                await self.order_manager.place_limit_order(symbol, side, quantity, price)
            except Exception as e:
                # One rejected order must not stop the other side or other
                # symbols from being quoted; the next requote tries again.
                logger.warning(f"Not quoting the {side} side of {symbol} for now: {e}")

    async def _clear_side(self, symbol: str, side: str, quantity: int, price: float) -> bool:
        """Cancel resting `side` orders that aren't `quantity` @ `price`.

        Returns whether a new order is needed and safe to place. An order
        already resting at that price and size is left alone, so it keeps its
        place in the queue. If an old order can't be cancelled, no new one is
        placed until it is gone, so failing cancels can't pile up live orders
        on one side.
        """
        keep = None
        clear = True
        for order in self.order_manager.get_active_orders(symbol):
            if order["side"] != side:
                continue
            if (keep is None and quantity and order["price"] == price and order["quantity"] == quantity
                    and not order.get("cancel_requested")):
                keep = order
            elif await self.order_manager.cancel_order(order["id"]) is False:
                clear = False
        if not clear:
            logger.warning(f"Old {side} order for {symbol} is still open; not placing another yet")
        return clear and keep is None
