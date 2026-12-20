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
        
        self.last_order_refresh = {symbol: 0 for symbol in self.symbols}
        # Mid price each symbol was last quoted around, for requote_threshold_bps.
        self.last_quoted_mid = {}
    
    async def initialize(self):
        """Initialize the strategy"""
        self.market_data_service.register_callback(self.on_market_data_update)
        logger.info("Market making strategy initialized")
    
    async def on_market_data_update(self, symbol: str, data: dict):
        """Handle market data updates"""
        if symbol not in self.symbols:
            return
        if not getattr(self.risk_manager, "trading_allowed", True):
            return  # halted by a risk limit; don't requote
        
        current_time = int(self._now() * 1000)  # Milliseconds
        refresh_seconds = self.market_making_params["order_refresh_seconds"]

        due = current_time - self.last_order_refresh.get(symbol, 0) > refresh_seconds * 1000
        if due or self._market_moved(symbol):
            await self.refresh_orders(symbol)
            self.last_order_refresh[symbol] = current_time

    def _market_moved(self, symbol: str) -> bool:
        """Whether the mid has moved requote_threshold_bps since we last quoted.

        Resting quotes left behind by a move are what faster traders pick off,
        so a big enough move requotes right away instead of waiting out
        order_refresh_seconds.
        """
        threshold = self.market_making_params.get("requote_threshold_bps")
        last_mid = self.last_quoted_mid.get(symbol)
        if not threshold or not last_mid:
            return False
        data = self.market_data_service.get_market_data(symbol)
        if not data or not data.get("bid") or not data.get("ask"):
            return False
        mid = (data["bid"] + data["ask"]) / 2
        return abs(mid - last_mid) / last_mid * 10000 >= threshold

    async def refresh_orders(self, symbol: str):
        market_data = self.market_data_service.get_market_data(symbol)
        if not market_data:
            logger.warning(f"No market data available for {symbol}")
            return

        max_age = self.market_making_params.get("max_quote_age_seconds")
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
                                                  market_data.get("bid_size"), market_data.get("ask_size"))
        self.last_quoted_mid[symbol] = (bid_price + ask_price) / 2

        base_order_size = self.market_making_params["order_size"]
        current_position = self.position_manager.get_position(symbol)
        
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
        
        # Pass market_data_service to check_position_limits
        buy_allowed, adjusted_buy_size = self.risk_manager.check_position_limits(symbol, buy_price, buy_size, self.market_data_service)
        sell_allowed, adjusted_sell_size = self.risk_manager.check_position_limits(symbol, sell_price, -sell_size, self.market_data_service)
        
        buy_qty = adjusted_buy_size if buy_allowed and adjusted_buy_size > 0 else 0
        sell_qty = abs(adjusted_sell_size) if sell_allowed and adjusted_sell_size < 0 else 0
        await self._replace_side(symbol, "buy", buy_qty, buy_price)
        await self._replace_side(symbol, "sell", sell_qty, sell_price)

        logger.info(f"Orders refreshed for {symbol}: Buy {buy_qty} @ ${buy_price:.2f}, "
                    f"Sell {sell_qty} @ ${sell_price:.2f}")

    def quote_prices(self, bid: float, ask: float, position: int,
                     bid_size: float = None, ask_size: float = None):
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
        params = self.market_making_params
        tick = 0.01
        mid = (bid + ask) / 2
        spread = ask - bid

        weight = params.get("microprice_weight", 0)
        fair = mid
        if weight and bid_size and ask_size:
            microprice = (bid * ask_size + ask * bid_size) / (bid_size + ask_size)
            fair = mid + weight * (microprice - mid)

        min_half_spread = max(params["min_spread_bps"] / 10000 * mid, tick)
        half_spread = max(spread * (1 - params["spread_factor"]) / 2, min_half_spread)

        lots = position / max(params["order_size"], 1)
        skew = lots * params.get("inventory_skew_bps", 0) / 10000 * mid
        reservation = fair - skew

        # The small epsilon keeps e.g. 99.2 from flooring to 99.19 through float error.
        buy = math.floor((reservation - half_spread) / tick + 1e-6) * tick
        sell = math.ceil((reservation + half_spread) / tick - 1e-6) * tick
        buy = min(buy, ask - tick)
        sell = max(sell, bid + tick)
        return round(buy, 2), round(sell, 2)

    async def _replace_side(self, symbol: str, side: str, quantity: int, price: float):
        """Make our resting `side` order `quantity` @ `price`.

        An order already resting at that price and size is left alone, so it
        keeps its place in the queue; anything else on that side is cancelled.
        """
        keep = None
        for order in self.order_manager.get_active_orders(symbol):
            if order["side"] != side:
                continue
            if keep is None and quantity and order["price"] == price and order["quantity"] == quantity:
                keep = order
            else:
                await self.order_manager.cancel_order(order["id"])
        if keep is None and quantity > 0:
            await self.order_manager.place_limit_order(symbol, side, quantity, price)
