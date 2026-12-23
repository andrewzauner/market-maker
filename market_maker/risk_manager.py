import logging
from typing import Tuple, Optional
from datetime import datetime
import time
from market_maker.config_manager import ConfigManager
from market_maker.position_manager import PositionManager

logger = logging.getLogger("MarketMaker")

class RiskManager:
    """Manages risk parameters and enforces trading limits"""
    
    def __init__(self, config_manager: ConfigManager, position_manager: PositionManager, clock=None):
        self.config_manager = config_manager
        # Zero-arg callable returning epoch seconds; backtests pass a replay clock
        # so the daily P&L reset follows replayed dates.
        self._now = clock or (lambda: time.time())
        self.position_manager = position_manager
        self.risk_params = config_manager.get_risk_parameters()
        self.trading_allowed = True
        self.daily_high_pnl = float('-inf')
        self.daily_low_pnl = float('inf')
        self.market_bias_adjustment = 0.0
        self.last_reset = self._today()
        # Cumulative P&L at the start of the current day; the daily loss/profit
        # limits apply to P&L since then, not since the bot started.
        self.day_start_pnl = 0.0
        self._needs_day_baseline = False
        self.last_spy_price = None  # For market bias tracking
    
    def check_position_limits(self, symbol: str, price: float, quantity: int, market_data_service=None) -> Tuple[bool, int]:
        """Check if a trade would exceed position limits
        Returns (allowed, adjusted_quantity)
        """
        if not self.trading_allowed:
            return False, 0
        
        current_position = self.position_manager.get_position(symbol)
        new_position = current_position + quantity
        if current_position * quantity < 0 and abs(quantity) <= abs(current_position):
            # Purely reduces a position, so no size limit may block it.
            return True, quantity
        position_value = abs(new_position * price)
        
        max_per_symbol = self.risk_params["max_position_per_symbol"]
        if position_value > max_per_symbol:
            max_qty = int(max_per_symbol / price)
            if quantity > 0:
                adjusted_qty = max(0, max_qty - current_position)
            else:
                adjusted_qty = min(0, -max_qty - current_position)
            if adjusted_qty == 0:
                logger.warning(f"Trade rejected: Symbol position limit reached for {symbol}")
                return False, 0
            logger.warning(f"Trade adjusted: Symbol position limit would be exceeded for {symbol}. Adjusted from {quantity} to {adjusted_qty}")
            return True, adjusted_qty
        
        total_position_value = self.position_manager.get_total_position_value(market_data_service) or 0  # Pass market_data_service
        total_with_new = total_position_value + abs(quantity * price)
        
        max_position = self.risk_params["max_position_size"]
        if total_with_new > max_position:
            scale_factor = (max_position - total_position_value) / (quantity * price)
            adjusted_qty = int(quantity * scale_factor)
            if adjusted_qty == 0 and scale_factor > 0:
                adjusted_qty = 1 if quantity > 0 else -1
            if adjusted_qty == 0:
                logger.warning(f"Trade rejected: Total position limit would be exceeded")
                return False, 0
            logger.warning(f"Trade adjusted: Total position limit would be exceeded. Adjusted from {quantity} to {adjusted_qty}")
            return True, adjusted_qty
        
        if not self.config_manager.get_market_making_params().get("allow_short"):
            # A long-only book is always 100% net long, so a long/short balance
            # limit would block every buy after the first.
            return True, quantity

        current_bias = self.position_manager.get_exposure_bias()
        bias_adjustment = self.market_bias_adjustment
        max_skew = self.risk_params["max_inventory_skew"]
        target_bias_range = (-max_skew + bias_adjustment, max_skew + bias_adjustment)
        
        position_delta = quantity * price
        long_value = self.position_manager.long_exposure
        short_value = self.position_manager.short_exposure
        
        if quantity > 0:
            new_long = long_value + position_delta
            new_short = short_value
        else:
            new_long = long_value
            new_short = short_value + abs(position_delta)
        
        total_exposure = new_long + new_short
        if long_value == 0 and short_value == 0:
            logger.info(f"Allowing initial trade for {symbol} as no exposure exists")
            return True, quantity
        
        new_bias = (new_long - new_short) / total_exposure
        if new_bias < target_bias_range[0] or new_bias > target_bias_range[1]:
            logger.warning(f"Trade rejected: Would exceed target bias range {target_bias_range}. Current: {current_bias:.2f}, New would be: {new_bias:.2f}")
            return False, 0
        
        return True, quantity
    
    def update_pnl_limits(self, market_data_service) -> bool:
        """Update P&L tracking and check limits
        Returns whether trading should continue
        """
        cumulative_pnl = self.position_manager.get_total_pnl(market_data_service)
        if self._needs_day_baseline:
            # First check of a new day: today's P&L is measured from here.
            self.day_start_pnl = cumulative_pnl
            self._needs_day_baseline = False
        total_pnl = cumulative_pnl - self.day_start_pnl

        # Update daily high/low
        self.daily_high_pnl = max(self.daily_high_pnl, total_pnl)
        self.daily_low_pnl = min(self.daily_low_pnl, total_pnl)
        
        # Check max daily loss
        max_loss = self.risk_params["max_daily_loss"]
        if total_pnl < -max_loss:
            if self.trading_allowed:
                logger.warning(f"Trading stopped: Max daily loss reached (${total_pnl:.2f})")
                self.trading_allowed = False
            return False
        
        # Check max daily profit
        max_profit = self.risk_params["max_daily_profit"]
        if total_pnl > max_profit:
            if self.trading_allowed:
                logger.warning(f"Trading stopped: Max daily profit reached (${total_pnl:.2f})")
                self.trading_allowed = False
            return False
        
        return self.trading_allowed
    
    def check_daily_reset(self):
        """Reset daily P&L limits if new day"""
        current_date = self._today()
        if current_date != self.last_reset:
            self.daily_high_pnl = float('-inf')
            self.daily_low_pnl = float('inf')
            self.trading_allowed = True
            self._needs_day_baseline = True
            self.last_reset = current_date
            logger.info("Daily P&L limits reset")
    
    def _today(self):
        return datetime.fromtimestamp(self._now()).date()

    def update_market_bias(self, market_data_service):
        """Update market bias based on SPY movement"""
        if market_data_service is None:
                logger.warning("Market data service is None, skipping bias update")
                return
        spy_price = market_data_service.get_current_price("SPY")
        if spy_price and self.last_spy_price is not None:
            change = (spy_price - self.last_spy_price) / self.last_spy_price
            threshold = self.config_manager.get_market_making_params()["market_bias_threshold"]
            max_adjust = self.config_manager.get_market_making_params()["max_bias_adjustment"]
            self.market_bias_adjustment = min(max(change / threshold, -max_adjust), max_adjust)
            logger.debug(f"Market bias updated: {self.market_bias_adjustment:.4f} based on SPY change: {change:.4f}")
        self.last_spy_price = spy_price or self.last_spy_price
    
    def get_market_bias(self) -> float:
        """Get the current market bias adjustment"""
        return self.market_bias_adjustment