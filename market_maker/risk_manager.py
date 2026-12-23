import json
import logging
import os
from typing import Tuple, Optional
from datetime import datetime
import time
from market_maker.config_manager import ConfigManager
from market_maker.position_manager import PositionManager

logger = logging.getLogger("MarketMaker")

class RiskManager:
    """Manages risk parameters and enforces trading limits"""
    
    def __init__(self, config_manager: ConfigManager, position_manager: PositionManager, clock=None,
                 state_path: Optional[str] = None):
        """`state_path` is a file that keeps the day's P&L and any halt across
        restarts (live trading only; None keeps everything in memory)."""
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
        # Day P&L carried over from before a restart, used by the next baseline.
        self._carried_pnl = 0.0
        # Held positions with no price yet when the baseline was taken.
        self._unpriced = set()
        self.state_path = state_path
        self._saved_state = None
        if state_path:
            # Positions loaded from the broker carry P&L from before today.
            self._needs_day_baseline = True
            self._load_state()

    def _load_state(self):
        """Pick up today's P&L and halt from an earlier run on the same day."""
        try:
            with open(self.state_path, encoding="utf-8") as f:
                state = json.load(f)
            date, day_pnl, halted = state["date"], float(state["day_pnl"]), bool(state["halted"])
        except FileNotFoundError:
            return
        except (ValueError, KeyError, TypeError, OSError) as e:
            raise RuntimeError(f"Can't read today's risk state from {self.state_path} ({e!r}). "
                               "Delete the file to start with a fresh daily limit.") from e
        if date != self.last_reset.isoformat():
            return
        self._saved_state = state
        self._carried_pnl = day_pnl
        self.trading_allowed = not halted
        logger.info(f"Resuming today's P&L from an earlier run: ${day_pnl:.2f}")
        if halted:
            logger.warning("A daily P&L limit already stopped trading today, so it stays stopped until "
                           f"tomorrow. Delete {self.state_path} to override.")

    def _save_state(self, day_pnl: float):
        if not self.state_path:
            return
        state = {"date": self.last_reset.isoformat(), "day_pnl": round(day_pnl, 2),
                 "halted": not self.trading_allowed}
        if state == self._saved_state:
            return
        try:
            os.makedirs(os.path.dirname(self.state_path) or ".", exist_ok=True)
            # Replace in one step so a crash can't leave a half-written file.
            temp_path = f"{self.state_path}.tmp"
            with open(temp_path, "w", encoding="utf-8") as f:
                json.dump(state, f)
            os.replace(temp_path, self.state_path)
            self._saved_state = state
        except OSError as e:
            logger.error(f"Couldn't save risk state to {self.state_path}, will retry: {e}")

    def _update_day_baseline(self, market_data_service, cumulative_pnl: float):
        """Set the cumulative P&L that counts as zero for today.

        A held position only shows its P&L once a quote arrives. If that is
        after the baseline was taken, what it shows then was made earlier, so
        it moves into the baseline instead of counting as today's.
        """
        positions = self.position_manager.positions
        if self._needs_day_baseline:
            self.day_start_pnl = cumulative_pnl - self._carried_pnl
            self._carried_pnl = 0.0
            self._needs_day_baseline = False
            self._unpriced = {s for s in positions if not market_data_service.get_current_price(s)}
            return
        for symbol in list(self._unpriced):
            price = market_data_service.get_current_price(symbol)
            if price:
                self.day_start_pnl += self.position_manager.get_unrealized_pnl(symbol, price)
            if price or symbol not in positions:
                self._unpriced.discard(symbol)
    
    def check_position_limits(self, symbol: str, price: float, quantity: int, market_data_service=None) -> Tuple[bool, int]:
        """Check if a trade would exceed position limits
        Returns (allowed, adjusted_quantity)
        """
        if not self.trading_allowed:
            return False, 0
        if not quantity:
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
            room = max_position - total_position_value
            adjusted_qty = max(int(room / price), 1) if room > 0 else 0
            if quantity < 0:
                adjusted_qty = -adjusted_qty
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
        self._update_day_baseline(market_data_service, cumulative_pnl)
        total_pnl = cumulative_pnl - self.day_start_pnl
        allowed = self._check_pnl_limits(total_pnl)
        self._save_state(total_pnl)
        return allowed

    def _check_pnl_limits(self, total_pnl: float) -> bool:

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
            self._carried_pnl = 0.0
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