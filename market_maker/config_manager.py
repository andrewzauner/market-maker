import logging
import json
from typing import List, Dict, Any
import copy
import os

logger = logging.getLogger("MarketMaker")  # Use existing logger


def deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """Recursively merge `override` into a copy of `base`.

    Nested dicts are merged key by key, so a config file that sets only
    `risk_parameters.max_daily_loss` keeps every other default risk parameter.
    Non-dict values (including lists such as `symbols`) are replaced.
    """
    result = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result

class ConfigManager:
    """Handles configuration and parameters for the market maker"""
    
    DEFAULT_CONFIG = {
        "debug": False,
        "symbols": ["AAPL", "MSFT", "GOOGL", "AMZN", "META", "TSLA", "NVDA", "BRK.B", "JPM", "JNJ"],
        "api": {
            "provider": "alpaca",
            "key": "YOUR_API_KEY",
            "secret": "YOUR_API_SECRET",
            "paper_trading": True,
            # Live quote feed: "iex" (free plan) or "sip" (paid, consolidated).
            "data_feed": "iex"
        },
        "account": {
            # Capital a backtest or replay starts with. Returns are measured
            # against it; the dollar limits in risk_parameters are what cap
            # orders. Live trading uses your Alpaca account's real equity.
            "starting_bankroll": 25000
        },
        "costs": {
            # What backtests charge for each fill: "none", "ibkr_tiered" or
            # "ibkr_fixed" (see costs.py). Live trading ignores this section.
            "commission_plan": "none",
            # Dollars per share the exchange pays for adding liquidity and
            # charges for taking it; only the tiered plan passes these on.
            "maker_rebate": 0.0,
            "taker_fee": 0.003
        },
        "risk_parameters": {
            # Dollar limits. Per-symbol must exceed one share's price or every
            # order is rejected.
            "max_position_size": 10000,
            "max_position_per_symbol": 1000,
            "max_daily_loss": 500,
            "max_daily_profit": 1000,
            "max_inventory_skew": 0.3
        },
        "market_making": {
            "spread_factor": 0.1,
            "order_size": 1,
            # Quote both sides whatever the position, selling short when flat.
            # Off: buy first and sell only shares already held. Forced off when
            # trading live on Alpaca, which rejects orders that need this.
            "allow_short": True,
            "order_refresh_seconds": 30,
            "min_spread_bps": 5,
            # Open positions only while the market's own bid-ask spread is at
            # least this wide; below it, just work off inventory (0 = off).
            "min_market_spread_bps": 0,
            # Open positions only after the mid has stayed put this long (a
            # quarter-spread move restarts the wait); quotes placed right
            # after a move are the ones that get picked off (0 = off).
            "calm_seconds": 0,
            "market_bias_threshold": 0.005,
            "max_bias_adjustment": 0.2,
            # Shift both quotes against inventory by this many bps of price per
            # order_size shares held (0 = off).
            "inventory_skew_bps": 0,
            # Requote immediately when the mid moves this many bps (0 = off:
            # only every order_refresh_seconds).
            "requote_threshold_bps": 0,
            # Blend of the size-weighted microprice into the mid used as fair
            # value: 0 = plain mid, 1 = full microprice.
            "microprice_weight": 0,
            # Size each order as this many dollars of stock instead of
            # order_size shares (0 = off), so a universe of $3 and $1,000
            # stocks carries comparable risk per order.
            "order_notional": 0,
            # Keep the half-spread at least this many times the mid move
            # expected over vol_horizon_seconds (a running estimate per
            # symbol), so quotes widen when the price moves fast (0 = off).
            "vol_spread_factor": 0,
            "vol_horizon_seconds": 10,
            # Cancel a symbol's orders when no valid quote has arrived for this long.
            "max_quote_age_seconds": 15
        },
        # Per-symbol market_making overrides, e.g. {"F": {"min_spread_bps": 10}}.
        "symbol_overrides": {}
    }
    
    def __init__(self, config_file: str = "config.json"):
        self.config_file = config_file
        self.config = self._load_config()
    
    @classmethod
    def from_dict(cls, overrides: Dict[str, Any]) -> "ConfigManager":
        """A config held only in memory: the defaults merged with `overrides`.

        Nothing is read from or written to disk, which is what batch backtests
        running in many processes at once need.
        """
        manager = cls.__new__(cls)
        manager.config_file = None
        manager.config = deep_merge(cls.DEFAULT_CONFIG, overrides)
        return manager

    def _load_config(self) -> Dict[str, Any]:
        """Load configuration from JSON file or environment variables"""
        # Deep copy so env-var overrides below never mutate the class-level defaults.
        config = copy.deepcopy(self.DEFAULT_CONFIG)
        try:
            if os.path.exists(self.config_file):
                with open(self.config_file, 'r') as f:
                    file_config = json.load(f)
                config = deep_merge(config, file_config)
                logger.info(f"Configuration loaded from {self.config_file}")
            else:
                logger.warning(f"Config file {self.config_file} not found.")
                self._save_config(config)
        except Exception as e:
            logger.error(f"Error loading config file: {e}. Using defaults.")
        
        env_debug = os.getenv("MARKET_MAKER_DEBUG")
        if env_debug is not None:
            config["debug"] = env_debug.lower() == "true"
            logger.info(f"Debug mode overridden by environment variable: {config['debug']}")

        env_key = os.getenv("MARKET_MAKER_API_KEY")
        env_secret = os.getenv("MARKET_MAKER_API_SECRET")
        if env_key:
            config["api"]["key"] = env_key
        if env_secret:
            config["api"]["secret"] = env_secret
        if env_key or env_secret:
            logger.info("API credentials overridden by environment variables")

        return config
    
    def _save_config(self, config: Dict[str, Any]) -> None:
        """Save configuration to file"""
        if self.config_file is None:
            return  # in-memory config (from_dict)
        try:
            with open(self.config_file, 'w') as f:
                json.dump(config, f, indent=4)
            logger.info(f"Configuration saved to {self.config_file}")
        except Exception as e:
            logger.error(f"Error saving config: {e}")
    
    def get_symbols(self) -> List[str]:
        return self.config["symbols"]
    
    def get_api_config(self) -> Dict[str, Any]:
        return self.config["api"]
    
    def get_risk_parameters(self) -> Dict[str, Any]:
        return self.config["risk_parameters"]
    
    def get_market_making_params(self) -> Dict[str, Any]:
        return self.config["market_making"]
    
    def get_account(self) -> Dict[str, Any]:
        return self.config.get("account") or {}

    def get_symbol_overrides(self) -> Dict[str, Dict[str, Any]]:
        return self.config.get("symbol_overrides") or {}

    def get_debug_mode(self) -> bool:
        return self.config["debug"]
    
    def update_config(self, new_config: Dict[str, Any]) -> None:
        self.config = deep_merge(self.config, new_config)
        self._save_config(self.config)
        logger.info("Configuration updated")