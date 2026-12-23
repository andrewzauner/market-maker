import asyncio
import logging
import os
import sys
from market_maker.config_manager import ConfigManager
from market_maker.position_manager import PositionManager
from market_maker.market_data_service import MarketDataService
from market_maker.order_manager import AlpacaTradingClient, OrderManager
from market_maker.risk_manager import RiskManager
from market_maker.strategy import MarketMakingStrategy
from market_maker.runtime import run_risk_checks, shutdown
from time import time

# Custom formatter to include mode
class ModeFormatter(logging.Formatter):
    def __init__(self, fmt, debug_mode):
        super().__init__(fmt)
        self.debug_mode = debug_mode

    def format(self, record):
        record.mode = "DEBUG" if self.debug_mode else "LIVE"
        return super().format(record)

# Setup logging with mode
def setup_logging(debug_mode):
    formatter = ModeFormatter(
        fmt='%(asctime)s - %(mode)s - %(name)s - %(levelname)s - %(message)s',
        debug_mode=debug_mode
    )
    logging.basicConfig(
        level=logging.INFO,
        handlers=[
            logging.FileHandler("logs/market_maker.log"),  # Relative path for Windows
            logging.StreamHandler()
        ]
    )
    for handler in logging.getLogger().handlers:
        handler.setFormatter(formatter)

logger = logging.getLogger("MarketMaker")


async def connect_live(api_config, client=None):
    """Clear orders left by an earlier run, then load the account.

    In that order, so a leftover order can't fill after positions are read.
    Raises if either fails: the bot must not trade from a wrong starting state.
    """
    try:
        client = client or AlpacaTradingClient(api_config)
        await client.cancel_leftover_orders()
    except Exception as e:
        raise RuntimeError(f"Couldn't check Alpaca for orders left by an earlier run: {e}") from e
    return client, PositionManager(api_config, client=client.client)


def apply_broker_rules(config_manager):
    """Turn off strategy features the live broker would reject.

    Alpaca refuses a short sale while a buy is open and any sell larger than
    the position, so two-sided quoting from flat can't work there.
    """
    if config_manager.get_api_config()["provider"].lower() != "alpaca":
        return
    params = config_manager.config["market_making"]
    sections = [params, *config_manager.config.get("symbol_overrides", {}).values()]
    if any(s.get("allow_short") for s in sections):
        logger.warning("Alpaca doesn't accept two-sided quotes from flat: buying first, selling only shares held")
        for section in sections:
            section["allow_short"] = False


def risk_state_path(api_config):
    account = "paper" if api_config.get("paper_trading", True) else "live"
    return os.path.join("data", f"risk_state_{account}.json")


async def main():
    config_manager = ConfigManager()
    debug = config_manager.get_debug_mode()
    setup_logging(debug)

    api_config = config_manager.get_api_config()
    symbols = config_manager.get_symbols()

    if debug:
        client, state_path = None, None
        position_manager = PositionManager({**api_config, "debug": True})
    else:
        apply_broker_rules(config_manager)
        state_path = risk_state_path(api_config)
        client, position_manager = await connect_live({**api_config, "debug": False})
    market_data_service = MarketDataService(api_config, symbols, debug=debug)
    # In debug mode the simulated broker watches these quotes to decide when orders fill.
    order_manager = OrderManager(api_config, position_manager, debug=debug, client=client,
                                 market_data=market_data_service)

    risk_manager = RiskManager(config_manager, position_manager, state_path=state_path)
    strategy = MarketMakingStrategy(config_manager, market_data_service, position_manager, order_manager, risk_manager)

    await strategy.initialize()
    market_data_task = asyncio.create_task(market_data_service.connect())

    logger.info(f"Market maker started{' in debug mode' if debug else ''}")
    last_log_time = time()
    log_interval = 60
    max_quote_age = config_manager.get_market_making_params()["max_quote_age_seconds"]

    try:
        while True:
            try:
                await run_risk_checks(order_manager, risk_manager, market_data_service, max_quote_age)

                current_time = time()
                if current_time - last_log_time >= log_interval:
                    positions = {symbol: position_manager.get_position(symbol) for symbol in symbols}
                    logger.info(f"Current Positions: {positions}")
                    active_orders = order_manager.get_active_orders()
                    buys = [o for o in active_orders if o["side"] == "buy"]
                    sells = [o for o in active_orders if o["side"] == "sell"]
                    logger.info(f"Recent Buys: {len(buys)} orders - {buys}")
                    logger.info(f"Recent Sells: {len(sells)} orders - {sells}")
                    pnl = position_manager.get_total_pnl(market_data_service)
                    logger.info(f"Current P&L: ${pnl:.2f}")
                    last_log_time = current_time

                await asyncio.sleep(1)
            except asyncio.CancelledError:
                raise
            except Exception as e:
                logger.error(f"Error in main loop: {e}")
                await asyncio.sleep(5)
    finally:
        # Runs on Ctrl+C (asyncio.run cancels this task) or any fatal error,
        # so quotes are never left resting at the broker unattended.
        await shutdown(order_manager, market_data_service, market_data_task)


if __name__ == "__main__":
    os.makedirs("logs", exist_ok=True)
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
    except Exception as e:
        logger.critical(f"Market maker stopped: {e}", exc_info=not isinstance(e, RuntimeError))
        sys.exit(1)
