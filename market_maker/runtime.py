"""Housekeeping shared by the live loop (main.py) and the backtester."""

import asyncio
import logging
import time

logger = logging.getLogger("MarketMaker")


async def cancel_stale_orders(order_manager, market_data_service, max_quote_age: float):
    """Cancel resting orders for any symbol whose quotes have stopped arriving.

    The strategy only requotes when a new quote comes in, so if the feed dies
    (disconnect, halted symbol) orders would otherwise rest at old prices.
    """
    symbols = {o["symbol"] for o in order_manager.get_active_orders()}
    for symbol in sorted(symbols):
        age = market_data_service.get_quote_age(symbol)
        if age is None or age > max_quote_age:
            logger.warning(f"No fresh quote for {symbol} ({'never' if age is None else f'{age:.0f}s ago'}); cancelling its orders")
            await order_manager.cancel_all_orders(symbol)


async def run_risk_checks(order_manager, risk_manager, market_data_service,
                          max_quote_age: float = None) -> bool:
    """One pass of fill/risk bookkeeping. Returns whether trading is allowed.

    If a risk limit has halted trading, every resting order is cancelled so
    nothing keeps filling after the stop.
    """
    await order_manager.update_order_status()
    risk_manager.check_daily_reset()
    trading_allowed = risk_manager.update_pnl_limits(market_data_service)
    risk_manager.update_market_bias(market_data_service)

    if not trading_allowed and order_manager.get_active_orders():
        logger.warning("Trading halted by risk limits: cancelling all open orders")
        await order_manager.cancel_all_orders()
    elif max_quote_age is not None:
        await cancel_stale_orders(order_manager, market_data_service, max_quote_age)
    return trading_allowed


async def shutdown(order_manager, market_data_service, market_data_task=None,
                   timeout: float = 15, poll_seconds: float = 0.5):
    """Cancel every order the bot placed and stop market data.

    Keeps retrying until the broker confirms every order is finished, for up to
    `timeout` seconds, then logs whatever may still be live.
    """
    logger.info("Shutting down: cancelling all open orders")
    order_manager.stop_accepting_orders()
    deadline = time.monotonic() + timeout
    try:
        while order_manager.has_open_orders():
            await order_manager.cancel_all_orders()
            if not order_manager.has_open_orders():
                break
            if time.monotonic() >= deadline:
                left = [f"{o['side']} {o['quantity']} {o['symbol']} @ ${o['price']:.2f} (id {o['id']})"
                        for o in order_manager.get_active_orders()]
                logger.error("Orders may still be live at the broker, check them there: "
                             + (", ".join(left) or "a submission that never got an answer"))
                break
            await asyncio.sleep(poll_seconds)
    except Exception as e:
        logger.error(f"Error cancelling orders during shutdown: {e}")
    finally:
        market_data_service.stop()
        if market_data_task is not None:
            market_data_task.cancel()
