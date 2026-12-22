import logging
import websockets
from typing import List, Optional, Callable
import json
import asyncio
from abc import ABC, abstractmethod
import random
import re
import time
from datetime import datetime

logger = logging.getLogger("MarketMaker")  # Use existing logger

# Abstract Market Data Source Interface
class MarketDataSource(ABC):
    @abstractmethod
    async def connect(self, symbols: List[str], callback: Callable): pass
    
    @abstractmethod
    def stop(self): pass

def parse_alpaca_timestamp(value) -> float:
    """Convert an Alpaca stream timestamp to epoch seconds.

    The JSON stream sends RFC 3339 strings with up to nanosecond precision,
    e.g. "2024-03-14T15:51:44.208123456Z", which datetime can't parse directly.
    Integer nanoseconds (as in the msgpack encoding) are accepted too.
    """
    if value is None or value == "":
        return time.time()
    if isinstance(value, (int, float)):
        return float(value) / 1e9 if value > 1e12 else float(value)
    text = str(value).strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    # Trim fractional seconds to microseconds, which is all datetime supports.
    match = re.match(r"^(.*T\d{2}:\d{2}:\d{2})(?:\.(\d+))?(.*)$", text)
    if match:
        base, frac, tz = match.groups()
        text = base + ("." + frac[:6].ljust(6, "0") if frac else "") + tz
    return datetime.fromisoformat(text).timestamp()


class AlpacaAuthError(Exception):
    """Alpaca rejected the stream credentials; retrying won't help."""


class AlpacaMarketDataSource(MarketDataSource):
    # IEX is the only real-time feed on Alpaca's free plan: one exchange's book,
    # usually wider than the consolidated (SIP) quote. SIP needs a paid plan.
    FEEDS = ("iex", "sip")
    SOCKET_URL = "wss://stream.data.alpaca.markets/v2/{feed}"

    def __init__(self, api_config: dict, connect_fn=None, initial_backoff: float = 1.0,
                 max_backoff: float = 60.0):
        self.api_config = api_config
        self.feed = (api_config.get("data_feed") or "iex").lower()
        if self.feed not in self.FEEDS:
            raise ValueError(f"api.data_feed must be one of {self.FEEDS}, not {self.feed!r}")
        self.websocket = None
        self.running = False
        # Injectable for tests; defaults to websockets.connect.
        self._connect_fn = connect_fn or websockets.connect
        self.initial_backoff = initial_backoff
        self.max_backoff = max_backoff

    @staticmethod
    def parse_quote(item: dict) -> dict:
        return {
            "bid": float(item.get("bp") or 0),
            "ask": float(item.get("ap") or 0),
            "bid_size": int(item.get("bs") or 0),
            "ask_size": int(item.get("as") or 0),
            "timestamp": parse_alpaca_timestamp(item.get("t")),
        }

    async def connect(self, symbols: List[str], callback: Callable):
        """Stream quotes, reconnecting with exponential backoff until stop() is called."""
        self.running = True
        backoff = self.initial_backoff
        while self.running:
            try:
                await self._run_session(symbols, callback)
                backoff = self.initial_backoff  # clean session end: reconnect promptly
            except AlpacaAuthError as e:
                logger.error(f"Alpaca market data authentication failed, not retrying: {e}")
                self.running = False
                return
            except asyncio.CancelledError:
                raise
            except Exception as e:
                logger.error(f"Market data websocket error: {e}")
            if not self.running:
                break
            logger.warning(f"Market data disconnected; reconnecting in {backoff:.0f}s")
            await asyncio.sleep(backoff)
            backoff = min(backoff * 2, self.max_backoff)

    async def _run_session(self, symbols: List[str], callback: Callable):
        async with self._connect_fn(self.SOCKET_URL.format(feed=self.feed)) as ws:
            self.websocket = ws
            await ws.recv()  # [{"T":"success","msg":"connected"}]
            await ws.send(json.dumps({
                "action": "auth", "key": self.api_config["key"], "secret": self.api_config["secret"],
            }))
            auth_reply = json.loads(await ws.recv())
            if not any(m.get("T") == "success" and m.get("msg") == "authenticated" for m in auth_reply):
                raise AlpacaAuthError(auth_reply)
            await ws.send(json.dumps({"action": "subscribe", "quotes": symbols}))
            logger.info(f"Subscribed to Alpaca quotes for {symbols}")

            while self.running:
                # A closed connection raises here and ends the session, so
                # connect() can reconnect instead of spinning on a dead socket.
                message = await ws.recv()
                try:
                    data = json.loads(message)
                except ValueError:
                    logger.error(f"Unparseable market data message: {message!r}")
                    continue
                for item in data if isinstance(data, list) else [data]:
                    kind = item.get("T")
                    if kind == "error":
                        logger.error(f"Alpaca stream error: {item}")
                    elif kind == "q" and item.get("S") in symbols:
                        try:
                            quote = self.parse_quote(item)
                        except (TypeError, ValueError) as e:
                            logger.error(f"Bad quote {item}: {e}")
                            continue
                        await callback(item["S"], quote)

    def stop(self):
        self.running = False


class SimulatedMarketDataSource(MarketDataSource):
    def __init__(self):
        self.running = False
        self.initial_prices = {}
        self.trends = {}  # Symbol -> trend direction (1 up, -1 down)

    async def connect(self, symbols: List[str], callback: Callable):
        self.running = True
        for symbol in symbols:
            self.initial_prices[symbol] = random.uniform(100, 200)
            self.trends[symbol] = random.choice([1, -1])  # Random initial trend
        
        while self.running:
            try:
                for symbol in symbols:
                    price = self.initial_prices[symbol]
                    # Simulate trend with noise
                    trend_move = self.trends[symbol] * random.uniform(0.05, 0.2)  # Trend component
                    noise = random.uniform(-0.1, 0.1)  # Random noise
                    price += trend_move + noise
                    # Occasionally reverse trend
                    if random.random() < 0.05:  # 5% chance per update
                        self.trends[symbol] *= -1
                    self.initial_prices[symbol] = max(price, 1.0)  # Prevent negative prices
                    
                    spread = random.uniform(0.05, 0.15)  # Wider spread for realism
                    quote = {
                        "bid": price - spread / 2,
                        "ask": price + spread / 2,
                        "bid_size": random.randint(10, 100),
                        "ask_size": random.randint(10, 100),
                        "timestamp": time.time()
                    }
                    await callback(symbol, quote)
                await asyncio.sleep(1)  # Update every second
            except Exception as e:
                logger.error(f"Error in simulated data loop: {e}")
                await asyncio.sleep(5)

    def stop(self):
        self.running = False

class MarketDataService:
    """Handles real-time market data"""
    
    def __init__(self, api_config: dict, symbols: List[str], debug: bool = False, clock=None):
        self.api_config = api_config
        # Zero-arg callable returning epoch seconds; backtests pass a replay clock.
        self._now = clock or (lambda: time.time())
        self.symbols = symbols[:]
        self.market_data = {}
        self.last_received = {}  # symbol -> local time the last valid quote arrived
        self.running = False
        self.callbacks = []
        
        if "SPY" not in self.symbols:
            self.symbols.append("SPY")
        
        self.data_source = SimulatedMarketDataSource() if debug else AlpacaMarketDataSource(api_config)
    
    async def connect(self):
        self.running = True
        await self.data_source.connect(self.symbols, self._process_message)
    
    @staticmethod
    def is_valid_quote(quote: dict) -> bool:
        """A usable two-sided quote: both sides positive and not crossed.

        Feeds like IEX regularly report one side as 0, which would otherwise
        produce a mid price half the real one.
        """
        bid, ask = quote.get("bid") or 0, quote.get("ask") or 0
        return bid > 0 and ask > 0 and ask >= bid

    def get_quote_age(self, symbol: str) -> Optional[float]:
        """Seconds since the last valid quote for `symbol` arrived (local clock), or None."""
        received = self.last_received.get(symbol)
        return None if received is None else self._now() - received

    async def _process_message(self, symbol: str, quote: dict):
        if not self.is_valid_quote(quote):
            logger.debug(f"Ignoring invalid quote for {symbol}: {quote}")
            return
        try:
            self.market_data[symbol] = quote
            self.last_received[symbol] = self._now()
            for callback in self.callbacks:
                await callback(symbol, quote)
        except AttributeError as e:
            logger.error(f"Error processing data for {symbol}: {e}")
        
    
    def get_market_data(self, symbol: str) -> Optional[dict]:
        return self.market_data.get(symbol)
    
    def get_current_price(self, symbol: str) -> Optional[float]:
        data = self.market_data.get(symbol)
        if data and data.get("bid") and data.get("ask"):
            return (data["bid"] + data["ask"]) / 2
        return None
    
    def get_current_spread(self, symbol: str) -> Optional[float]:
        data = self.market_data.get(symbol)
        if data and data.get("bid") and data.get("ask"):
            return data["ask"] - data["bid"]
        return None
    
    def register_callback(self, callback):
        self.callbacks.append(callback)
    
    def stop(self):
        self.running = False
        self.data_source.stop()