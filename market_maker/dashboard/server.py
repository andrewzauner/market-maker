"""Local web dashboard: replay recorded quotes through the strategy and watch it live.

    python -m market_maker.dashboard            # then open http://localhost:8765

One process serves the page and a websocket. The browser picks a quote file
from ``data/`` (or downloads one from Alpaca), sets a replay speed and a few
strategy parameters, and the server runs a ``ReplaySession`` (the same
components as ``main.py`` and the backtester) at that speed, streaming P&L,
quotes, the bot's own resting orders and fills about ten times a second.
"""

import argparse
import asyncio
import copy
import json
import logging
import os
import time
import webbrowser
from datetime import datetime, timedelta
from http import HTTPStatus
from typing import List, Optional
from zoneinfo import ZoneInfo

from websockets.asyncio.server import ServerConnection, serve
from websockets.datastructures import Headers
from websockets.exceptions import ConnectionClosed
from websockets.http11 import Request, Response

from market_maker.backtest import Event, QuoteEvent, ReplaySession, TradeEvent, default_symbols, load_events
from market_maker.download_quotes import trades_path_for
from market_maker.config_manager import ConfigManager

logger = logging.getLogger("MarketMaker")

STATIC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
EASTERN = ZoneInfo("America/New_York")

# Strategy parameters the page lets you change (all under "market_making"),
# plus the one risk parameter that most limits how often the bot trades.
EDITABLE_MM_PARAMS = ["spread_factor", "order_size", "order_refresh_seconds", "min_spread_bps",
                      "inventory_skew_bps", "requote_threshold_bps", "microprice_weight", "order_notional",
                      "vol_spread_factor"]
EDITABLE_RISK_PARAMS = ["max_inventory_skew", "max_position_per_symbol"]

EMIT_INTERVAL = 0.1          # seconds of wall time between updates to the page
MAX_GAP_SECONDS = 120        # replay-time gaps longer than this are skipped, not waited out
MAX_FILLS_PER_UPDATE = 200


class ReplayRunner:
    """Runs one ReplaySession at a controllable speed and reports to a callback."""

    def __init__(self, quotes: List[Event], config_manager: ConfigManager, send,
                 speed: float = 10.0, latency: float = 0.0, fee_per_share: float = 0.0):
        self.quotes = quotes
        self.symbols = default_symbols(quotes)
        self.session = ReplaySession(config_manager, self.symbols, quotes[0].timestamp,
                                     fill_delay=latency, fee_per_share=fee_per_share)
        self.send = send
        self.speed = speed  # replay seconds per wall second; 0 = as fast as possible
        self.running = asyncio.Event()
        self.running.set()
        self.stopped = False
        self._fills_sent = 0
        self._peak_pnl = 0.0
        self._max_drawdown = 0.0
        self._equity_seen = 0
        self._anchor()

    def _anchor(self, replay_time: Optional[float] = None):
        """Pin the wall clock to a replay time, so speed changes take effect smoothly."""
        self._anchor_wall = time.monotonic()
        self._anchor_replay = replay_time if replay_time is not None else self.session.clock()

    def set_speed(self, speed: float):
        self.speed = speed
        self._anchor()

    def pause(self):
        self.running.clear()

    def resume(self):
        self._anchor()
        self.running.set()

    def stop(self):
        self.stopped = True
        self.running.set()

    async def run(self):
        session = self.session
        await session.start()
        await self.send({
            "type": "init",
            "symbols": self.symbols,
            "start": self.quotes[0].timestamp,
            "end": self.quotes[-1].timestamp,
            "quote_total": sum(isinstance(e, QuoteEvent) for e in self.quotes),
            "trade_total": sum(isinstance(e, TradeEvent) for e in self.quotes),
        })
        last_emit = 0.0
        i, n = 0, len(self.quotes)
        last_ts = self.quotes[0].timestamp
        while i < n and not self.stopped:
            if not self.running.is_set():
                await self.emit()
                await self.running.wait()
                continue
            now = time.monotonic()
            if now - last_emit >= EMIT_INTERVAL:
                await self.emit()
                last_emit = now
            quote = self.quotes[i]
            if quote.timestamp - last_ts > MAX_GAP_SECONDS:
                self._anchor(quote.timestamp)  # skip long gaps (e.g. overnight)
            if self.speed > 0:
                due = self._anchor_wall + (quote.timestamp - self._anchor_replay) / self.speed
                if due > now:
                    await asyncio.sleep(min(due - now, EMIT_INTERVAL))
                    continue
            await session.feed(quote)
            last_ts = quote.timestamp
            i += 1
            if i % 500 == 0:
                await asyncio.sleep(0)  # let the websocket breathe at full speed
        await session.finish()
        await self.emit()
        result = session.result()
        await self.send({
            "type": "done",
            "stopped": self.stopped,
            "summary": result.summary(),
        })

    def snapshot(self) -> dict:
        s = self.session
        pm, md = s.position_manager, s.market_data
        realized = pm.realized_pnl
        unrealized = pm.get_total_unrealized_pnl(md)
        total = realized + unrealized
        # Walk every 1-second equity point since the last update (not just
        # this sample), so the drawdown matches the end-of-run summary.
        for point in s.equity[self._equity_seen:]:
            self._peak_pnl = max(self._peak_pnl, point.total_pnl)
            self._max_drawdown = max(self._max_drawdown, self._peak_pnl - point.total_pnl)
        self._equity_seen = len(s.equity)

        books = {}
        for symbol in self.symbols:
            quote = md.get_market_data(symbol) or {}
            orders = s.order_manager.get_active_orders(symbol)
            buys = [o["price"] for o in orders if o["side"] == "buy"]
            sells = [o["price"] for o in orders if o["side"] == "sell"]
            mid = md.get_current_price(symbol)
            books[symbol] = {
                "bid": quote.get("bid"),
                "ask": quote.get("ask"),
                "our_bid": max(buys) if buys else None,
                "our_ask": min(sells) if sells else None,
                "position": pm.get_position(symbol),
                "unrealized": pm.get_unrealized_pnl(symbol, mid) if mid else 0.0,
            }

        new_fills = pm.fills[self._fills_sent:self._fills_sent + MAX_FILLS_PER_UPDATE]
        self._fills_sent += len(new_fills)
        return {
            "type": "tick",
            "t": s.clock(),
            "quotes_done": s.quote_count,
            "realized": realized,
            "unrealized": unrealized,
            "total": total,
            "fees": pm.total_fees,
            "max_drawdown": self._max_drawdown,
            "fill_count": len(pm.fills),
            "shares": sum(abs(f.quantity) for f in pm.fills),
            "orders_placed": len(s.broker.orders),
            "halted": not s.risk_manager.trading_allowed,
            "books": books,
            "fills": [{"t": f.timestamp, "symbol": f.symbol, "qty": f.quantity, "price": f.price}
                      for f in new_fills],
        }

    async def emit(self):
        await self.send(self.snapshot())


class DashboardServer:
    def __init__(self, data_dir: str, config_file: str):
        self.data_dir = data_dir
        self.config_file = config_file
        self.runner: Optional[ReplayRunner] = None
        self.runner_task: Optional[asyncio.Task] = None
        self._quote_cache = {}  # path -> (mtime, quotes)

    # --- HTTP ---------------------------------------------------------------

    def process_request(self, connection: ServerConnection, request: Request):
        if request.path == "/ws":
            return None  # continue with the websocket handshake
        if request.path in ("/", "/index.html"):
            with open(os.path.join(STATIC_DIR, "index.html"), "rb") as f:
                body = f.read()
            headers = Headers([("Content-Type", "text/html; charset=utf-8"),
                               ("Content-Length", str(len(body))),
                               ("Cache-Control", "no-store")])
            return Response(HTTPStatus.OK.value, "OK", headers, body)
        return connection.respond(HTTPStatus.NOT_FOUND, "Not found\n")

    # --- websocket ----------------------------------------------------------

    async def handler(self, ws: ServerConnection):
        async def send(message: dict):
            try:
                await ws.send(json.dumps(message))
            except ConnectionClosed:
                pass

        await send(self.describe())
        universe = self.universe()
        if universe:
            await send(universe)
        try:
            async for raw in ws:
                try:
                    await self.handle(json.loads(raw), send)
                except Exception as e:
                    logger.exception("dashboard request failed")
                    await send({"type": "error", "message": str(e)})
        except ConnectionClosed:
            pass
        finally:
            # A closed page shouldn't leave a replay running in the background.
            if self.runner is not None and self.runner.send is send:
                self.runner.stop()

    def describe(self) -> dict:
        os.makedirs(self.data_dir, exist_ok=True)
        files = sorted(
            (f for f in os.listdir(self.data_dir)
             if f.lower().endswith(".csv") and not f.lower().endswith(".trades.csv")),
            key=lambda f: os.path.getmtime(os.path.join(self.data_dir, f)), reverse=True,
        )
        config = ConfigManager(config_file=self.config_file)
        mm, risk = config.get_market_making_params(), config.get_risk_parameters()
        return {
            "type": "hello",
            "datasets": [{"name": f, "mb": round(os.path.getsize(os.path.join(self.data_dir, f)) / 1e6, 1),
                          "trades": os.path.exists(trades_path_for(os.path.join(self.data_dir, f)))}
                         for f in files],
            "params": {**{k: mm.get(k) for k in EDITABLE_MM_PARAMS},
                       **{k: risk.get(k) for k in EDITABLE_RISK_PARAMS}},
            "running": self.runner is not None and not self.runner.stopped,
        }

    def universe(self) -> Optional[dict]:
        """Per-symbol totals from the last universe backtest (data/universe/results.csv), if any."""
        from market_maker.universe import by_symbol, read_results

        path = os.path.join(self.data_dir, "universe", "results.csv")
        if not os.path.exists(path):
            return None
        rows = read_results(path)
        return {
            "type": "universe",
            "file": os.path.relpath(path),
            "updated": os.path.getmtime(path),
            "days": sorted({r["day"] for r in rows}),
            "replays": len(rows),
            "errors": sum(1 for r in rows if r.get("error")),
            "symbols": list(by_symbol(rows).values()),
        }

    def _load_quotes(self, name: str) -> List[Event]:
        """Quotes from data/<name>, merged with its trades file when there is one."""
        path = os.path.join(self.data_dir, os.path.basename(name))
        trades = trades_path_for(path)
        mtime = (os.path.getmtime(path), os.path.getmtime(trades) if os.path.exists(trades) else None)
        cached = self._quote_cache.get(path)
        if cached and cached[0] == mtime:
            return cached[1]
        quotes = load_events(path)
        self._quote_cache = {path: (mtime, quotes)}  # keep one file in memory
        return quotes

    async def handle(self, msg: dict, send):
        kind = msg.get("type")
        if kind == "start":
            await self.stop_runner()
            await send({"type": "status", "message": f"Loading {msg['dataset']}..."})
            quotes = await asyncio.to_thread(self._load_quotes, msg["dataset"])
            if not quotes:
                raise ValueError("that file has no quotes")
            config = ConfigManager(config_file=self.config_file)
            config.config = copy.deepcopy(config.config)
            for key, value in (msg.get("params") or {}).items():
                section = "risk_parameters" if key in EDITABLE_RISK_PARAMS else "market_making"
                if key in EDITABLE_MM_PARAMS + EDITABLE_RISK_PARAMS and value is not None:
                    config.config[section][key] = value
            self.runner = ReplayRunner(quotes, config, send, speed=float(msg.get("speed", 10)),
                                       latency=float(msg.get("latency") or 0),
                                       fee_per_share=float(msg.get("fee_per_share") or 0))
            self.runner_task = asyncio.create_task(self._run(self.runner, send))
        elif kind == "speed" and self.runner:
            self.runner.set_speed(float(msg["speed"]))
        elif kind == "pause" and self.runner:
            self.runner.pause()
        elif kind == "resume" and self.runner:
            self.runner.resume()
        elif kind == "stop":
            await self.stop_runner()
        elif kind == "download":
            await self.download(msg, send)
        elif kind == "hello":
            await send(self.describe())
        elif kind == "universe":
            await send(self.universe() or {"type": "universe", "symbols": []})

    async def _run(self, runner: ReplayRunner, send):
        try:
            await runner.run()
        except Exception as e:
            logger.exception("replay failed")
            await send({"type": "error", "message": f"Replay failed: {e}"})

    async def stop_runner(self):
        if self.runner is not None:
            self.runner.stop()
        if self.runner_task is not None:
            try:
                await asyncio.wait_for(self.runner_task, timeout=10)
            except asyncio.TimeoutError:
                self.runner_task.cancel()
        self.runner, self.runner_task = None, None

    async def download(self, msg: dict, send):
        from market_maker.download_quotes import download_to_csv

        symbols = [s.strip().upper() for s in msg["symbols"].replace(",", " ").split() if s.strip()]
        if not symbols:
            raise ValueError("enter at least one symbol")
        day = datetime.strptime(msg["date"], "%Y-%m-%d")
        start = datetime.combine(day, datetime.strptime(msg["start"], "%H:%M").time(), EASTERN)
        end = datetime.combine(day, datetime.strptime(msg["end"], "%H:%M").time(), EASTERN)
        if end <= start:
            raise ValueError("end time must be after start time")
        name = f"{day:%Y-%m-%d}_{'_'.join(symbols)}_{start:%H%M}-{end:%H%M}ET.csv"
        path = os.path.join(self.data_dir, name)
        api_config = ConfigManager(config_file=self.config_file).get_api_config()
        loop = asyncio.get_running_loop()

        def progress(through, count):
            asyncio.run_coroutine_threadsafe(send({
                "type": "status",
                "message": f"Downloading {', '.join(symbols)}: {count:,} quotes through "
                           f"{through.astimezone(EASTERN):%H:%M} ET...",
            }), loop)

        await send({"type": "status", "message": f"Downloading {', '.join(symbols)}..."})
        rows, feed = await asyncio.to_thread(
            download_to_csv, api_config, symbols, start, end, path,
            chunk=timedelta(minutes=5), progress=progress)
        await send({"type": "status", "message": f"Saved {rows:,} {feed.upper()} quotes and their trades to data/{name}"})
        await send({**self.describe(), "select": name})


async def serve_dashboard(host: str, port: int, data_dir: str, config_file: str, open_browser: bool):
    server = DashboardServer(data_dir, config_file)
    async with serve(server.handler, host, port, process_request=server.process_request,
                     max_size=2 ** 20):
        url = f"http://{'localhost' if host in ('127.0.0.1', '0.0.0.0') else host}:{port}"
        print(f"Market maker dashboard running at {url}  (Ctrl+C to stop)", flush=True)
        if open_browser:
            webbrowser.open(url)
        await asyncio.Future()


def main(argv=None):
    parser = argparse.ArgumentParser(description="Watch the market maker replay recorded quotes in your browser.")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--host", default="127.0.0.1", help="interface to bind (default: this machine only)")
    parser.add_argument("--data-dir", default="data", help="folder of quote CSVs (default: data/)")
    parser.add_argument("--config", default="config.json")
    parser.add_argument("--no-browser", action="store_true", help="don't open a browser tab")
    args = parser.parse_args(argv)

    # Routine risk rejections are logged as warnings; keep the console readable.
    logging.basicConfig(level=logging.ERROR, format="%(levelname)s - %(message)s")
    try:
        asyncio.run(serve_dashboard(args.host, args.port, args.data_dir, args.config, not args.no_browser))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
