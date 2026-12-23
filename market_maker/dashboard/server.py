"""Local web dashboard: backtest many days at once, and replay one live.

    python -m market_maker.dashboard            # then open http://localhost:8765

One process serves the page and a websocket. From the page you can:

- Backtest: pick any number of downloaded days and symbols, a starting
  bankroll and strategy settings, and run every (day, symbol) in parallel
  (``universe.run_configs``). Results are saved to ``data/market_maker.db``
  (see ``store.py``) and listed under Past runs.
- Replay: watch one day's symbols (or a quote file in ``data/``) go through
  a ``ReplaySession`` (the same components as ``main.py``) at a chosen speed,
  with P&L, quotes, the bot's resting orders and fills streamed ten times a second.
- Download more days of quotes and trades from Alpaca.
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

from market_maker import universe as uni
from market_maker.backtest import Event, QuoteEvent, ReplaySession, TradeEvent, default_symbols, load_events
from market_maker.config_manager import ConfigManager, deep_merge
from market_maker.download_quotes import trades_path_for
from market_maker.store import ResultStore

logger = logging.getLogger("MarketMaker")

STATIC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
EASTERN = ZoneInfo("America/New_York")

# The settings the page shows, in groups. "sim" ones are about the simulation,
# not the strategy, and aren't part of the config.
PARAMS = [
    # key, group, label, unit, step, help
    ("starting_bankroll", "Account", "Starting bankroll", "$", 1000,
     "The money the run starts with. Returns and drawdowns are measured against it."),
    ("max_position_size", "Account", "Max total position", "$", 1000,
     "Most stock, long plus short, held across all symbols at once (only binds within one replay; "
     "a multi-day backtest runs each symbol separately and reports the combined peak instead)."),
    ("max_position_per_symbol", "Account", "Max position per symbol", "$", 500,
     "Most stock held in any one symbol, long or short."),
    ("max_daily_loss", "Account", "Stop after losing", "$/day", 100,
     "Cancel everything and stop quoting for the day once total P&L falls this far."),
    ("order_notional", "Orders", "Order size", "$", 100,
     "Dollars of stock per order, so cheap and expensive stocks carry similar risk. 0 = use shares below."),
    ("order_size", "Orders", "Order size in shares", "shares", 1, "Used only when Order size is 0."),
    ("allow_short", "Orders", "Sell without holding", "0 or 1", 1,
     "0 = sell only shares already held, as Alpaca requires. 1 = always quote both sides, which only a simulation can do."),
    ("order_refresh_seconds", "Orders", "Requote every", "s", 1,
     "Cancel and replace the quotes this often, even if nothing moved."),
    ("requote_threshold_bps", "Orders", "Requote when price moves", "bps", 0.5,
     "Also requote as soon as the mid moves this far. 0 = off."),
    ("min_spread_bps", "Pricing", "Minimum distance from mid", "bps", 0.5,
     "Never quote closer to the mid than this (1 bp = 0.01%)."),
    ("min_market_spread_bps", "Pricing", "Only quote spreads over", "bps", 10,
     "Open positions only while the market's own bid-ask spread is at least this wide; "
     "otherwise just work off what is held. 0 = off."),
    ("calm_seconds", "Pricing", "Wait after a move", "s", 1,
     "Open positions only once the mid has stayed put this long. Quotes placed right after a move "
     "are the ones that get picked off. 0 = off."),
    ("vol_spread_factor", "Pricing", "Volatility cushion", "x", 0.25,
     "Keep quotes at least this many times the typical 10-second price move from the mid, "
     "so they widen when the price moves fast. 0 = off."),
    ("spread_factor", "Pricing", "Quote inside the spread", "share", 0.05,
     "0 = join the best bid/ask; 0.2 = 10% of the spread inside each side. 0 is safer on IEX data."),
    ("inventory_skew_bps", "Pricing", "Lean against inventory", "bps/lot", 0.5,
     "Shift both quotes this far per order-size of stock held, to work inventory off. 0 = off."),
    ("microprice_weight", "Pricing", "Microprice weight", "0-1", 0.25,
     "Fair value between the plain mid (0) and the size-weighted microprice (1)."),
    ("max_inventory_skew", "Pricing", "Max long/short imbalance", "0-1", 0.05,
     "Refuse orders that tilt the book further than this net long or short (1 = no limit). "
     "Only used when Sell without holding is 1."),
    ("latency", "Simulation", "Order latency", "s", 0.05,
     "Delay before a new order or cancel reaches the simulated exchange.", ),
    ("fee_per_share", "Simulation", "Fee per share", "$", 0.0005, "Commission charged on every share traded."),
]
SIM_PARAMS = {"latency": 0.2, "fee_per_share": 0.0}
PARAM_KEYS = [p[0] for p in PARAMS]

EMIT_INTERVAL = 0.1          # seconds of wall time between updates to the page
MAX_GAP_SECONDS = 120        # replay-time gaps longer than this are skipped, not waited out
MAX_FILLS_PER_UPDATE = 200


class ReplayRunner:
    """Runs one ReplaySession at a controllable speed and reports to a callback."""

    def __init__(self, quotes: List[Event], config_manager: ConfigManager, send,
                 speed: float = 10.0, latency: float = 0.0, fee_per_share: float = 0.0,
                 bankroll: float = 0.0):
        self.quotes = quotes
        self.bankroll = bankroll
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
            "bankroll": self.bankroll,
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
        pm, md = s.position_manager, s.book  # the real market, even when the strategy sees IEX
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
            "exposure": pm.get_total_position_value(md),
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
    def __init__(self, data_dir: str, config_file: str, db_path: Optional[str] = None):
        self.data_dir = data_dir
        self.config_file = config_file
        self.universe_root = os.path.join(data_dir, "universe")
        self.store = ResultStore(db_path or os.path.join(data_dir, "market_maker.db"))
        self.runner: Optional[ReplayRunner] = None
        self.runner_task: Optional[asyncio.Task] = None
        self.batch: Optional[dict] = None          # the running multi-day backtest
        self.download_task: Optional[asyncio.Task] = None
        self._quote_cache = {}  # key -> (mtime, quotes)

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
        await send(self.runs_payload())
        latest = next((r for r in self.store.list_runs(20) if r["status"] in ("done", "cancelled")
                       and r["kind"] == "backtest"), None)
        if latest:
            await send(self.run_payload(latest["id"]))
        if self.batch and not self.batch["task"].done():
            self.batch["send"] = send  # a reloaded page picks up the running backtest's progress
            await send({"type": "batch_started", "run_id": self.batch["run_id"], "days": self.batch["days"]})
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
            # (A multi-day backtest keeps going: its result is saved either way.)
            if self.runner is not None and self.runner.send is send:
                self.runner.stop()

    # --- settings -------------------------------------------------------------

    @staticmethod
    def flat_params(config: dict) -> dict:
        """The page's settings, read out of a nested config."""
        out = {}
        for key in PARAM_KEYS:
            if key in SIM_PARAMS:
                out[key] = SIM_PARAMS[key]
            else:
                out[key] = (config.get(uni.section_for_key(key)) or {}).get(key)
                if isinstance(out[key], bool):
                    out[key] = int(out[key])  # the page's inputs are numeric
        return out

    def presets(self) -> dict:
        presets = {"Your config.json": self.flat_params(ConfigManager(config_file=self.config_file).config)}
        example = os.path.join(os.path.dirname(os.path.abspath(self.config_file)), "config.example.json")
        if os.path.exists(example):
            with open(example) as f:
                presets["Recommended (config.example.json)"] = self.flat_params(
                    deep_merge(ConfigManager.DEFAULT_CONFIG, json.load(f)))
        presets["Built-in defaults"] = self.flat_params(ConfigManager.DEFAULT_CONFIG)
        return presets

    def build_config(self, params: dict) -> dict:
        """config.json (without credentials) with the page's settings applied."""
        config = copy.deepcopy(ConfigManager(config_file=self.config_file).config)
        config.pop("api", None)
        config.pop("symbols", None)
        for key, value in (params or {}).items():
            if key in PARAM_KEYS and key not in SIM_PARAMS and value is not None:
                config = deep_merge(config, {uni.section_for_key(key): {key: value}})
        return config

    def describe(self) -> dict:
        os.makedirs(self.data_dir, exist_ok=True)
        files = sorted(
            (f for f in os.listdir(self.data_dir)
             if f.lower().endswith(".csv") and not f.lower().endswith(".trades.csv")),
            key=lambda f: os.path.getmtime(os.path.join(self.data_dir, f)), reverse=True,
        )
        presets = self.presets()
        return {
            "type": "hello",
            "datasets": [{"name": f, "mb": round(os.path.getsize(os.path.join(self.data_dir, f)) / 1e6, 1),
                          "trades": os.path.exists(trades_path_for(os.path.join(self.data_dir, f)))}
                         for f in files],
            "param_schema": [{"key": k, "group": g, "label": label, "unit": unit, "step": step, "help": help_}
                             for k, g, label, unit, step, help_ in PARAMS],
            "presets": presets,
            "params": presets["Your config.json"],
            "days": uni.describe_days(self.universe_root),
            "default_universe": uni.DEFAULT_UNIVERSE,
            "running": self.runner is not None and not self.runner.stopped,
            "downloading": self.download_task is not None and not self.download_task.done(),
        }

    # --- past runs --------------------------------------------------------------

    def runs_payload(self) -> dict:
        return {"type": "runs", "runs": self.store.list_runs(200)}

    def run_payload(self, run_id: int) -> dict:
        run = self.store.get_run(int(run_id))
        if run is None:
            raise ValueError(f"no run {run_id}")
        rows = run.pop("rows")
        summary = dict(run["summary"] or {})
        summary["days"] = run.pop("day_results")
        run.pop("config", None)
        return {"type": "run", "run": run, "summary": summary,
                "symbols": list(uni.by_symbol(rows).values()),
                "errors": [f"{r['day']} {r['symbol']}: {r['error']}" for r in rows if r.get("error")][:20]}

    # --- requests ---------------------------------------------------------------

    async def handle(self, msg: dict, send):
        kind = msg.get("type")
        if kind == "start":
            await self.start_replay(msg, send)
        elif kind == "speed" and self.runner:
            self.runner.set_speed(float(msg["speed"]))
        elif kind == "pause" and self.runner:
            self.runner.pause()
        elif kind == "resume" and self.runner:
            self.runner.resume()
        elif kind == "stop":
            await self.stop_runner()
        elif kind == "batch":
            await self.start_batch(msg, send)
        elif kind == "batch_cancel" and self.batch:
            self.batch["cancel"] = True
            await send({"type": "status", "message": "Cancelling: finishing the replays already running..."})
        elif kind == "runs":
            await send(self.runs_payload())
        elif kind == "load_run":
            await send(self.run_payload(msg["id"]))
        elif kind == "delete_run":
            self.store.delete_run(int(msg["id"]))
            await send(self.runs_payload())
        elif kind == "download":
            await self.download(msg, send)
        elif kind == "download_days":
            await self.download_days(msg, send)
        elif kind == "hello":
            await send(self.describe())

    # --- multi-day backtest -------------------------------------------------------

    async def start_batch(self, msg: dict, send):
        if self.batch and not self.batch["task"].done():
            raise ValueError("a backtest is already running; cancel it or wait for it to finish")
        days = sorted(msg.get("days") or [])
        if not days:
            raise ValueError("pick at least one day")
        symbols = [s.strip().upper() for s in (msg.get("symbols") or []) if s.strip()] or None
        feed = msg.get("feed") or "sip"
        params = msg.get("params") or {}
        config = self.build_config(params)
        bankroll = float(params.get("starting_bankroll") or config["account"].get("starting_bankroll") or 0)
        latency = float(params.get("latency") or 0)
        fee = float(params.get("fee_per_share") or 0)
        run_id = self.store.create_run(config=config, days=days, symbols=symbols, bankroll=bankroll, feed=feed,
                                       latency=latency, fee_per_share=fee, name=msg.get("name") or None)
        batch = {"run_id": run_id, "days": days, "cancel": False, "send": send}
        loop = asyncio.get_running_loop()
        started = time.monotonic()

        def progress(done, total):
            asyncio.run_coroutine_threadsafe(batch["send"]({
                "type": "batch_progress", "run_id": run_id, "done": done, "total": total,
                "elapsed": time.monotonic() - started}), loop)

        async def go():
            try:
                rows = await asyncio.to_thread(
                    uni.run_configs, [config], root=self.universe_root, days=days, symbols=symbols,
                    latency=latency, fee_per_share=fee, log=lambda *_: None,
                    view=None if feed == "sip" else feed, curve=True, progress=progress,
                    should_stop=lambda: batch["cancel"])
                for r in rows:
                    r.pop("config_id", None)
                summary = uni.portfolio_summary(rows, bankroll)
                summary["seconds"] = round(time.monotonic() - started, 1)
                self.store.finish_run(run_id, rows, summary, "cancelled" if batch["cancel"] else "done")
                await batch["send"](self.run_payload(run_id))
            except Exception as e:
                logger.exception("backtest failed")
                self.store.fail_run(run_id, message=str(e))
                await batch["send"]({"type": "error", "message": f"Backtest failed: {e}"})
            await batch["send"]({"type": "batch_done", "run_id": run_id})
            await batch["send"](self.runs_payload())

        batch["task"] = asyncio.create_task(go())
        self.batch = batch
        await send({"type": "batch_started", "run_id": run_id, "days": days})
        await send(self.runs_payload())

    # --- live replay ----------------------------------------------------------------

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

    async def start_replay(self, msg: dict, send):
        await self.stop_runner()
        if msg.get("source") == "universe":
            day = msg["day"]
            symbols = [s.strip().upper() for s in msg.get("symbols") or [] if s.strip()]
            if not symbols:
                raise ValueError("pick at least one symbol to replay")
            if len(symbols) > 12:
                raise ValueError("replay at most 12 symbols at once; use Backtest for more")
            feed = msg.get("feed") or "sip"
            await send({"type": "status", "message": f"Loading {', '.join(symbols)} on {day}..."})
            quotes = await asyncio.to_thread(uni.load_day, self.universe_root, day, symbols,
                                             None if feed == "sip" else feed)
        else:
            await send({"type": "status", "message": f"Loading {msg['dataset']}..."})
            quotes = await asyncio.to_thread(self._load_quotes, msg["dataset"])
        if not quotes:
            raise ValueError("no quotes to replay")
        params = msg.get("params") or {}
        config = ConfigManager.from_dict(self.build_config(params))
        self.runner = ReplayRunner(quotes, config, send, speed=float(msg.get("speed", 10)),
                                   latency=float(params.get("latency") or 0),
                                   fee_per_share=float(params.get("fee_per_share") or 0),
                                   bankroll=float(config.get_account().get("starting_bankroll") or 0))
        self.runner_task = asyncio.create_task(self._run(self.runner, send))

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

    # --- downloads --------------------------------------------------------------------

    async def download_days(self, msg: dict, send):
        """Download a range of days for many symbols into data/universe, in the background."""
        if self.download_task is not None and not self.download_task.done():
            raise ValueError("a download is already running")
        days = uni.trading_days(msg["first"], msg["last"])
        if not days:
            raise ValueError("no weekdays in that range")
        symbols = [s.strip().upper() for s in (msg.get("symbols") or "").replace(",", " ").split()] \
            or uni.DEFAULT_UNIVERSE
        start_et, end_et = msg.get("start") or "10:00", msg.get("end") or "10:30"
        api_config = ConfigManager(config_file=self.config_file).get_api_config()
        loop = asyncio.get_running_loop()

        def log(line):
            asyncio.run_coroutine_threadsafe(send({"type": "download_progress", "message": str(line)}), loop)

        async def go():
            try:
                counts = await asyncio.to_thread(uni.download_universe, api_config, symbols, days, start_et,
                                                 end_et, self.universe_root, 6, None, log)
                got = sum(1 for n in counts.values() if n)
                await send({"type": "download_progress", "done": True,
                            "message": f"Done: {got} new symbol-days, {sum(counts.values()):,} quotes."})
            except Exception as e:
                logger.exception("download failed")
                await send({"type": "download_progress", "done": True, "message": f"Download failed: {e}"})
            await send(self.describe())

        self.download_task = asyncio.create_task(go())
        await send({"type": "download_progress",
                    "message": f"Downloading {len(symbols)} symbols x {len(days)} days "
                               f"({days[0]} to {days[-1]}), {start_et}-{end_et} New York time..."})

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
