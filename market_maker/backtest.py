"""Replay recorded quotes through the real strategy, broker simulator and risk checks.

Unlike ``examples/backtest.py`` (a standalone random-walk sandbox), this drives
the same ``MarketMakingStrategy``, ``RiskManager``, ``OrderManager`` and
``PositionManager`` that ``main.py`` runs live, against quotes from a CSV file
(for example one written by ``python -m market_maker.download_quotes``). Time is
simulated: every component reads a replay clock that follows the quote
timestamps, so a full trading day replays in seconds and the order-refresh
throttle, stale-quote guard, fill latency and daily P&L reset all behave as they
would have at the time.

CSV format (header required; extra columns are ignored)::

    timestamp,symbol,bid,ask,bid_size,ask_size
    2026-12-01T14:30:00.123456Z,AAPL,189.10,189.12,3,5

``timestamp`` may be RFC 3339 (as Alpaca returns it) or epoch seconds.

If a trades file sits next to the quotes (``quotes.trades.csv``, written by
the downloader), its prints are replayed too, so orders resting at the best
price fill when someone trades against it (see ``SimulatedTradingClient``).
Without it, orders fill only when the quotes cross them, which misses most of
a market maker's passive fills and over-weights the adverse ones.

Trades format::

    timestamp,symbol,price,size,exchange,conditions
    2026-12-01T14:30:00.123456Z,AAPL,189.11,100,V,@ F

Usage::

    python -m market_maker.backtest --quotes data/quotes.csv [--config config.json]
"""

import argparse
import asyncio
import csv
from collections import deque
import heapq
import logging
import os
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Dict, Iterable, List, Optional, Union

from market_maker.config_manager import ConfigManager
from market_maker.costs import CostModel
from market_maker.download_quotes import trades_path_for
from market_maker.market_data_service import MarketDataService, parse_alpaca_timestamp
from market_maker.order_manager import OrderManager, SimulatedTradingClient
from market_maker.position_manager import PositionManager
from market_maker.risk_manager import RiskManager
from market_maker.runtime import run_risk_checks
from market_maker.strategy import MarketMakingStrategy

logger = logging.getLogger("MarketMaker")

BENCHMARK_SYMBOL = "SPY"  # used for market bias, not traded unless asked
MARKOUT_HORIZONS = (1.0, 5.0, 30.0)  # seconds after each fill


@dataclass(slots=True)
class QuoteEvent:
    timestamp: float
    symbol: str
    bid: float
    ask: float
    bid_size: int = 0
    ask_size: int = 0

    def as_quote(self) -> dict:
        return {
            "bid": self.bid,
            "ask": self.ask,
            "bid_size": self.bid_size,
            "ask_size": self.ask_size,
            "timestamp": self.timestamp,
        }


@dataclass(slots=True)
class ViewQuoteEvent(QuoteEvent):
    """A quote from the feed the strategy watches, when that isn't the market orders fill against.

    Alpaca's free plan streams only IEX quotes live, so a bot on it decides
    from IEX's book while its orders trade in the whole market. Replaying
    these alongside the SIP quotes reproduces that: the strategy sees only
    these, and fills, markouts and marks use the SIP quotes.
    """


@dataclass(slots=True)
class TradeEvent:
    timestamp: float
    symbol: str
    price: float
    size: float


# Trades that do not show what the lit book would have filled: prints off an
# exchange (FINRA TRF, i.e. wholesalers and dark pools) and sale conditions
# for prices set away from the book (average price, derivatively priced,
# contingent, prior reference, extended hours, out of sequence, cash/next day...).
OFF_EXCHANGE = {"D"}
EXCLUDED_CONDITIONS = {"4", "7", "B", "C", "G", "H", "M", "N", "P", "Q", "R", "T", "U", "V", "W", "Z", "9"}


def _parse_timestamp(value: str) -> float:
    try:
        return float(value)
    except ValueError:
        return parse_alpaca_timestamp(value)


def load_quotes_csv(path: str, event_type=QuoteEvent) -> List[QuoteEvent]:
    """Read quotes from CSV, sorted by time (stable for equal timestamps)."""
    quotes = []
    with open(path, newline="") as f:
        for line_no, row in enumerate(csv.DictReader(f), start=2):
            try:
                quotes.append(event_type(
                    timestamp=_parse_timestamp(row["timestamp"]),
                    symbol=row["symbol"].strip(),
                    bid=float(row["bid"]),
                    ask=float(row["ask"]),
                    bid_size=int(float(row.get("bid_size") or 0)),
                    ask_size=int(float(row.get("ask_size") or 0)),
                ))
            except (KeyError, ValueError) as e:
                raise ValueError(f"{path}:{line_no}: bad quote row {row}: {e}") from e
    quotes.sort(key=lambda q: q.timestamp)
    return quotes


def load_trades_csv(path: str) -> List[TradeEvent]:
    """Read trade prints, keeping only lit-exchange trades at book prices, sorted by time."""
    trades = []
    with open(path, newline="") as f:
        for line_no, row in enumerate(csv.DictReader(f), start=2):
            if (row.get("exchange") or "").strip() in OFF_EXCHANGE:
                continue
            if EXCLUDED_CONDITIONS & set((row.get("conditions") or "").split()):
                continue
            try:
                trades.append(TradeEvent(
                    timestamp=_parse_timestamp(row["timestamp"]),
                    symbol=row["symbol"].strip(),
                    price=float(row["price"]),
                    size=float(row["size"]),
                ))
            except (KeyError, ValueError) as e:
                raise ValueError(f"{path}:{line_no}: bad trade row {row}: {e}") from e
    trades.sort(key=lambda t: t.timestamp)
    return trades


Event = Union[QuoteEvent, TradeEvent]


def load_events(quotes_path: str, use_trades: bool = True, view_path: Optional[str] = None) -> List[Event]:
    """Quotes, merged in time order with the trades file next to them if there is one.

    view_path: quotes the strategy should decide from instead (e.g. IEX),
    replayed as ViewQuoteEvents; see ``ViewQuoteEvent``.
    """
    streams = [load_quotes_csv(quotes_path)]
    if view_path:
        streams.append(load_quotes_csv(view_path, ViewQuoteEvent))
    trades_path = trades_path_for(quotes_path)
    if use_trades and os.path.exists(trades_path):
        streams.append(load_trades_csv(trades_path))
    if len(streams) == 1:
        return streams[0]
    # Equal timestamps keep this order: market quote, view quote, trade.
    return list(heapq.merge(*streams, key=lambda e: e.timestamp))


class ReplayClock:
    """A clock that only moves when the backtest advances it."""

    def __init__(self, start: float = 0.0):
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance_to(self, timestamp: float) -> None:
        if timestamp < self.now:
            raise ValueError(f"replay clock can't go backwards ({timestamp} < {self.now})")
        self.now = timestamp


@dataclass
class Fill:
    timestamp: float
    symbol: str
    quantity: int  # positive = bought, negative = sold
    price: float
    fee: float


class RecordingPositionManager(PositionManager):
    """PositionManager that logs every fill and takes trading costs out of realized P&L."""

    def __init__(self, clock):
        super().__init__({"provider": "alpaca", "debug": True})
        self._clock = clock
        self._uncharged = 0.0
        self.fills: List[Fill] = []
        self.total_fees = 0.0

    def update_position(self, symbol: str, quantity: int, price: float):
        super().update_position(symbol, quantity, price)
        fee, self._uncharged = self._uncharged, 0.0
        self.fills.append(Fill(self._clock(), symbol, quantity, price, fee))

    def charge(self, cost: float):
        """Take a fill's cost out of P&L; it is listed with the next fill recorded."""
        self.realized_pnl -= cost
        self.total_fees += cost
        self._uncharged += cost


@dataclass
class EquityPoint:
    timestamp: float
    realized_pnl: float
    unrealized_pnl: float
    gross_exposure: float

    @property
    def total_pnl(self) -> float:
        return self.realized_pnl + self.unrealized_pnl


@dataclass
class BacktestResult:
    symbols: List[str]
    start: float
    end: float
    quote_count: int
    orders_placed: int
    fills: List[Fill]
    equity: List[EquityPoint]
    final_positions: Dict[str, int]
    realized_pnl: float
    unrealized_pnl: float
    total_fees: float
    halted: bool = False
    per_symbol: Dict[str, dict] = field(default_factory=dict)
    trade_count: int = 0
    # Average P&L per share of our fills marked to the mid at the fill
    # ("fill") and N seconds later ("1s", ...), in dollars; see ReplaySession.
    markouts: Dict[str, float] = field(default_factory=dict)

    @property
    def total_pnl(self) -> float:
        return self.realized_pnl + self.unrealized_pnl

    @property
    def shares_traded(self) -> int:
        return sum(abs(f.quantity) for f in self.fills)

    @property
    def max_drawdown(self) -> float:
        """Largest peak-to-trough drop in total P&L (a positive number, or 0)."""
        peak, worst = 0.0, 0.0
        for point in self.equity:
            peak = max(peak, point.total_pnl)
            worst = max(worst, peak - point.total_pnl)
        return worst

    @property
    def peak_gross_exposure(self) -> float:
        return max((p.gross_exposure for p in self.equity), default=0.0)

    def summary(self) -> str:
        def ts(t):
            return datetime.fromtimestamp(t, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

        per_share = self.total_pnl / self.shares_traded if self.shares_traded else 0.0
        lines = [
            "=== Backtest summary ===",
            f"Period:            {ts(self.start)} -> {ts(self.end)}",
            f"Symbols:           {', '.join(self.symbols)}",
            f"Quotes replayed:   {self.quote_count:,}",
            (f"Trades replayed:   {self.trade_count:,} (passive orders fill against trade prints)"
             if self.trade_count else
             "Trades replayed:   none (orders fill only when quotes cross them; pessimistic)"),
            f"Orders placed:     {self.orders_placed:,}",
            f"Fills:             {len(self.fills):,} ({self.shares_traded:,} shares)",
            f"Realized P&L:      ${self.realized_pnl:,.2f}" + (f" (after ${self.total_fees:,.2f} fees)" if self.total_fees else ""),
            f"Unrealized P&L:    ${self.unrealized_pnl:,.2f} (open inventory marked at last mid)",
            f"Total P&L:         ${self.total_pnl:,.2f} (${per_share:.4f}/share traded)",
            f"Max drawdown:      ${self.max_drawdown:,.2f}",
            *self._markout_lines(),
            f"Peak gross exposure: ${self.peak_gross_exposure:,.2f}",
        ]
        if self.halted:
            lines.append("Trading was halted by a daily P&L limit at the end of the replay.")
        lines.append("")
        lines.append(f"{'Symbol':<8}{'Fills':>8}{'Bought':>10}{'Sold':>10}{'End pos':>10}")
        for symbol in self.symbols:
            s = self.per_symbol.get(symbol, {})
            lines.append(f"{symbol:<8}{s.get('fills', 0):>8}{s.get('bought', 0):>10}"
                         f"{s.get('sold', 0):>10}{self.final_positions.get(symbol, 0):>10}")
        return "\n".join(lines)

    def _markout_lines(self) -> List[str]:
        if not self.markouts:
            return []
        cents = "  ".join(f"{k}: {v * 100:+.2f}c" for k, v in self.markouts.items())
        return [f"Markout/share:     {cents}",
                "                   (vs mid at the fill = spread captured; later = after the market moved)"]

    def write_equity_csv(self, path: str) -> None:
        with open(path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["timestamp", "realized_pnl", "unrealized_pnl", "total_pnl", "gross_exposure"])
            for p in self.equity:
                writer.writerow([f"{p.timestamp:.6f}", f"{p.realized_pnl:.4f}", f"{p.unrealized_pnl:.4f}",
                                 f"{p.total_pnl:.4f}", f"{p.gross_exposure:.2f}"])

    def write_fills_csv(self, path: str) -> None:
        with open(path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["timestamp", "symbol", "quantity", "price", "fee"])
            for fill in self.fills:
                writer.writerow([f"{fill.timestamp:.6f}", fill.symbol, fill.quantity,
                                 f"{fill.price:.4f}", f"{fill.fee:.4f}"])


class ReplaySession:
    """The live components wired to a replay clock, fed one quote at a time.

    ``run_backtest`` drives this as fast as it can; the dashboard drives it at
    a chosen speed and draws ``snapshot()`` as it goes.
    """

    def __init__(
        self,
        config_manager: ConfigManager,
        symbols: List[str],
        start_time: float,
        fill_delay: float = 0.0,
        fee_per_share: float = 0.0,
        housekeeping_interval: float = 1.0,
        view_symbols: Optional[Iterable[str]] = None,
    ):
        if not symbols:
            raise ValueError("no symbols to trade (data only contains the SPY benchmark?)")
        self.symbols = list(symbols)
        # The strategy and data service read their symbols from config.
        config_manager.config["symbols"] = list(symbols)

        self.clock = ReplayClock(start_time)
        self.start_time = start_time
        self.position_manager = RecordingPositionManager(self.clock)
        # debug=True only selects the simulated data source, which is never
        # started: quotes are pushed in by feed() instead.
        self.market_data = MarketDataService({}, symbols, debug=True, clock=self.clock)
        # With view quotes the strategy sees one feed (market_data) and the
        # simulated exchange another (book); otherwise they are the same.
        self.view_symbols = set(view_symbols or ())
        self.book = (MarketDataService({}, symbols, debug=True, clock=self.clock)
                     if self.view_symbols else self.market_data)
        self.view_quote_count = 0
        self.broker = SimulatedTradingClient(market_data=self.book, fill_delay=fill_delay,
                                             clock=self.clock)
        self.broker.cost_model = CostModel(config_manager.config.get("costs"), fee_per_share)
        self.broker.on_cost = self.position_manager.charge
        self.order_manager = OrderManager({}, self.position_manager, client=self.broker, clock=self.clock)
        self.risk_manager = RiskManager(config_manager, self.position_manager, clock=self.clock)
        self.strategy = MarketMakingStrategy(config_manager, self.market_data, self.position_manager,
                                             self.order_manager, self.risk_manager, clock=self.clock)
        self.max_quote_age = config_manager.get_market_making_params().get("max_quote_age_seconds")
        self.housekeeping_interval = housekeeping_interval
        self.next_housekeeping = start_time + housekeeping_interval
        self.equity: List[EquityPoint] = []
        self.quote_count = 0
        self.trade_count = 0
        self.last_quote_time = start_time
        # Markouts: each fill waits in a per (symbol, horizon) queue until the
        # first quote after fill time + horizon; the mid before that quote is
        # the one prevailing at the horizon.
        self._fills_seen = 0
        self._markout_wait: Dict[tuple, deque] = {}
        self._markout_sum = {"fill": 0.0, **{f"{h:g}s": 0.0 for h in MARKOUT_HORIZONS}}
        self._markout_shares = dict.fromkeys(self._markout_sum, 0)

    async def start(self):
        await self.strategy.initialize()

    def record(self):
        self.equity.append(EquityPoint(
            timestamp=self.clock(),
            realized_pnl=self.position_manager.realized_pnl,
            unrealized_pnl=self.position_manager.get_total_unrealized_pnl(self.book),
            gross_exposure=self.position_manager.get_total_position_value(self.book),
        ))

    async def _housekeeping(self):
        await run_risk_checks(self.order_manager, self.risk_manager, self.market_data, self.max_quote_age)
        self._collect_fills()
        self.record()

    async def feed(self, event: Event):
        if isinstance(event, TradeEvent):
            await self.feed_trade(event)
        else:
            await self.feed_quote(event)

    async def _advance(self, timestamp: float):
        # Run the periodic checks that fall before this event. Across a long gap
        # (e.g. overnight) run one check (enough to trip the stale-quote guard)
        # and then skip ahead rather than ticking through every second.
        while self.next_housekeeping <= timestamp:
            self.clock.advance_to(self.next_housekeeping)
            await self._housekeeping()
            self.next_housekeeping += self.housekeeping_interval
            if timestamp - self.next_housekeeping > 60 * self.housekeeping_interval:
                self.next_housekeeping = timestamp
        self.clock.advance_to(timestamp)

    def _mid(self, symbol: str) -> Optional[float]:
        data = self.book.get_market_data(symbol)
        if not data or not data.get("bid") or not data.get("ask"):
            return None
        return (data["bid"] + data["ask"]) / 2

    def _add_markout(self, key: str, side: str, qty: int, price: float, mid: Optional[float]):
        if mid is None:
            return
        edge = (mid - price) if side == "buy" else (price - mid)
        self._markout_sum[key] += edge * qty
        self._markout_shares[key] += qty

    def _collect_fills(self):
        log = self.broker.fill_log
        while self._fills_seen < len(log):
            fill_time, symbol, side, qty, price = log[self._fills_seen]
            self._fills_seen += 1
            self._add_markout("fill", side, qty, price, self._mid(symbol))
            for h in MARKOUT_HORIZONS:
                self._markout_wait.setdefault((symbol, h), deque()).append((fill_time + h, side, qty, price))

    def _resolve_markouts(self, symbol: str, now: float):
        for h in MARKOUT_HORIZONS:
            waiting = self._markout_wait.get((symbol, h))
            while waiting and waiting[0][0] <= now:
                _, side, qty, price = waiting.popleft()
                self._add_markout(f"{h:g}s", side, qty, price, self._mid(symbol))

    def markouts(self) -> Dict[str, float]:
        return {k: self._markout_sum[k] / n for k, n in self._markout_shares.items() if n}

    async def feed_trade(self, trade: TradeEvent):
        await self._advance(trade.timestamp)
        await self.broker.on_trade(trade.symbol, trade.price, trade.size)
        self._collect_fills()
        self.trade_count += 1

    async def feed_quote(self, quote: QuoteEvent):
        await self._advance(quote.timestamp)
        self._resolve_markouts(quote.symbol, quote.timestamp)
        if isinstance(quote, ViewQuoteEvent):
            await self.market_data._process_message(quote.symbol, quote.as_quote())
            self._collect_fills()
            self.view_quote_count += 1
            return
        await self.book._process_message(quote.symbol, quote.as_quote())
        if self.book is not self.market_data and quote.symbol not in self.view_symbols:
            # No separate view of this one (e.g. the SPY benchmark): the strategy sees it as is.
            await self.market_data._process_message(quote.symbol, quote.as_quote())
        self._collect_fills()
        self.quote_count += 1
        self.last_quote_time = quote.timestamp

    async def finish(self):
        """Wind down: apply final fills, then pull every resting order."""
        await self.order_manager.update_order_status()
        await self.order_manager.cancel_all_orders()
        self.record()

    def result(self) -> BacktestResult:
        per_symbol: Dict[str, dict] = {s: {"fills": 0, "bought": 0, "sold": 0} for s in self.symbols}
        for fill in self.position_manager.fills:
            stats = per_symbol.setdefault(fill.symbol, {"fills": 0, "bought": 0, "sold": 0})
            stats["fills"] += 1
            stats["bought" if fill.quantity > 0 else "sold"] += abs(fill.quantity)

        return BacktestResult(
            symbols=list(self.symbols),
            start=self.start_time,
            end=self.last_quote_time,
            quote_count=self.quote_count,
            trade_count=self.trade_count,
            markouts=self.markouts(),
            orders_placed=len(self.broker.orders),
            fills=self.position_manager.fills,
            equity=self.equity,
            final_positions=self.position_manager.get_positions(),
            realized_pnl=self.position_manager.realized_pnl,
            unrealized_pnl=self.position_manager.get_total_unrealized_pnl(self.book),
            total_fees=self.position_manager.total_fees,
            halted=not self.risk_manager.trading_allowed,
            per_symbol=per_symbol,
        )


def default_symbols(events: Iterable[Event]) -> List[str]:
    """Every symbol in the data except the SPY benchmark."""
    return sorted({e.symbol for e in events} - {BENCHMARK_SYMBOL})


async def run_backtest(
    quotes: Iterable[Event],
    config_manager: ConfigManager,
    symbols: Optional[List[str]] = None,
    fill_delay: float = 0.0,
    fee_per_share: float = 0.0,
    housekeeping_interval: float = 1.0,
) -> BacktestResult:
    """Replay `quotes` (optionally merged with trades) through the strategy as fast as possible.

    symbols: which symbols to trade. Defaults to every symbol in the data
        except the SPY benchmark (which still feeds the market-bias signal).
    fill_delay: simulated order-entry latency in seconds of replay time.
    housekeeping_interval: how often (in replay seconds) fills are polled and
        risk limits / stale quotes are checked, as main.py does every second.
    """
    quotes = list(quotes)
    if not quotes:
        raise ValueError("no quotes to replay")
    view_symbols = {e.symbol for e in quotes if isinstance(e, ViewQuoteEvent)}
    session = ReplaySession(config_manager, symbols or default_symbols(quotes), quotes[0].timestamp,
                            fill_delay=fill_delay, fee_per_share=fee_per_share,
                            housekeeping_interval=housekeeping_interval, view_symbols=view_symbols)
    await session.start()
    for event in quotes:
        await session.feed(event)
    await session.finish()
    return session.result()


def main(argv=None):
    parser = argparse.ArgumentParser(description="Replay recorded quotes through the market making strategy.")
    parser.add_argument("--quotes", required=True, help="CSV of quotes (timestamp,symbol,bid,ask,bid_size,ask_size)")
    parser.add_argument("--config", default="config.json",
                        help="strategy/risk config (default: config.json; built-in defaults if missing)")
    parser.add_argument("--symbols", nargs="+", help="symbols to trade (default: all in the file except SPY)")
    parser.add_argument("--latency", type=float, default=0.0, help="simulated order-entry latency, seconds")
    parser.add_argument("--fee-per-share", type=float, default=0.0, help="commission/fees per share traded")
    parser.add_argument("--equity-csv", help="write the P&L curve to this CSV")
    parser.add_argument("--fills-csv", help="write every fill to this CSV")
    parser.add_argument("--no-trades", action="store_true",
                        help="ignore the trades file next to the quotes (fill only on quote crossings)")
    parser.add_argument("--verbose", action="store_true", help="log every order, fill and risk rejection")
    args = parser.parse_args(argv)

    # Order rejections by the risk checks are routine during a replay and are
    # logged as warnings, so only show errors unless asked.
    logging.basicConfig(level=logging.INFO if args.verbose else logging.ERROR,
                        format="%(levelname)s - %(message)s")

    quotes = load_events(args.quotes, use_trades=not args.no_trades)
    config_manager = ConfigManager(config_file=args.config)
    result = asyncio.run(run_backtest(quotes, config_manager, symbols=args.symbols,
                                      fill_delay=args.latency, fee_per_share=args.fee_per_share))
    print(result.summary())
    if args.equity_csv:
        result.write_equity_csv(args.equity_csv)
        print(f"\nP&L curve written to {args.equity_csv}")
    if args.fills_csv:
        result.write_fills_csv(args.fills_csv)
        print(f"Fills written to {args.fills_csv}")
    return result


if __name__ == "__main__":
    main()
