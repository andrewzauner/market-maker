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

Usage::

    python -m market_maker.backtest --quotes data/quotes.csv [--config config.json]
"""

import argparse
import asyncio
import csv
import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Dict, Iterable, List, Optional

from market_maker.config_manager import ConfigManager
from market_maker.market_data_service import MarketDataService, parse_alpaca_timestamp
from market_maker.order_manager import OrderManager, SimulatedTradingClient
from market_maker.position_manager import PositionManager
from market_maker.risk_manager import RiskManager
from market_maker.runtime import run_risk_checks
from market_maker.strategy import MarketMakingStrategy

logger = logging.getLogger("MarketMaker")

BENCHMARK_SYMBOL = "SPY"  # used for market bias, not traded unless asked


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


def _parse_timestamp(value: str) -> float:
    try:
        return float(value)
    except ValueError:
        return parse_alpaca_timestamp(value)


def load_quotes_csv(path: str) -> List[QuoteEvent]:
    """Read quotes from CSV, sorted by time (stable for equal timestamps)."""
    quotes = []
    with open(path, newline="") as f:
        for line_no, row in enumerate(csv.DictReader(f), start=2):
            try:
                quotes.append(QuoteEvent(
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
    """PositionManager that logs every fill and charges an optional per-share fee."""

    def __init__(self, clock, fee_per_share: float = 0.0):
        super().__init__({"provider": "alpaca", "debug": True})
        self._clock = clock
        self.fee_per_share = fee_per_share
        self.fills: List[Fill] = []
        self.total_fees = 0.0

    def update_position(self, symbol: str, quantity: int, price: float):
        super().update_position(symbol, quantity, price)
        fee = abs(quantity) * self.fee_per_share
        self.realized_pnl -= fee
        self.total_fees += fee
        self.fills.append(Fill(self._clock(), symbol, quantity, price, fee))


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
            f"Orders placed:     {self.orders_placed:,}",
            f"Fills:             {len(self.fills):,} ({self.shares_traded:,} shares)",
            f"Realized P&L:      ${self.realized_pnl:,.2f}" + (f" (after ${self.total_fees:,.2f} fees)" if self.total_fees else ""),
            f"Unrealized P&L:    ${self.unrealized_pnl:,.2f} (open inventory marked at last mid)",
            f"Total P&L:         ${self.total_pnl:,.2f} (${per_share:.4f}/share traded)",
            f"Max drawdown:      ${self.max_drawdown:,.2f}",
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
    ):
        if not symbols:
            raise ValueError("no symbols to trade (data only contains the SPY benchmark?)")
        self.symbols = list(symbols)
        # The strategy and data service read their symbols from config.
        config_manager.config["symbols"] = list(symbols)

        self.clock = ReplayClock(start_time)
        self.start_time = start_time
        self.position_manager = RecordingPositionManager(self.clock, fee_per_share)
        # debug=True only selects the simulated data source, which is never
        # started: quotes are pushed in by feed() instead.
        self.market_data = MarketDataService({}, symbols, debug=True, clock=self.clock)
        self.broker = SimulatedTradingClient(market_data=self.market_data, fill_delay=fill_delay,
                                             clock=self.clock)
        self.order_manager = OrderManager({}, self.position_manager, client=self.broker, clock=self.clock)
        self.risk_manager = RiskManager(config_manager, self.position_manager, clock=self.clock)
        self.strategy = MarketMakingStrategy(config_manager, self.market_data, self.position_manager,
                                             self.order_manager, self.risk_manager, clock=self.clock)
        self.max_quote_age = config_manager.get_market_making_params().get("max_quote_age_seconds")
        self.housekeeping_interval = housekeeping_interval
        self.next_housekeeping = start_time + housekeeping_interval
        self.equity: List[EquityPoint] = []
        self.quote_count = 0
        self.last_quote_time = start_time

    async def start(self):
        await self.strategy.initialize()

    def record(self):
        self.equity.append(EquityPoint(
            timestamp=self.clock(),
            realized_pnl=self.position_manager.realized_pnl,
            unrealized_pnl=self.position_manager.get_total_unrealized_pnl(self.market_data),
            gross_exposure=self.position_manager.get_total_position_value(self.market_data),
        ))

    async def _housekeeping(self):
        await run_risk_checks(self.order_manager, self.risk_manager, self.market_data, self.max_quote_age)
        self.record()

    async def feed(self, quote: QuoteEvent):
        # Run the periodic checks that fall before this quote. Across a long gap
        # (e.g. overnight) run one check (enough to trip the stale-quote guard)
        # and then skip ahead rather than ticking through every second.
        while self.next_housekeeping <= quote.timestamp:
            self.clock.advance_to(self.next_housekeeping)
            await self._housekeeping()
            self.next_housekeeping += self.housekeeping_interval
            if quote.timestamp - self.next_housekeeping > 60 * self.housekeeping_interval:
                self.next_housekeeping = quote.timestamp
        self.clock.advance_to(quote.timestamp)
        await self.market_data._process_message(quote.symbol, quote.as_quote())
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
            orders_placed=len(self.broker.orders),
            fills=self.position_manager.fills,
            equity=self.equity,
            final_positions=self.position_manager.get_positions(),
            realized_pnl=self.position_manager.realized_pnl,
            unrealized_pnl=self.position_manager.get_total_unrealized_pnl(self.market_data),
            total_fees=self.position_manager.total_fees,
            halted=not self.risk_manager.trading_allowed,
            per_symbol=per_symbol,
        )


def default_symbols(quotes: Iterable[QuoteEvent]) -> List[str]:
    """Every symbol in the data except the SPY benchmark."""
    return sorted({q.symbol for q in quotes} - {BENCHMARK_SYMBOL})


async def run_backtest(
    quotes: Iterable[QuoteEvent],
    config_manager: ConfigManager,
    symbols: Optional[List[str]] = None,
    fill_delay: float = 0.0,
    fee_per_share: float = 0.0,
    housekeeping_interval: float = 1.0,
) -> BacktestResult:
    """Replay `quotes` through the strategy as fast as possible and return the results.

    symbols: which symbols to trade. Defaults to every symbol in the data
        except the SPY benchmark (which still feeds the market-bias signal).
    fill_delay: simulated order-entry latency in seconds of replay time.
    housekeeping_interval: how often (in replay seconds) fills are polled and
        risk limits / stale quotes are checked, as main.py does every second.
    """
    quotes = list(quotes)
    if not quotes:
        raise ValueError("no quotes to replay")
    session = ReplaySession(config_manager, symbols or default_symbols(quotes), quotes[0].timestamp,
                            fill_delay=fill_delay, fee_per_share=fee_per_share,
                            housekeeping_interval=housekeeping_interval)
    await session.start()
    for quote in quotes:
        await session.feed(quote)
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
    parser.add_argument("--verbose", action="store_true", help="log every order, fill and risk rejection")
    args = parser.parse_args(argv)

    # Order rejections by the risk checks are routine during a replay and are
    # logged as warnings, so only show errors unless asked.
    logging.basicConfig(level=logging.INFO if args.verbose else logging.ERROR,
                        format="%(levelname)s - %(message)s")

    quotes = load_quotes_csv(args.quotes)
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
