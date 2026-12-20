# market-maker

An asyncio-based market making bot for US equities, built on the [Alpaca](https://alpaca.markets/) paper/live trading API. It streams quotes, posts symmetric two-sided limit orders around the mid price, skews order sizes to manage inventory risk, and enforces daily P&L and position limits.

This is a personal research/learning project, not a production trading system. Read [Limitations](#limitations--roadmap) before pointing it at real money.

## How it works

```
main.py
  └─ MarketMakingStrategy       (strategy.py)     — decides quote prices & sizes
       ├─ MarketDataService     (market_data_service.py) — quotes via Alpaca WS, or simulated
       ├─ OrderManager          (order_manager.py)        — places/cancels orders via Alpaca, or simulated
       ├─ PositionManager       (position_manager.py)     — tracks positions, avg price, realized/unrealized P&L
       ├─ RiskManager           (risk_manager.py)          — position limits, daily loss/profit stops, market-bias skew
       └─ ConfigManager         (config_manager.py)        — loads config.json, env var overrides
```

On each quote refresh, the strategy:
1. Takes the current bid/ask and computes a mid price and spread.
2. Widens/narrows the quoted spread based on `spread_factor` and a configurable minimum (`min_spread_bps`).
3. Skews buy/sell order sizes based on current inventory (larger orders on the side that reduces your position) and on broad market direction (via SPY).
4. Runs the resulting order through `RiskManager` (per-symbol limits, total exposure limits, inventory skew limits), which can shrink or reject it.
5. Cancels old orders for the symbol (applying any shares that filled before the cancel) and places the new ones as `day` limit orders.

Fills are applied to `PositionManager` incrementally, so partially filled orders are counted exactly once. If a daily P&L limit halts trading, every resting order is cancelled and the strategy stops requoting until the next day's reset. Stopping the bot with Ctrl+C also cancels every order it placed before exiting.

The live quote stream reconnects automatically with exponential backoff (1s up to 60s) if the websocket drops, and stops retrying only if Alpaca rejects the credentials. One-sided or crossed quotes (e.g. a bid of 0, common on IEX) are ignored rather than used for pricing, and if a symbol's quotes stop arriving for `max_quote_age_seconds`, its orders are cancelled until data resumes.

Every component that talks to a broker (`MarketDataService`, `OrderManager`, `PositionManager`) has a simulated counterpart used automatically when `debug` mode is on, so the whole strategy can run with no API keys and no network access. In debug mode orders fill only when the simulated market crosses their limit price, not on submission.

## Setup

```bash
git clone <this repo>
cd market-maker
python -m venv .venv
.venv\Scripts\activate        # on Windows; use `source .venv/bin/activate` on macOS/Linux
pip install -r requirements.txt
```

### Configuration

Copy the example config and fill in your own Alpaca paper-trading keys:

```bash
copy config.example.json config.json     # Windows
# cp config.example.json config.json     # macOS/Linux
```

`config.json` is git-ignored — it will never be committed. It's deep-merged over the built-in defaults, so you only need to list the keys you want to change (e.g. just `risk_parameters.max_daily_loss`). You can also skip the file entirely and supply credentials via environment variables, which always take precedence:

```bash
set MARKET_MAKER_API_KEY=your-key         # Windows (PowerShell: $env:MARKET_MAKER_API_KEY="your-key")
set MARKET_MAKER_API_SECRET=your-secret
set MARKET_MAKER_DEBUG=true               # force simulated mode regardless of config.json
```

> **Security note:** a previous version of this repo committed a real-looking Alpaca key/secret in `config.json`. If you cloned it before this cleanup, rotate that key in your Alpaca dashboard — removing the file from the latest commit does not remove it from git history.

## Example usage

### Run against simulated data (no API keys needed)

```bash
python examples/simple_run.py
```

Wires up the real `market_maker` package end-to-end — `ConfigManager`, `PositionManager`, `MarketDataService`, `OrderManager`, `RiskManager`, `MarketMakingStrategy` — against simulated market data for 20 seconds, then prints final positions and P&L.

### Watch it trade real quotes in your browser

```bash
python -m market_maker.dashboard
```

This opens a local page at http://localhost:8765. Pick a quote file from `data/`, choose a speed (1× real time up to Max), and press Start. The server replays the quotes through the same `MarketMakingStrategy`, `RiskManager`, `OrderManager` and `PositionManager` that `main.py` runs live, with the simulated broker filling orders against the recorded market. The page updates about ten times a second with:

- total, realized and unrealized P&L, max drawdown, fills and orders placed, and whether a risk limit has halted trading
- a P&L chart over time
- a quotes chart per symbol: the market bid–ask, the bot's own resting bid and ask, and a marker for every fill
- current positions and a running list of fills

You can pause, change speed mid-run, or stop. "Strategy parameters" lets you change spread factor, order size, requote interval, minimum spread, inventory skew, per-symbol limit, order latency and fees for a run without touching `config.json`. "Download more quotes from Alpaca" fetches another day and time window straight into `data/`. The server only listens on this machine (`--host` to change, `--port`, `--data-dir`, `--no-browser`).

### Get real quote data

Historical quotes come from Alpaca, using the API keys in `config.json` (or the env vars). The downloader uses the **SIP feed**: the consolidated best bid and offer across every US exchange, at full tick resolution, which Alpaca's free plan serves for anything older than 15 minutes. If SIP is refused it falls back to IEX, which only shows one exchange's quotes and is much wider.

```bash
python -m market_maker.download_quotes --symbols AAPL MSFT SPY --start 2026-12-18T15:00:00Z --end 2026-12-18T15:30:00Z --out data/2026-12-18_AAPL_MSFT_SPY.csv
```

Quote data is dense: SPY alone sends about 20,000 quotes a minute, so 30 minutes of AAPL, MSFT and SPY is about 730,000 quotes (roughly 40 MB). The download is fetched and written in 5-minute chunks, so memory use stays flat. Include SPY, because the strategy uses it as a market-direction signal. `data/` is git-ignored.

### Backtest from the command line

```bash
python -m market_maker.backtest --quotes data/2026-12-18_AAPL_MSFT_SPY.csv --equity-csv equity.csv --fills-csv fills.csv
```

The same replay as the dashboard, run as fast as possible, ending with a printed summary: fills, realized and unrealized P&L, max drawdown, peak exposure, and per-symbol activity. It can write the P&L curve and every fill to CSV. Time is simulated, so the refresh throttle, stale-quote guard, 1-second fill polling and daily P&L reset all happen at replayed times. Useful options: `--config` (try different parameters), `--latency 0.05` (order-entry delay in seconds), `--fee-per-share 0.003`, `--symbols AAPL`, and `--verbose` (log every order and risk rejection). Every symbol in the file except SPY is traded by default; SPY only feeds the market-bias signal.

Any CSV with the header `timestamp,symbol,bid,ask,bid_size,ask_size` works. Timestamps can be RFC 3339 or epoch seconds.

### Run a richer standalone backtest

```bash
python examples/backtest.py
```

A self-contained simulator (random-walk prices with market correlation, partial fills, commissions, and injected price shocks) driving a simple inventory-aware quoting loop for about 90 seconds. Prints periodic portfolio reports to the console and to `logs/`. This one doesn't reuse `MarketMakingStrategy` — it's a faster, denser sandbox for testing quoting ideas.

### Run the live bot

```bash
python main.py
```

Uses `config.json` (or environment variables). With `"debug": false` and real credentials this places real paper (or live, if `paper_trading: false`) orders through Alpaca — start with paper trading. With `"debug": true` it runs against simulated data/orders just like the examples above, on a continuous loop instead of a fixed window.

### Run the tests

```bash
pytest
```

97 unit tests cover `ConfigManager`, `PositionManager`, `RiskManager`, `OrderManager` (including partial fills and the Alpaca request adapter), `MarketDataService` (including the Alpaca stream protocol, reconnects and quote validation, against a fake websocket), the core quoting logic in `MarketMakingStrategy`, the risk-halt, stale-quote and shutdown handling, the quote-replay backtester and downloader, and the dashboard's replay runner and server, all against simulated/fake dependencies — no network access required. GitHub Actions runs them on every push to `main` and every pull request (Python 3.11–3.13).

## Configuration reference

| Section | Key | Meaning |
|---|---|---|
| `symbols` | | List of tickers to make markets in. `SPY` is always added automatically as a market-bias benchmark. |
| `api` | `key`, `secret`, `paper_trading` | Alpaca credentials and paper vs. live flag. |
| `risk_parameters` | `max_position_size` | Max total absolute position value across all symbols. |
| | `max_position_per_symbol` | Max absolute position value per symbol. |
| | `max_daily_loss` / `max_daily_profit` | Trading halts for the rest of the day once that day's P&L (measured from the first check after the daily reset) crosses either bound. |
| | `max_inventory_skew` | Max allowed (long − short) / (long + short) exposure ratio. |
| `market_making` | `spread_factor` | Fraction of the observed bid/ask spread to capture (0–1); lower = tighter quotes. |
| | `order_size` | Base order size before inventory/bias skewing. |
| | `order_refresh_seconds` | Minimum time between requoting a symbol. |
| | `min_spread_bps` | Floor on the quoted half-spread, in basis points of mid price. |
| | `market_bias_threshold` / `max_bias_adjustment` | Sensitivity and cap for skewing quotes based on SPY movement. |
| | `max_quote_age_seconds` | If no valid quote for a symbol arrives for this long, its resting orders are cancelled and it isn't quoted until data resumes (default 15). |

## Limitations & roadmap

- `strategies/` is an empty placeholder package — there's currently only one strategy (`MarketMakingStrategy` in `market_maker/strategy.py`), not a pluggable strategy interface. Treat the folder as a marker for future work, not working code.
- The quote-replay backtester has no market impact: the bot's own orders never move the recorded quotes, and fills come from the touch-fill model below (no queue position), so treat its P&L as an estimate, not a forecast.
- `RiskManager` and `PositionManager` are in-memory only; state doesn't persist across restarts, and on startup `PositionManager` trusts whatever Alpaca reports as the current account state.
- The simulated broker (`SimulatedTradingClient`) is a simple touch-fill model: an order rests as `new` until the simulated quote crosses it (a buy fills when the ask drops to or below its limit, a sell when the bid reaches or exceeds it). Each quote fills at most its displayed size, so large orders go through `partially_filled`. A resting order that gets crossed fills at its limit; one that is marketable on arrival fills at the quote. There is no queue position, hidden liquidity or market impact, and in `examples/simple_run.py` the prices are a synthetic random walk, so simulated P&L there is only a rough guide. The simulated broker learns quotes from the `market_data` passed to `OrderManager`; without it, simulated orders never fill.
