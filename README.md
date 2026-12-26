# market-maker

An asyncio-based market making bot for US equities, built on the [Alpaca](https://alpaca.markets/) paper/live trading API. It streams quotes, posts two-sided limit orders around the mid price, skews order sizes to manage inventory risk, and enforces daily P&L and position limits.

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
1. Picks up any fills on its resting orders for the symbol, then takes the current bid/ask and computes a mid price and spread.
2. Widens/narrows the quoted spread based on `spread_factor` and a configurable minimum (`min_spread_bps`), centred on the mid. With `vol_spread_factor` the half-spread is also kept at least that many times the move the symbol's mid is expected to make over `vol_horizon_seconds`, from a running per-symbol volatility estimate, so quotes widen when the price moves fast. Optionally the centre moves toward the size-weighted microprice (`microprice_weight`) and against current inventory (`inventory_skew_bps`). Prices round outward to the penny and never cross the market, so both orders rest as maker orders.
3. Sizes orders at `order_size` shares, or `order_notional` dollars of stock when that is set (so a $3 and a $1,000 stock carry similar risk per order), and skews buy/sell order sizes based on current inventory (larger orders on the side that reduces your position) and on broad market direction (via SPY).
4. Runs the resulting order through `RiskManager` (per-symbol limits, total exposure limits, inventory skew limits), which can shrink or reject it.
5. Leaves an order alone if it already rests at the new price and size, so it keeps its place in the queue. Otherwise it cancels the old order (applying any shares that filled before the cancel) and places the new one as a `day` limit order.

A symbol is requoted every `order_refresh_seconds`, or straight away when its mid moves `requote_threshold_bps` from where it was last quoted.

**Broker differences.** The strategy quotes both sides at all times, selling short when flat, which Interactive Brokers (the intended broker for real money) supports on a margin account. Alpaca doesn't: tested on a paper account in December 2026, it rejects a short sale while a buy is open (and the reverse), and any sell larger than the position. So when `main.py` trades live on Alpaca it turns `allow_short` off: the bot bids first, offers what it holds as soon as a fill shows up, and only buys back an existing short. Backtests keep both sides. Old orders on both sides are cancelled before new ones are placed, because an order that could trade against your own resting one is rejected as a potential wash trade.

Fills are applied to `PositionManager` incrementally, so partially filled orders are counted exactly once. If a daily P&L limit halts trading, every resting order is cancelled and the strategy stops requoting until the next day's reset. Stopping the bot with Ctrl+C also cancels every order it placed, retrying for up to 15 seconds until the broker confirms, and logs any order that may still be live.

A cancelled order stays tracked until the broker reports it finished, because Alpaca cancels asynchronously and the order can still fill in the meantime. If a cancel fails, or an accepted one still hasn't gone through by the next requote, the strategy holds off placing another order on that side.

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

### Use the dashboard

```bash
python -m market_maker.dashboard
```

This opens a local page at http://localhost:8765 (only this machine can reach it; `--host`, `--port`, `--data-dir` and `--no-browser` change that).

**Settings** sit at the top and apply to every tab. They're grouped by what they do: Account (starting bankroll, position limits, daily stop), Orders, Pricing and Simulation. Each one has a unit and a one-line explanation; untick *Explanations* for a compact view. *Start from* loads your `config.json`, the recommended settings from `config.example.json`, or the built-in defaults. A dot marks each setting you've changed from that starting point, and *Reset* puts them back. Nothing you change here is written to `config.json`.

**Backtest many days** runs every chosen day × symbol in parallel (5 days of the 74-symbol universe take about 35 seconds on 16 cores):

- Pick days from the calendar (*All*, *Last 5/10/20* or one by one), every downloaded symbol or a list, and whether the strategy sees SIP or only IEX (the free live feed; see [Live data: IEX vs SIP](#live-data-iex-vs-sip)).
- Results treat all symbols as one account starting from the bankroll, with days back to back:
  - total P&L and return on the bankroll, and the ending bankroll
  - max drawdown, and the peak capital in use at any moment across all symbols, as a share of the bankroll
  - days up, with a t-statistic
  - the bankroll's path through every day's trading window, and P&L by day
  - per-symbol results against quoted spread
- Every run is saved to a local SQLite database, `data/market_maker.db`, and listed under *Past runs* with its settings. Click a run to open it again, or *Use these settings* to copy its settings back into the form.

**Watch a replay** runs one downloaded day (up to 12 symbols), or a quote file in `data/`, through the same `MarketMakingStrategy`, `RiskManager`, `OrderManager` and `PositionManager` that `main.py` runs live, at 1× to max speed. The simulated broker fills orders against the recorded market. You can pause, change speed or stop. The page updates ten times a second with:

- P&L, the bankroll, drawdown, fills and orders, and whether a risk limit has halted trading
- a P&L chart
- a quotes chart per symbol: the market bid–ask, the bot's own resting bid and ask, and a marker for every fill
- positions and recent fills

**Data** lists the downloaded days and downloads more: a date range for the default universe or your own symbols (days already on disk are skipped). It can also fetch a single quote file for replay.

The database is plain SQLite. Open it with any SQLite tool, for example `sqlite3 data/market_maker.db "select id, name, json_extract(summary, '$.total_pnl') from runs"`. It has three tables:

- `runs`: settings and totals
- `run_days`: per-day P&L and a 10-second portfolio curve
- `run_rows`: per symbol-day results

### Get real quote data

Historical quotes come from Alpaca, using the API keys in `config.json` (or the env vars). The downloader uses the **SIP feed**: the consolidated best bid and offer across every US exchange, at full tick resolution, which Alpaca's free plan serves for anything older than 15 minutes. If SIP is refused it falls back to IEX, which only shows one exchange's quotes and is much wider.

```bash
python -m market_maker.download_quotes --symbols AAPL MSFT SPY --start 2026-12-18T15:00:00Z --end 2026-12-18T15:30:00Z --out data/2026-12-18_AAPL_MSFT_SPY.csv
```

The downloader also fetches every trade print for the same window into a file next to the quotes (`...csv` -> `...trades.csv`; skip it with `--no-trades`). The backtester and dashboard pick it up automatically. Trades are what let an order resting at the best price fill when someone sells into it. With quotes alone, an order fills only when the whole market moves through it, which leaves out most of a market maker's normal fills and keeps the worst ones.

Quote data is dense: SPY alone sends about 20,000 quotes a minute, so 30 minutes of AAPL, MSFT and SPY is about 730,000 quotes (roughly 40 MB). The download is fetched and written in 5-minute chunks, so memory use stays flat. Include SPY, because the strategy uses it as a market-direction signal. `data/` is git-ignored.

### Backtest from the command line

```bash
python -m market_maker.backtest --quotes data/2026-12-18_AAPL_MSFT_SPY.csv --equity-csv equity.csv --fills-csv fills.csv
```

The same replay as the dashboard, run as fast as possible, ending with a printed summary: fills, realized and unrealized P&L, max drawdown, peak exposure, markouts, and per-symbol activity.

**Markouts** show where the P&L comes from. For every fill, the summary averages the profit per share against the mid at the moment of the fill (the spread captured) and against the mid 1, 5 and 30 seconds later. A positive number at the fill that turns negative a second later means faster traders are picking the quotes off (adverse selection). Positive markouts with a negative total mean the loss comes from inventory held longer than 30 seconds while the price drifts. It can write the P&L curve and every fill to CSV. Time is simulated, so the refresh throttle, stale-quote guard, 1-second fill polling and daily P&L reset all happen at replayed times. Useful options: `--config` (try different parameters), `--latency 0.05` (order-entry delay in seconds), `--fee-per-share 0.003`, `--symbols AAPL`, `--no-trades` (ignore the trades file), and `--verbose` (log every order and risk rejection). Every symbol in the file except SPY is traded by default; SPY only feeds the market-bias signal.

Any CSV with the header `timestamp,symbol,bid,ask,bid_size,ask_size` works. Timestamps can be RFC 3339 or epoch seconds.

### Test across a universe of symbols

One symbol on one day says little: a market maker's edge is a fraction of a cent a share and the noise is far bigger. `market_maker.universe` runs the same replay over many symbols and days.

```bash
# Quotes and trades for ~75 symbols (mega caps, $3-$30 stocks, mid caps, ETFs), 10:00-10:30 New York time
# each weekday, one file per symbol per day under data/universe/. Re-running skips what is already there.
python -m market_maker.universe download --days 2026-12-14 2026-12-18

# Backtest every symbol-day in parallel with config.json's parameters (--set to override any of them).
# Prints per-symbol totals and the whole book day by day against the bankroll (--bankroll to change it),
# writes data/universe/results.csv, and saves the run to data/market_maker.db for the dashboard.
python -m market_maker.universe backtest --set order_notional=1000 --set vol_spread_factor=3 --set min_spread_bps=10

# Try a grid of parameters; choose on the first 3 days and report what each did on the days after.
python -m market_maker.universe sweep --train-days 3 --grid vol_spread_factor=0,1,2,3 --grid min_spread_bps=5,10,20

# Choose symbols on the first days (by P&L, markouts, or spread against volatility) and check them on the rest.
python -m market_maker.universe select --train-days 3 --rule pnl

# Walk forward day by day: each day, use whichever grid setting made the most over the previous 5 days.
python -m market_maker.universe sweep --lookback 5 --train-days 3 --grid vol_spread_factor=0,2,3

# What the bot would see live on Alpaca's free plan: IEX quotes only (see "Live data: IEX vs SIP" below).
python -m market_maker.universe download --feed iex --days 2026-12-14 2026-12-18
python -m market_maker.universe backtest --view iex --set vol_spread_factor=3 --set min_spread_bps=10
```

Sweeps report two measures for the test days, each with a **t-statistic** (how many standard errors the total is from zero, counting one value per day because symbols move together). Below about 2, a result can't be told apart from luck.

- **P&L** is what you would have made, but most of its day-to-day movement comes from inventory drifting after the trade.
- **30s mark** is every fill marked to the mid 30 seconds later, in dollars. It isolates how good the fills were, so it separates settings with far fewer days.

`--lookback N` adds a rolling walk-forward. Each day it trades the setting that did best over the previous N days (`--choose-by pnl` or `markout`), then reports the total next to the best setting in hindsight, which no one could have chosen in advance.

For thinly traded stocks, `download --batch 20` asks for 20 symbols per request, which makes full days practical, and `--no-benchmark` skips SPY.

The download is about 1.6 GB and 19 million quotes for 74 symbols over 5 days, and takes about 30 minutes. It stays under Alpaca's free-plan limit of 200 requests a minute. Each symbol is replayed on its own with SPY (thinned to one quote a second) as the market-bias benchmark. For every symbol-day the results record what the market looked like: price, quoted spread in cents and bps, how often the spread was one cent, size at the best price, how many times a minute lit volume turned that queue over, and one-minute volatility. Next to that they record fills, P&L and markouts. The portfolio limits apply across symbols in live trading but per symbol here, so read the results as what each name contributes.

What 74 symbols over 44 trading days (Oct 19 - Dec 18, 2026) showed, deciding from SIP quotes, with $1,000 orders, `spread_factor` 0 and 0.2 s latency. Each t is in brackets:

| `vol_spread_factor` | `min_spread_bps` | Shares | P&L | 30s mark | 30s mark per share |
|---|---|---|---|---|---|
| 0 | 5 | 2,733,578 | -$13,429 (-12.5) | -$15,988 (-16.8) | -0.58c |
| 0 | 20 | 528,072 | -$2,066 (-2.9) | -$3,286 (-8.4) | -0.62c |
| 3 | 10 (`config.example.json`) | 220,565 | -$457 (-0.4) | -$1,380 (-6.9) | -0.63c |
| 3 | 20 | 148,782 | +$102 (0.1) | -$998 (-7.4) | -0.67c |
| 5 | 20 | 56,079 | +$443 (0.5) | -$321 (-3.0) | -0.57c |
| 8 | 5 | 66,930 | +$678 (0.6) | -$373 (-2.0) | -0.56c |
| 8 | 20 | 31,559 | +$343 (0.4) | -$229 (-2.5) | -0.73c |

- **No setting has an edge.** All 12 combinations tried (0, 3, 5, 8 by 5, 10, 20 bps) have a negative 30s mark, in both the first and second 22 days. The positive P&Ls are inventory drift, and none can be told apart from zero.
- **Wider quotes lose less because they trade less.** The loss per share stays between 0.5c and 0.75c throughout. Scaling the spread to volatility avoids most of the losing trades but doesn't make the remaining ones better.
- **Choosing settings from recent days didn't help.** Trading the previous 10 days' best setting by P&L lost $565 over the next 34 days (t = -0.5); choosing by 30s mark lost $70 (t = -0.1). The best single setting in hindsight made $639.
- **Short tests mislead.** The `config.example.json` settings made $50 over Dec 14-18 alone, and lost $457 over all 44 days.

`config.example.json` uses $1,000 orders, `vol_spread_factor` 3 and a 10 bps minimum, with `spread_factor` 0 for the reason in [Live data: IEX vs SIP](#live-data-iex-vs-sip). `config.json` keeps whatever you have set.

**The table above was made with two-sided quoting (`allow_short` on), before the bot followed [Alpaca's order rules](#how-it-works).** Under those rules (`allow_short` off, which `main.py` forces when trading live on Alpaca) the bot can only hold long positions. The same 44 days then look like this, with t in brackets:

| `vol_spread_factor` | `min_spread_bps` | P&L, IEX quotes (live free plan) | 30s mark, IEX | P&L, SIP quotes | 30s mark, SIP |
|---|---|---|---|---|---|
| 3 | 10 (`config.example.json`) | -$1,600 (-1.7) | -$365 (-3.3) | -$3,816 (-2.5) | -$1,220 (-6.7) |
| 3 | 20 | -$1,154 (-1.6) | -$290 (-3.2) | -$2,210 (-2.2) | -$698 (-5.2) |
| 5 | 10 | -$820 (-1.1) | -$128 (-1.5) | -$1,651 (-1.7) | -$177 (-1.5) |
| 5 | 20 | -$485 (-0.9) | -$117 (-2.1) | -$862 (-1.6) | -$93 (-1.3) |
| 8 | 10 | -$760 (-1.1) | -$60 (-0.8) | -$1,445 (-1.6) | -$133 (-1.3) |
| 8 | 20 | -$456 (-1.0) | -$50 (-1.1) | -$733 (-1.6) | -$78 (-1.2) |

- **Every setting lost money on both feeds**, by P&L and by 30s mark.
- **Long-only quoting is also a bet on the market.** SPY fell 0.12% on average in these 30-minute windows. In a regression of the `config.example.json` settings' daily P&L on SPY's move, SPY explains about two thirds of the daily variation. The falling market accounts for about $1,560 of the $1,600 lost on IEX, and $2,630 of the $3,816 lost on SIP. With two-sided quoting, SPY explained almost nothing. In a rising market the same exposure would look like profit.

**These results charge no fees and assume cancels take effect instantly.** `config.example.json` now charges Interactive Brokers' fees, which came to $517 over Dec 14-18 alone (see [below](#costs-and-where-there-is-an-edge-at-all)). The simulator now makes a cancel take as long as a new order, so quotes can be hit while they are being pulled. Over Dec 14-18 that turned the two-sided +$50 into -$2, and every older table here and below (apart from the thin-stock ones) is too optimistic in the same way.

Two other ideas were tested on Dec 14-18 only and dropped, because both lost money (the t-statistics here count symbol-days, so they are somewhat overstated):

- **Leaning quotes with the last few seconds' move** (momentum). Mild settings were noise. A weight of 2 lost $618 on the test days (t = -5.3), because leaning toward the move puts the aggressive quote where the price is running.
- **Exiting aged inventory at the best price**: once a position was 10-120 seconds old, the reducing order joined the touch. This lost $175-$509 on the test days (t = -3 to -7). An order at the best price gets the toxic fills, whatever it is for.

### Costs, and where there is an edge at all

**Fees decide the outcome.** Interactive Brokers' tiered plan charges $0.0035 a share with a $0.35 minimum *per order*, so small orders are very expensive. On Dec 1, 8 and 16, 2026 (74 symbols, 0.2 s latency, no exchange rebate assumed):

| Orders | Fees | P&L |
|---|---|---|
| $1,000, no fees | $0 | +$93 |
| $1,000, `ibkr_tiered` | $285 | -$192 |
| $10,000, `ibkr_tiered` (position limits raised to match) | $634 | +$153 (t = 0.3, noise) |

**In heavily traded stocks, the best price has no edge to capture.** Across 44 days of exchange trades in the 74 symbols, the passive side of a trade at the best price earned about half a cent a share in 1-cent-spread stocks, lost it within a second, and stood at -0.3c after a minute, before fees. The figure was the same in three separate periods (25, 10 and 9 days), and no symbol was positive in all three. A gradient-boosted model of book imbalance, recent moves, order flow, queue size and spread found no group of trades that was profitable on days it hadn't seen.

**Thin stocks with wide spreads have an edge at entry, but the bot doesn't turn it into profit.** Trades at the best price were measured in two random samples of NYSE and NASDAQ stocks. In each case the passive side was ahead a minute later when the spread was over 80 bps:

| Sample | Spread over 80 bps, after a minute |
|---|---|
| 40 stocks, 10:00-10:30, 4 days | +22 bps |
| Same stocks, 4 later days used once as a check (t = 3.3) | +11 bps |
| 60 other stocks, 9:45-15:55, 4 days | +7 to +21 bps, more for wider spreads |

The edge is gone after 5 to 15 minutes. Below 40 bps the passive side lost money.

The bot was then replayed on those 60 stocks over 8 full days (Oct 20 to Nov 18, 2026), with $1,500 orders, tiered fees, 0.2 s latency on orders and cancels, and leftover positions sold at the bid or ask. Each stock was replayed alone, so the total ignores a shared account's limit:

| `min_market_spread_bps`, position limit per stock | P&L | Fees |
|---|---|---|
| 80, one order | -$4,274 (t = -6.8) | $2,096 |
| 80, about three orders | -$6,169 (t = -3.9) | $2,563 |
| 200, one order | -$352 (t = -0.9) | $406 |
| 200, about three orders | -$105 (t = -0.1) | $485 |

- **Entries are good, exits aren't.** Opening fills were 16 bps ahead after a minute, but offers that close a position wait too long. The edge fades first, and fees take about 5 bps of everything traded.
- **Quoting exits closer to the mid made it worse**, on 3 full days: -$3,090 to -$4,199 instead of -$1,678. Those offers get picked off.
- **Waiting for calm helps.** In the first sample, fills on orders under 2 seconds old were the worst, and `calm_seconds` 15 cut the loss before fees from $759 to $439. On 2 full days it cut the loss after fees from $1,595 to $1,188.
- **Picking stocks by past results doesn't work.** P&L on even days didn't predict odd days (correlation -0.09).

No setting made money, so 8 more downloaded days (Nov 23 to Dec 18) were left unused, to check a future idea on. The data is in `data/universe_thin` and `data/universe_thin_day`.

### Slower rules: holding for weeks

`market_maker/daily.py` tests rules that pick stocks at one day's close, trade at the next open and hold for weeks. It is for research only and places no orders.

```bash
# Daily prices since 2016, companies that were later bought or went bust included (about 30 minutes, 100 MB in data/daily/).
python -m market_maker.daily download

# 6-month momentum: the 20 best of the 500 most-traded stocks, reviewed monthly, against SPY. --rule random is the control.
python -m market_maker.daily backtest --start 2017-01-01 --end 2021-12-31

# The same, checked every day instead of every month.
python -m market_maker.daily backtest --every day
```

**Delisted companies matter.** Alpaca's asset list leaves out many of them (Twitter, Activision, Silicon Valley Bank), but still serves their prices, so the download asks for every possible ticker of up to four letters. Tickers reused by another company are split, and companies that changed ticker are counted once.

**No rule tested so far has a proven edge.** Rules were chosen on 2017-2021 and checked once on 2022 to Dec 22, 2026, with $10,000 and `ibkr_tiered` fees. Slippage is assumed: 0.02% for ETFs, 0.05% for stocks. "Sharpe" is return above T-bills for the risk taken:

| Rule | Yearly 2017-2021 | Yearly 2022-2026 | Worst drop 2022-2026 | Sharpe 2022-2026 |
|---|---|---|---|---|
| Hold SPY | 18.3% | 10.5% | -24% | 0.44 |
| 6-month momentum, 20 stocks | 30.8% | 21.3% | -45% | 0.57 |
| Last week's losers among the top fifth by momentum, 20 stocks | 26.1% | 17.1% | -37% | 0.51 |
| 20 random stocks | 12.4% | 5.8% | -28% | 0.19 |
| Trend following across 8 asset classes | 7.2% | 5.8% | -7% | 0.29 |
| Buying dips in SPY, QQQ, IWM and MDY | 10.1% | 0.7% | -13% | -0.32 |

Momentum beat SPY in both periods, but it doesn't hold up under closer checks over 2017-2026:

- **It took more risk to get there.** Its Sharpe was 0.67, against 0.70 for SPY and 0.80 for QQQ, with a worst drop of 54%. Its return beyond the market's isn't statistically significant (t = 1.0).
- **It depends on a few months.** January 2021 alone made 81%. Without its best 6 months against SPY, it did slightly worse than SPY.
- **It depends on the universe.** Choosing from the 200, 300 or 1,000 most-traded stocks instead of 500 cuts the yearly return from 25% to 14-18%, with a lower Sharpe than SPY each time.

Weekly versions of buying recent losers paid 8-11% a year in costs. Skipping stocks when SPY was below its 200-day average lowered returns for almost every rule. Both periods have now been used, so a new rule needs new data to be checked on.

#### Paper trial of momentum

New data is the fairest test left, so 6-month momentum runs in an Alpaca paper account, starting from $10,000 of pretend money on Dec 23, 2026. It checks its picks every trading day. It was meant to check monthly, but from the trial's second day it was changed to daily, because daily did no worse in the backtest:

| Checked every | Yearly 2017-2026 | Worst drop | Sharpe |
|---|---|---|---|
| Month | 25.1% | -54% | 0.67 |
| Week | 26.8% | -47% | 0.71 |
| Day | 29.2% | -45% | 0.76 |
| *Hold SPY* | *14.3%* | *-34%* | *0.70* |

The gaps are small enough to be luck. In [Ken French's data](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html) the top tenth of US stocks by 12-month momentum, less an assumed 1.5% a year in costs, beat the market by 4.9% a year for its risk from 1927 to October 2026, but only by 0.6% since 2000. So treat the trial as a check on the trading code and costs: at the backtest's size, telling the edge from luck would take decades.

```bash
python -m market_maker.paper_trial serve     # runs by itself, every trading day at 09:35 New York time
python -m market_maker.paper_trial status    # result so far, after estimated IBKR fees, against SPY; changes nothing
python -m market_maker.paper_trial preview   # what it would trade now; sends nothing
python -m market_maker.paper_trial run       # today's trades, now
```

It can only reach Alpaca's paper address. Its settings are fixed in `market_maker/paper_trial.py`. It keeps its own books in `data/paper_trial.json`: ticker changes, splits and buyouts are followed (a buyout is booked at the last known price), and it stops trading if the books and the account disagree. Dividends are not counted, for the trial or for SPY. Don't trade the same stocks in that account by other means.

**On a NAS** (or any machine that runs Docker and is always on, Intel/AMD or 64-bit ARM). An old laptop is enough: it works for about a minute each trading day on one core, peaks at about 550 MB of memory, and is capped at one core and 1 GB. On a laptop, turn off sleep, also for a closed lid.

1. Copy or clone this repository to the NAS.
2. Copy `.env.example` to `.env` and fill in the Alpaca **paper** keys.
3. To continue a trial, stop it where it runs now and copy its `data/paper_trial.json` into `data/`. Never run two copies.
4. Run `docker compose up -d --build`. It restarts by itself after a reboot.

`docker logs paper-trial` shows what it did, and `docker exec paper-trial python -m market_maker.paper_trial status` shows the result so far. The container turns "unhealthy" if the service hasn't worked for 45 minutes.

### Sixty years of well-known rules

`market_maker/long_history.py` asks whether the famous stock-picking rules, alone or mixed, still beat simply holding the market. It uses [Ken French's data](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html) for all US stocks.

```bash
python -m market_maker.long_history download   # a few MB, into data/french/
python -m market_maker.long_history test       # choose on 1963-1999, check once on 2000 onwards
python -m market_maker.long_history etfs       # the chosen mix as four real funds (needs Alpaca keys)
```

**Nothing here is worth trading instead of SPY.** Of 385 mixes, the surest before 2000 was equal parts momentum, cheap, profitable, and companies buying back shares. The rules, assumed costs and pass mark were committed before the first run. "Edge" is the yearly return beyond the market's after adjusting for risk:

| Period | Mix, yearly | Market, yearly | Edge | t |
|---|---|---|---|---|
| Jul 1963 - Dec 1999 (chosen on this) | 15.8% | 12.6% | +2.7% | 5.5 |
| 2000 - Oct 2026 | 9.9% | 8.4% | +1.5% | 2.1 |
| 2013 - Oct 2026 | 15.3% | 14.7% | +0.2% | 0.2 |
| Real funds: MTUM, VLUE, QUAL, PKW, Feb 2016 - Nov 2026 | 14.2% | 14.8% | -0.8% | -0.6 |

It narrowly passed the mark set in advance, but the checks run afterwards don't back it up:

- **The edge is the dot-com crash.** Starting in 2003 instead of 2000 leaves +0.1% a year (t = 0.2).
- **Real funds following the same four ideas lost to SPY.** So did each fund on its own.
- **It needs low costs.** Another 0.5% a year takes t down to 1.4.
- **A good record before 2000 said nothing about what came after.** Across the 385 mixes the correlation between the two is 0.03.

Holding the market only while it is above its 10-month average earned the same 8.4% a year as the market since 2000, with a worst drop of 18% instead of 50%. Since 2013 it earned 10.6% against 14.7%. That makes it a way to take less risk, not to earn more. Taxes are not counted anywhere here.

### Live data: IEX vs SIP

Alpaca's free plan streams only **IEX** quotes in real time. IEX is one exchange whose book is often wider than the consolidated (SIP) quote and sometimes stale against it. Every backtest above decides from SIP quotes, which a free-plan bot never sees. The live feed is set by `api.data_feed` (`"iex"` by default, `"sip"` with a paid data plan).

`download --feed iex` saves each symbol's IEX quotes next to its SIP file (`AAPL.iex.csv`). `backtest --view iex` and `sweep --view iex` then replay both. The strategy sees only the IEX quotes, as it would live, while fills, markouts and marks use the SIP quotes and trades. This covers two effects: IEX's book can put the "passive" quote somewhere that is really marketable, and it can be stale, so the bot requotes late.

Over Dec 14-18 (74 symbols, `vol_spread_factor` 3, 10 bps minimum, two-sided quoting), deciding from IEX made fills worse at first:

| Strategy decides from | `spread_factor` | Markout at fill | 1s | 30s |
|---|---|---|---|---|
| SIP | 0.2 | +0.92c | -0.16c | -0.66c |
| SIP | 0 | +0.88c | -0.21c | -0.70c |
| IEX | 0.2 | -0.19c | -0.76c | -0.75c |
| IEX | 0 | +0.33c | -0.35c | -0.46c |

With `spread_factor` 0.2 the bot quotes 10% inside IEX's spread. IEX's spread is often wider than the real one, so that quote often lands at or through the real best price, and fills there lose money. With `spread_factor` 0 the bot never quotes inside IEX's book. That recovers about half a cent a share and costs nothing when deciding from SIP, where the volatility spread already keeps quotes outside the real spread. `config.example.json` uses 0. Total P&L over these days doesn't separate the two (t about 1 either way), because inventory held past 30 seconds swings it by more than the difference.

Over all 44 days with `spread_factor` 0, IEX fills were worse at the trade (+0.39c against +1.10c for SIP) but better 30 seconds later (-0.39c against -0.63c). The free feed isn't what stops the bot making money.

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

185 unit tests cover `ConfigManager`, `PositionManager`, `RiskManager`, `OrderManager` (including partial fills and the Alpaca request adapter), `MarketDataService` (including the Alpaca stream protocol, reconnects and quote validation, against a fake websocket), the core quoting logic in `MarketMakingStrategy`, the risk-halt, stale-quote and shutdown handling, the quote-replay backtester, trade-print fills, markouts and downloader, the universe download, batch backtest, sweep and walk-forward selection, portfolio totals and the run database, and the dashboard's replay runner, multi-day backtests and server, all against simulated/fake dependencies — no network access required. GitHub Actions runs them on every push to `main` and every pull request (Python 3.11–3.13).

## Configuration reference

| Section | Key | Meaning |
|---|---|---|
| `symbols` | | List of tickers to make markets in. `SPY` is always added automatically as a market-bias benchmark. |
| `api` | `key`, `secret`, `paper_trading` | Alpaca credentials and paper vs. live flag. |
| | `data_feed` | Live quote stream: `"iex"` (default; the only real-time feed on the free plan) or `"sip"` (consolidated, paid plan). |
| `account` | `starting_bankroll` | Capital backtests and replays start from; returns and drawdowns are measured against it. Live trading uses your Alpaca account's real equity. |
| `costs` | `commission_plan` | What backtests charge: `none` (built-in default), `ibkr_tiered` or `ibkr_fixed`. Live trading ignores this section. |
| | `maker_rebate` / `taker_fee` | Exchange rebate and fee per share, passed on by the tiered plan only. |
| `risk_parameters` | `max_position_size` | Max total absolute position value across all symbols. |
| | `max_position_per_symbol` | Max absolute position value per symbol. |
| | `max_daily_loss` / `max_daily_profit` | Trading halts for the rest of the day once that day's P&L (measured from the first check after the daily reset) crosses either bound. |
| | `max_inventory_skew` | Max allowed (long − short) / (long + short) exposure ratio. Only used with `allow_short`. |
| `market_making` | `spread_factor` | Fraction of the observed bid/ask spread to capture (0–1); lower = tighter quotes. |
| | `order_size` | Base order size before inventory/bias skewing. |
| | `allow_short` | Quote both sides whatever the position, selling short when flat (default true). Forced off when trading live on Alpaca, which rejects those orders. |
| | `order_refresh_seconds` | Minimum time between requoting a symbol. |
| | `min_spread_bps` | Floor on the quoted half-spread, in basis points of mid price. |
| | `min_market_spread_bps` | Open positions only while the market's own bid-ask spread is at least this wide; otherwise just work off what is held (default 0 = off). |
| | `calm_seconds` | Open positions only after the mid has stayed within a quarter of the spread for this long; a move pulls opening quotes at once (default 0 = off). |
| | `inventory_skew_bps` | Shift both quotes against inventory by this many bps of price per `order_size` shares held: long quotes lower, short quotes higher (default 0 = off). |
| | `requote_threshold_bps` | Requote a symbol as soon as its mid moves this many bps from where it was last quoted, instead of waiting for `order_refresh_seconds` (default 0 = off). |
| | `microprice_weight` | How far the quote centre moves from the mid toward the size-weighted microprice, from 0 (mid) to 1 (full microprice) (default 0). |
| | `order_notional` | Size each order as this many dollars of stock instead of `order_size` shares (default 0 = use `order_size`). |
| | `vol_spread_factor` | Keep the half-spread at least this many times the mid move expected over `vol_horizon_seconds`, from a running per-symbol estimate (one-second samples, one-minute half-life) (default 0 = off). |
| | `vol_horizon_seconds` | The horizon for `vol_spread_factor` (default 10). |
| | `market_bias_threshold` / `max_bias_adjustment` | Sensitivity and cap for skewing quotes based on SPY movement. |
| | `max_quote_age_seconds` | If no valid quote for a symbol arrives for this long, its resting orders are cancelled and it isn't quoted until data resumes (default 15). |

| `symbol_overrides` | | Per-symbol `market_making` values, e.g. `{"F": {"order_size": 20}}`; anything not listed uses the main settings. |

## Limitations & roadmap

- `strategies/` is an empty placeholder package — there's currently only one strategy (`MarketMakingStrategy` in `market_maker/strategy.py`), not a pluggable strategy interface. Treat the folder as a marker for future work, not working code.
- The quote-replay backtester has no market impact: the bot's own orders never move the recorded quotes or trades, and queue position is an estimate (see below), so treat its P&L as an estimate, not a forecast. Across 74 symbols and 44 days (see [Test across a universe of symbols](#test-across-a-universe-of-symbols)), every setting tried earned the spread at the fill, gave it all back within a second, and was down 0.5–0.75c a share after 30 seconds. Volatility-scaled spreads lose far less in total, by trading less, but no setting had an edge. Alpaca doesn't pass on exchange maker rebates, and the bot joins the back of every queue.
- Restarting the live bot the same day keeps that day's P&L and any daily-limit halt, saved in `data/risk_state_paper.json` or `data/risk_state_live.json` (delete the file to override a halt). Price moves while the bot is stopped don't count toward the daily limits. On startup the bot first cancels open orders left by an earlier run, recognized by their `mmbot-` client order ID; orders you placed yourself are left alone. Then it loads positions from Alpaca, and exits if either step fails. Don't run two copies on one account: starting the second cancels the first one's orders.
- The simulated broker (`SimulatedTradingClient`) fills an order in two ways. (1) The quote crosses it: a buy fills when the ask drops to or below its limit, a sell when the bid reaches or exceeds it, up to the displayed size. A resting order fills at its limit; one that is marketable on arrival fills at the quote. (2) A trade print reaches it, when a trades file is replayed. An order that joins the best price waits behind the size already displayed there. That queue shrinks when the displayed size does (cancels) and when trades print at its price. Once the queue ahead is used up, further trades at that price fill the order. An order that improves on the best price fills on the first trade there. Trades off-exchange (FINRA TRF) or with non-book sale conditions (average price, derivatively priced, out of sequence and so on) are ignored. Large orders go through `partially_filled`. A cancel takes as long to arrive as a new order, and the order can fill until then. There is no hidden liquidity or market impact, and in `examples/simple_run.py` the prices are a synthetic random walk, so simulated P&L there is only a rough guide. The simulated broker learns quotes from the `market_data` passed to `OrderManager`; without it, simulated orders never fill.
