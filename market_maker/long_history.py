"""Do well-known stock-picking rules still beat the market? Chosen on 1963-1999, checked once on 2000 onwards.

    python -m market_maker.long_history download      # a few MB from Ken French's data library, into data/french/
    python -m market_maker.long_history test
    python -m market_maker.long_history etfs          # the chosen rules as real funds, needs Alpaca keys

Each rule holds the best fifth of US stocks by one measure, weighted by
company size, without shorting. Rules are also combined in equal parts. The
combination with the most convincing record before 2000 is the only one put to
the later years; the rest are printed for context and prove nothing.
"""

import argparse
import io
import itertools
import json
import os
import re
import urllib.request
import zipfile
from typing import Dict, Tuple

import numpy as np
import pandas as pd

ROOT = os.path.join("data", "french")
URL = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/{}_CSV.zip"
MARKET_FILE = "F-F_Research_Data_Factors"
MARKET, CASH = "market", "cash"

# rule: (file, columns averaged to make a fifth of stocks, assumed trading cost per year)
# Rules picked again every month trade far more than those picked once a year.
RULES: Dict[str, Tuple[str, Tuple[str, ...], float]] = {
    "momentum": ("10_Portfolios_Prior_12_2", ("PRIOR 9", "Hi PRIOR"), 0.015),
    "calm": ("Portfolios_Formed_on_VAR", ("Lo 20",), 0.015),
    "low beta": ("Portfolios_Formed_on_BETA", ("Lo 20",), 0.003),
    "cheap (book)": ("Portfolios_Formed_on_BE-ME", ("Hi 20",), 0.003),
    "cheap (earnings)": ("Portfolios_Formed_on_E-P", ("Hi 20",), 0.003),
    "profitable": ("Portfolios_Formed_on_OP", ("Hi 20",), 0.003),
    "slow growing": ("Portfolios_Formed_on_INV", ("Lo 20",), 0.003),
    "buying back": ("Portfolios_Formed_on_NI", ("< 0",), 0.003),
    "past losers": ("10_Portfolios_Prior_60_13", ("Lo PRIOR", "PRIOR 2"), 0.010),
}
TREND, TREND_COST = "trend", 0.002  # the market while above its 10-month average, otherwise cash
MOST_COMBINED = 4

CHOOSE = ("1963-07", "1999-12")
CHECK = ("2000-01", "2100-01")
HALVES = (("2000-01", "2012-12"), ("2013-01", "2100-01"))
PASS_T = 2.0


def download(root: str = ROOT):
    os.makedirs(root, exist_ok=True)
    for name in sorted({MARKET_FILE, *(r[0] for r in RULES.values())}):
        with urllib.request.urlopen(URL.format(name), timeout=60) as r:
            data = r.read()
        zipfile.ZipFile(io.BytesIO(data)).namelist()  # fails here, not later, if it isn't a zip
        with open(os.path.join(root, name + ".zip"), "wb") as f:
            f.write(data)


def first_table(text: str) -> pd.DataFrame:
    """The first table in one of French's files: monthly, value-weighted, in percent. Returned as fractions."""
    header, days, rows = None, [], []
    for line in text.splitlines():
        cells = [c.strip() for c in line.split(",")]
        if re.fullmatch(r"\d{6}", cells[0]) and header:
            days.append(cells[0])
            rows.append([float(c) for c in cells[1:]])
        elif rows:
            break
        elif cells[0] == "" and len(cells) > 1:
            header = cells[1:]
    table = pd.DataFrame(rows, index=pd.PeriodIndex(days, freq="M"), columns=header)
    return table.mask(table <= -99) / 100


def read(name: str, root: str = ROOT) -> pd.DataFrame:
    with zipfile.ZipFile(os.path.join(root, name + ".zip")) as z:
        return first_table(z.read(z.namelist()[0]).decode("latin1"))


def trend(market: pd.Series, cash: pd.Series, months: int = 10) -> pd.Series:
    """Next month's holding is decided by this month's close against its average."""
    level = (1 + market).cumprod()
    above = (level > level.rolling(months).mean()).shift(1, fill_value=False)
    return market.where(above, cash)


def load(root: str = ROOT) -> pd.DataFrame:
    """Monthly returns after costs: one column per rule, plus the market and cash."""
    base = read(MARKET_FILE, root)
    out = {MARKET: base["Mkt-RF"] + base["RF"], CASH: base["RF"]}
    for rule, (name, columns, cost) in RULES.items():
        out[rule] = read(name, root)[list(columns)].mean(axis=1, skipna=False) - cost / 12
    out[TREND] = trend(out[MARKET], out[CASH]) - TREND_COST / 12
    return pd.DataFrame(out).loc[CHOOSE[0]:].dropna()


def combinations(most: int = MOST_COMBINED) -> list:
    names = [*RULES, TREND]
    return [c for n in range(1, most + 1) for c in itertools.combinations(names, n)]


def measure(returns: pd.Series, table: pd.DataFrame) -> dict:
    """`alpha` is the yearly return left after taking out the market's part, `t` how sure it is (2 is the usual bar)."""
    cash = table[CASH].reindex(returns.index)
    excess, market = (returns - cash).values, (table[MARKET].reindex(returns.index) - cash).values
    n, curve = len(returns), (1 + returns).cumprod()
    x = np.column_stack([np.ones(n), market])
    coef = np.linalg.lstsq(x, excess, rcond=None)[0]
    left = excess - x @ coef
    error = np.sqrt(np.linalg.inv(x.T @ x)[0, 0] * (left @ left) / (n - 2))
    return {"yearly": curve.iloc[-1] ** (12 / n) - 1, "swings": returns.std() * 12 ** 0.5,
            "worst": (curve / curve.cummax().clip(lower=1) - 1).min(),
            "sharpe": excess.mean() / excess.std() * 12 ** 0.5,
            "beta": coef[1], "alpha": coef[0] * 12, "t": coef[0] / error if error > 1e-12 else 0.0}


def choose(table: pd.DataFrame) -> tuple:
    """The combination with the surest edge in the early years. Later years are never looked at."""
    early = table.loc[CHOOSE[0]:CHOOSE[1]]
    return max(combinations(), key=lambda c: measure(early[list(c)].mean(axis=1), early)["t"])


def verdict(returns: pd.Series, table: pd.DataFrame) -> dict:
    """The pass mark, set before the later years were looked at. All of it must hold."""
    late = table.loc[CHECK[0]:CHECK[1]]
    whole, market = measure(returns.loc[late.index], late), measure(late[MARKET], late)
    halves = [measure(returns.loc[a:b], late)["alpha"] for a, b in HALVES]
    return {f"edge is unlikely to be luck (t above {PASS_T:g})": whole["t"] > PASS_T,
            "edge in both halves": min(halves) > 0,
            "earned more than the market": whole["yearly"] > market["yearly"]}


# One large, long-running US fund per chosen rule. Prices are after the funds' own fees and trading.
FUNDS = {"momentum": "MTUM", "cheap (book)": "VLUE", "profitable": "QUAL", "buying back": "PKW"}


def compare_funds(closes: pd.DataFrame) -> pd.DataFrame:
    """Monthly returns of an equal mix of the funds, each fund, the market (SPY) and cash (BIL)."""
    monthly = closes.groupby(closes.index.to_period("M")).last().pct_change(fill_method=None).dropna()
    monthly = monthly.rename(columns={"SPY": MARKET, "BIL": CASH})
    monthly.insert(0, "MIX", monthly[list(FUNDS.values())].mean(axis=1))
    return monthly


def fund_closes(config: str) -> pd.DataFrame:
    """Daily closes since 2016, adjusted for splits and dividends."""
    from .daily import AlpacaBars
    with open(config) as f:
        api = json.load(f)["api"]
    today = pd.Timestamp.today()
    last_month_end = (today.to_period("M") - 1).end_time.date().isoformat()
    bars = AlpacaBars(api["key"], api["secret"]).bars([*FUNDS.values(), "SPY", "BIL"], "1Day", "2016-01-01",
                                                      last_month_end)
    return pd.DataFrame({s: pd.Series({pd.Timestamp(r[0]): r[4] for r in rows}) for s, rows in bars.items()})


def show(returns_by_name: dict, table: pd.DataFrame):
    print(f"{table.index[0]} to {table.index[-1]}")
    print(f"{'':18}{'yearly':>8}{'swings':>8}{'worst':>8}{'sharpe':>8}{'beta':>6}{'alpha':>8}{'t':>6}")
    for name, returns in returns_by_name.items():
        m = measure(returns.loc[table.index], table)
        print(f"{name:18}{m['yearly']:>8.1%}{m['swings']:>8.1%}{m['worst']:>8.1%}{m['sharpe']:>8.2f}"
              f"{m['beta']:>6.2f}{m['alpha']:>8.1%}{m['t']:>6.1f}")
    print()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("download", "test", "etfs"))
    parser.add_argument("--config", default="config.json")
    parser.add_argument("--root", default=ROOT)
    args = parser.parse_args(argv)
    if args.command == "download":
        download(args.root)
        return
    if args.command == "etfs":
        funds = compare_funds(fund_closes(args.config))
        show({name: funds[name] for name in funds if name != CASH}, funds)
        return
    table = load(args.root)
    best = choose(table)
    print(f"{len(combinations())} combinations tried on {CHOOSE[0]} to {CHOOSE[1]}. Chosen: {' + '.join(best)}\n")
    chosen = table[list(best)].mean(axis=1)
    shown = {MARKET: table[MARKET], "CHOSEN": chosen, **{r: table[r] for r in (*RULES, TREND)}}
    for start, end in (CHOOSE, CHECK, *HALVES):
        show(shown, table.loc[start:end])
    checks = verdict(chosen, table)
    for what, ok in checks.items():
        print(f"{'yes' if ok else 'NO ':3}  {what}")
    print("PASSED" if all(checks.values()) else "FAILED")


if __name__ == "__main__":
    main()
