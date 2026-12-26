import numpy as np
import pandas as pd
import pytest

from market_maker import long_history as lh

FILE = """Made from CRSP, 1999 edition.
Missing data are -99.99, or -999.

  Value Weight Returns -- Monthly
,Lo 20,Hi 20
200001,   1.00,  -2.00
200002, -99.99,   3.00

  Equal Weight Returns -- Monthly
,Lo 20,Hi 20
200001,   9.00,   9.00
"""


def fake_table(months=800, seed=1):
    rng = np.random.default_rng(seed)
    index = pd.period_range("1963-07", periods=months, freq="M")
    market = pd.Series(rng.normal(0.008, 0.04, months), index)
    table = {lh.MARKET: market, lh.CASH: pd.Series(0.003, index)}
    for rule in (*lh.RULES, lh.TREND):
        table[rule] = market + rng.normal(0, 0.02, months)
    return pd.DataFrame(table)


def test_reads_only_the_first_table_and_blanks_missing_months():
    t = lh.first_table(FILE)
    assert list(t.columns) == ["Lo 20", "Hi 20"] and len(t) == 2
    assert t["Lo 20"].iloc[0] == pytest.approx(0.01) and np.isnan(t["Lo 20"].iloc[1])


def test_measure_recovers_a_known_edge():
    table = fake_table()
    returns = table[lh.CASH] + 0.002 + 0.5 * (table[lh.MARKET] - table[lh.CASH])
    m = lh.measure(returns, table)
    assert m["alpha"] == pytest.approx(0.024) and m["beta"] == pytest.approx(0.5)
    assert lh.measure(table[lh.MARKET], table)["alpha"] == pytest.approx(0, abs=1e-9)


def test_trend_decides_with_last_months_close():
    index = pd.period_range("2000-01", periods=6, freq="M")
    market = pd.Series([0.1, 0.1, 0.1, -0.5, 0.1, 0.1], index)
    held = lh.trend(market, pd.Series(0.0, index), months=2)
    assert held.tolist() == [0.0, 0.0, 0.1, -0.5, 0.0, 0.1]  # takes the crash, then steps aside for a month


def test_the_choice_ignores_later_years():
    table = fake_table()
    before = lh.choose(table)
    table.loc["2000-01":, "momentum"] += 0.5
    assert lh.choose(table) == before


def test_verdict_needs_every_check():
    table = fake_table()
    good = table[lh.MARKET] + 0.005 + np.random.default_rng(2).normal(0, 0.005, len(table))
    assert all(lh.verdict(good, table).values())
    good.loc["2013-01":] -= 0.008
    assert not all(lh.verdict(good, table).values())


def test_fund_returns_run_from_month_end_to_month_end():
    days = pd.to_datetime(["2020-01-02", "2020-01-31", "2020-02-03", "2020-02-28"])
    closes = pd.DataFrame({s: [90.0, 100.0, 50.0, 110.0] for s in (*lh.FUNDS.values(), "SPY", "BIL")}, index=days)
    closes["MTUM"] = [90.0, 100.0, 50.0, 150.0]
    funds = lh.compare_funds(closes)
    assert len(funds) == 1 and funds["MIX"].iloc[0] == pytest.approx((0.5 + 3 * 0.1) / 4)
    assert funds[lh.MARKET].iloc[0] == pytest.approx(0.1)
