import numpy as np
import pandas as pd
import pytest

from market_maker import daily

DAYS = pd.bdate_range("2020-01-01", "2020-06-30")


def make_panel(closes: dict, rank=None):
    close = pd.DataFrame(closes, index=DAYS, dtype=float)
    ones = pd.DataFrame(1.0, index=DAYS, columns=close.columns)
    return {"open": close.copy(), "high": close, "low": close, "close": close, "volume": ones,
            "rank": ones if rank is None else rank,
            "reference": pd.DataFrame({"SPY": 100.0, "BIL": 100.0}, index=DAYS)}


def score_for(panel, **scores):
    return pd.DataFrame({s: float(v) for s, v in scores.items()}, index=DAYS)[list(panel["close"].columns)]


def run(panel, score, **kw):
    kw = {"holdings": 1, "slippage_bps": 0.0, "costs": {"commission_plan": "none"}, **kw}
    return daily.backtest(panel, score, "2020-01-02", "2020-06-30", **kw)


def test_buys_at_the_open_after_the_signal_not_at_the_signal_close():
    panel = make_panel({"A": np.full(len(DAYS), 10.0)})
    signal = DAYS.get_loc(pd.Timestamp("2020-01-31"))
    panel["open"].iloc[signal + 1:] = 20.0
    panel["close"].iloc[signal + 1:] = 20.0
    # The jump happens overnight, before the order can trade, so it must not be earned.
    assert run(panel, score_for(panel, A=1))["equity"].iloc[-1] == pytest.approx(10_000)


def test_commission_minimum_is_charged_per_order():
    panel = make_panel({"A": np.full(len(DAYS), 100.0)})
    out = run(panel, score_for(panel, A=1), costs=None)
    assert out["trades"] == 1
    assert out["costs"] == pytest.approx(0.35)  # 100 shares x $0.0035


def test_takeover_pays_last_price_and_collapse_pays_nothing():
    n, end = len(DAYS), 60
    bought, failed = np.full(n, 10.0), np.full(n, 10.0)
    failed[end - 3:end] = 3.0
    bought[end:] = failed[end:] = np.nan
    final = daily.final_prices(pd.DataFrame({"BOUGHT": bought, "FAILED": failed, "ALIVE": 5.0}, index=DAYS))
    assert final.iloc[-1].to_dict() == {"BOUGHT": 10.0, "FAILED": 0.0, "ALIVE": 5.0}

    panel = make_panel({"FAILED": failed})
    assert run(panel, score_for(panel, FAILED=1))["equity"].iloc[-1] == pytest.approx(0)


def test_only_picks_from_the_universe_of_that_day():
    rank = pd.DataFrame({"BIG": 1.0, "SMALL": 501.0}, index=DAYS)
    panel = make_panel({"BIG": np.full(len(DAYS), 10.0), "SMALL": np.linspace(10, 100, len(DAYS))}, rank)
    assert run(panel, score_for(panel, BIG=1, SMALL=2))["equity"].iloc[-1] == pytest.approx(10_000)


def test_momentum_ignores_the_latest_month():
    close = pd.DataFrame({"A": np.full(len(DAYS), 10.0)}, index=DAYS)
    close.iloc[-20:] = 50.0
    assert daily.momentum({"close": close}, months=3)["A"].iloc[-1] == 0


def test_reused_ticker_is_split_and_latest_company_keeps_the_symbol():
    days = np.concatenate([np.arange("2018-01-01", "2018-06-01", dtype="datetime64[D]"),
                           np.arange("2020-01-01", "2020-06-01", dtype="datetime64[D]")])
    out = daily.split_companies("X", days, np.ones((len(days), 5)))
    assert set(out) == {"X", "X#0"}
    assert out["X"][0][0] == np.datetime64("2020-01-01")


def test_renamed_company_is_counted_once():
    rng = np.random.default_rng(1)
    v = rng.integers(10_000, 10 ** 7, (len(DAYS), 2)).astype(float)
    old = v[:, 0].copy()
    old[80:] = np.nan
    volume = pd.DataFrame({"FB": old, "META": v[:, 0], "OTHER": v[:, 1]}, index=DAYS)
    assert daily.find_duplicates(volume.where(volume.isna(), 10.0), volume) == {"FB"}


def test_panel_round_trips_through_disk(tmp_path):
    panel = make_panel({"A": np.linspace(1, 2, len(DAYS))})
    daily.save_panel(panel, str(tmp_path))
    back = daily.load_panel(str(tmp_path))
    np.testing.assert_allclose(back["close"].values, panel["close"].values, rtol=1e-6)
    assert list(back["reference"]) == ["SPY", "BIL"]


def test_one_bad_symbol_does_not_lose_the_rest(monkeypatch):
    client = daily.AlpacaBars("k", "s")

    def get(url, params):
        symbols = params["symbols"].split(",")
        if "BAD" in symbols:
            raise ValueError("400: invalid symbol")
        return {"bars": {s: [{"t": "2020-01-02T05:00:00Z", "o": 1, "h": 1, "l": 1, "c": 1, "v": 1}] for s in symbols}}

    monkeypatch.setattr(client, "get", get)
    assert set(client.bars(["A", "BAD", "C"], "1Day", "2020-01-01", "2020-01-31")) == {"A", "C"}


def test_summary_of_the_market_itself_has_no_alpha():
    rng = np.random.default_rng(2)
    ref = pd.DataFrame({"SPY": 100 * np.cumprod(1 + rng.normal(0, 0.01, len(DAYS))), "BIL": 100.0}, index=DAYS)
    s = daily.summarize(ref["SPY"].pct_change().iloc[1:], ref)
    assert s["beta"] == pytest.approx(1)
    assert s["alpha"] == pytest.approx(0, abs=1e-9)
