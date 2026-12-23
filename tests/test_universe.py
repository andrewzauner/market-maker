import os
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from market_maker.backtest import QuoteEvent, TradeEvent, load_quotes_csv
from market_maker.config_manager import ConfigManager
from market_maker import universe as u


def _quote(symbol, ts, bid, ask, size=100):
    return SimpleNamespace(symbol=symbol, timestamp=ts, bid_price=bid, ask_price=ask,
                           bid_size=size, ask_size=size)


class _FakeMarket:
    """Stands in for Alpaca's data client: a quote every 0.25s and a trade every second.

    Prices zig-zag between two levels so the strategy gets filled on both sides.
    Days in `closed` have no data, and symbols in `unknown` never do.
    """

    def __init__(self, closed=(), unknown=()):
        self.closed, self.unknown = set(closed), set(unknown)
        self.quote_requests = []

    def _times(self, request):
        start = request.start.replace(tzinfo=timezone.utc)
        end = request.end.replace(tzinfo=timezone.utc)
        if start.date().isoformat() in self.closed:
            return []
        out, t = [], start
        while t < end:
            out.append(t)
            t += timedelta(seconds=0.25)
        return out[: request.limit] if request.limit else out

    def _price(self, symbol, t):
        base = 10.0 if symbol != "SPY" else 500.0
        return base + (0.02 if int(t.timestamp() // 20) % 2 else 0.0)

    def get_stock_quotes(self, request):
        self.quote_requests.append(request)
        data = {}
        for symbol in request.symbol_or_symbols:
            if symbol in self.unknown:
                continue
            data[symbol] = [_quote(symbol, t, self._price(symbol, t), self._price(symbol, t) + 0.02)
                            for t in self._times(request)]
        return SimpleNamespace(data=data)

    def get_stock_trades(self, request):
        data = {}
        for symbol in request.symbol_or_symbols:
            if symbol in self.unknown:
                continue
            trades = []
            for i, t in enumerate(self._times(request)):
                if i % 4 == 0:
                    bid = self._price(symbol, t)
                    price = bid if (i // 4) % 2 else bid + 0.02  # alternately hit the bid / lift the offer
                    trades.append(SimpleNamespace(symbol=symbol, timestamp=t, price=price, size=500,
                                                  exchange="V", conditions=["@"]))
            data[symbol] = trades
        return SimpleNamespace(data=data)


def test_trading_days_skip_weekends_and_window_is_new_york_time():
    assert u.trading_days("2026-12-11", "2026-12-15") == ["2026-12-11", "2026-12-14", "2026-12-15"]
    start, end = u.window_utc("2026-12-14", "10:00", "10:30")  # EST, UTC-5
    assert start == datetime(2026, 12, 14, 15, 0, tzinfo=timezone.utc)
    assert end == datetime(2026, 12, 14, 15, 30, tzinfo=timezone.utc)
    start, _ = u.window_utc("2026-07-14", "10:00", "10:30")  # EDT, UTC-4
    assert start.hour == 14


def test_download_universe_writes_one_file_per_symbol_day_and_resumes(tmp_path):
    root = str(tmp_path / "universe")
    market = _FakeMarket(closed={"2026-12-15"}, unknown={"GONE"})
    logs = []
    counts = u.download_universe({}, ["AAA", "GONE"], ["2026-12-14", "2026-12-15"], "10:00", "10:02",
                                 root=root, workers=2, client=market, log=logs.append)

    assert counts == {"2026-12-14/SPY": 120, "2026-12-14/AAA": 480, "2026-12-14/GONE": 0}
    assert u.list_days(root) == ["2026-12-14"]  # the closed day left nothing behind
    assert u.list_symbols(root, "2026-12-14") == ["AAA"]
    assert os.path.exists(os.path.join(root, "2026-12-14", "AAA.trades.csv"))
    # The benchmark is thinned to one quote a second.
    bench = load_quotes_csv(os.path.join(root, "2026-12-14", u.BENCHMARK_FILE))
    assert len(bench) == 120 and {q.symbol for q in bench} == {"SPY"}
    assert any("market closed" in line for line in logs)

    # A second run only fetches what is missing (GONE, which is still missing).
    market.quote_requests.clear()
    counts = u.download_universe({}, ["AAA", "GONE"], ["2026-12-14"], "10:00", "10:02",
                                 root=root, client=market, log=logs.append)
    assert counts == {"2026-12-14/GONE": 0}
    fetched = {s for r in market.quote_requests for s in r.symbol_or_symbols}
    assert "AAA" not in fetched


def test_market_stats_time_weights_the_book():
    events = [
        QuoteEvent(0.0, "X", 10.00, 10.01, 100, 300),  # 1 tick, stands 3s
        QuoteEvent(3.0, "X", 10.00, 10.03, 100, 100),  # 3 ticks, stands 1s
        TradeEvent(3.5, "X", 10.00, 50),
        QuoteEvent(4.0, "X", 10.00, 10.01, 100, 100),
        QuoteEvent(1.0, "OTHER", 1, 2),
    ]
    s = u.market_stats(events, "X")
    assert s["quotes"] == 3 and s["trades"] == 1
    assert s["one_tick_pct"] == 75.0
    assert s["spread_cents"] == pytest.approx((3 * 1 + 1 * 3) / 4, abs=0.01)
    assert s["touch_shares"] == round((3 * 200 + 1 * 100) / 4)
    assert s["lit_shares_per_min"] == round(50 / (4 / 60))


def test_config_from_dict_merges_defaults_and_never_touches_disk(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    config = ConfigManager.from_dict({"market_making": {"order_size": 7}})
    config.update_config({"market_making": {"spread_factor": 0.5}})
    assert config.get_market_making_params()["order_size"] == 7
    assert config.get_market_making_params()["spread_factor"] == 0.5
    assert config.get_risk_parameters()["max_daily_loss"] == ConfigManager.DEFAULT_CONFIG["risk_parameters"]["max_daily_loss"]
    assert os.listdir(tmp_path) == []


def test_run_universe_backtests_each_symbol_day(tmp_path):
    root = str(tmp_path / "universe")
    market = _FakeMarket()
    u.download_universe({}, ["AAA", "BBB"], ["2026-12-14", "2026-12-15"], "10:00", "10:05",
                        root=root, client=market, log=lambda *_: None)
    config = {"market_making": {"order_size": 1, "order_refresh_seconds": 2, "min_spread_bps": 1,
                                "spread_factor": 0.0},
              "risk_parameters": {"max_position_per_symbol": 100, "max_inventory_skew": 1}}

    rows = u.run_universe(config, root=root, workers=1, log=lambda *_: None)

    assert [(r["day"], r["symbol"]) for r in rows] == [
        ("2026-12-14", "AAA"), ("2026-12-14", "BBB"), ("2026-12-15", "AAA"), ("2026-12-15", "BBB")]
    for r in rows:
        assert "error" not in r, r.get("error")
        assert r["fills"] > 0 and r["price"] == pytest.approx(10.01, abs=0.02)
        assert r["markout_fill"] is not None

    out = tmp_path / "results.csv"
    u.write_results(rows, str(out))
    again = u.read_results(str(out))
    assert again[0]["pnl"] == pytest.approx(rows[0]["pnl"])
    stats = u.by_symbol(again)
    assert set(stats) == {"AAA", "BBB"} and stats["AAA"]["days"] == 2
    assert "AAA" in u.format_table(stats)


def test_run_universe_reports_a_broken_file_instead_of_failing(tmp_path):
    root = tmp_path / "universe"
    (root / "2026-12-14").mkdir(parents=True)
    (root / "2026-12-14" / "BAD.csv").write_text("timestamp,symbol,bid,ask\nnot-a-time,BAD,1,2\n")
    rows = u.run_universe({}, root=str(root), workers=1, log=lambda *_: None)
    assert rows[0]["symbol"] == "BAD" and "error" in rows[0]


def _row(day, symbol, pnl, shares, mk1s=0.0):
    return {"day": day, "symbol": symbol, "pnl": pnl, "shares": shares, "fills": shares,
            "markout_1s": mk1s, "error": None}


def test_walk_forward_chooses_on_training_days_and_scores_on_later_ones():
    rows = [
        _row("d1", "GOOD", 5.0, 100), _row("d2", "GOOD", 3.0, 100),
        _row("d1", "BAD", -4.0, 100), _row("d2", "BAD", 6.0, 100),
        _row("d1", "MEH", 1.0, 100), _row("d2", "MEH", -1.0, 100),
        _row("d1", "IDLE", 0.0, 0), _row("d2", "IDLE", 0.0, 0),  # never filled: no score
    ]
    wf = u.walk_forward(rows, 1, u.SELECTION_RULES["pnl"], top=1)
    assert wf["train_days"] == ["d1"] and wf["test_days"] == ["d2"]
    assert wf["chosen"] == ["GOOD"]
    assert wf["test_chosen"]["pnl"] == 3.0
    assert wf["test_all"]["pnl"] == 8.0

    with pytest.raises(ValueError):
        u.walk_forward(rows, 2, u.SELECTION_RULES["pnl"])


def test_overrides_go_to_the_right_config_section():
    assert u._parse_override("order_size=3") == {"market_making": {"order_size": 3}}
    assert u._parse_override("max_daily_loss=50") == {"risk_parameters": {"max_daily_loss": 50}}
    assert u._parse_override("max_quote_age_seconds=5") == {"market_making": {"max_quote_age_seconds": 5}}


def test_expand_grid_and_apply_params():
    combos = u.expand_grid({"spread_factor": [0, 0.5], "max_inventory_skew": [1]})
    assert combos == [{"spread_factor": 0, "max_inventory_skew": 1},
                      {"spread_factor": 0.5, "max_inventory_skew": 1}]
    config = u.apply_params({"market_making": {"order_size": 3}}, combos[1])
    assert config == {"market_making": {"order_size": 3, "spread_factor": 0.5},
                      "risk_parameters": {"max_inventory_skew": 1}}


def test_sweep_replays_each_symbol_day_once_per_config(tmp_path):
    root = str(tmp_path / "universe")
    u.download_universe({}, ["AAA"], ["2026-12-14", "2026-12-15"], "10:00", "10:05",
                        root=root, client=_FakeMarket(), log=lambda *_: None)
    base = {"market_making": {"order_size": 1, "order_refresh_seconds": 2, "min_spread_bps": 1},
            "risk_parameters": {"max_position_per_symbol": 100, "max_inventory_skew": 1}}
    combos = u.expand_grid({"spread_factor": [0.0, 0.9], "order_size": [1, 2]})
    rows = u.run_configs([u.apply_params(base, c) for c in combos], root=root, workers=1)

    assert len(rows) == 4 * 2  # configs x symbol-days
    assert {r["config_id"] for r in rows} == {0, 1, 2, 3}
    summary = u.summarize_sweep(rows, combos, train_days=1)
    assert [s["config_id"] for s in summary] == [0, 1, 2, 3]
    for line, combo in zip(summary, combos):
        assert {k: line[k] for k in combo} == combo
        mine = [r for r in rows if r["config_id"] == line["config_id"]]
        assert line["train_pnl"] == pytest.approx(sum(r["pnl"] for r in mine if r["day"] == "2026-12-14"), abs=0.01)
        assert line["test_pnl"] == pytest.approx(sum(r["pnl"] for r in mine if r["day"] == "2026-12-15"), abs=0.01)
    # Bigger orders trade more shares under the same spread setting.
    assert summary[1]["train_shares"] > summary[0]["train_shares"]
    assert "spread_factor" in u.format_sweep(summary, ["spread_factor", "order_size"])


def test_t_stat_measures_the_total_against_its_noise():
    assert u.t_stat([1.0]) is None and u.t_stat([2.0, 2.0]) is None  # too few / no spread
    assert u.t_stat([1.0, -1.0, 1.0, -1.0]) == 0.0
    assert u.t_stat([1.0, 2.0, 3.0]) == pytest.approx(2.0 / (1.0 / 3 ** 0.5), abs=0.01)


def test_rolling_walk_forward_uses_only_earlier_days():
    combos = [{"k": "a"}, {"k": "b"}]
    rows = []
    # a wins d1-d2 then loses; b is the reverse.
    for day, a, b in [("d1", 5, -1), ("d2", 5, -1), ("d3", -4, 3), ("d4", -4, 3)]:
        rows += [{"config_id": 0, "day": day, "symbol": "X", "pnl": a},
                 {"config_id": 1, "day": day, "symbol": "X", "pnl": b}]
    wf = u.rolling_walk_forward(rows, combos, lookback=2)
    # d3 is chosen on d1-d2 (a leads), d4 on d2-d3 (b leads, 2 to 1).
    assert [(s["day"], s["config_id"]) for s in wf["steps"]] == [("d3", 0), ("d4", 1)]
    assert wf["pnl"] == -1
    assert wf["hindsight"] == {"config_id": 1, "params": {"k": "b"}, "pnl": 6}
    with pytest.raises(ValueError):
        u.rolling_walk_forward(rows, combos, lookback=4)


def test_iex_view_download_and_backtest(tmp_path):
    root = str(tmp_path / "universe")
    market = _FakeMarket()
    quiet = dict(root=root, client=market, log=lambda *_: None)
    u.download_universe({}, ["AAA", "BBB"], ["2026-12-14"], "10:00", "10:02", **quiet)
    market.quote_requests.clear()
    counts = u.download_universe({}, ["AAA"], ["2026-12-14"], "10:00", "10:02", feed="iex", **quiet)

    assert counts == {"2026-12-14/AAA": 480}
    assert {str(r.feed) for r in market.quote_requests if r.limit != 1} == {"DataFeed.IEX"}
    assert os.path.exists(u.view_path(root, "2026-12-14", "AAA", "iex"))
    assert not os.path.exists(os.path.join(root, "2026-12-14", "AAA.iex.trades.csv"))
    assert u.list_symbols(root, "2026-12-14") == ["AAA", "BBB"]  # the IEX file isn't a symbol

    config = {"market_making": {"order_size": 1, "order_refresh_seconds": 2, "min_spread_bps": 1},
              "risk_parameters": {"max_position_per_symbol": 100, "max_inventory_skew": 1}}
    rows = {r["symbol"]: r for r in u.run_universe(config, root=root, workers=1, view="iex", log=lambda *_: None)}
    assert "error" not in rows["AAA"] and rows["AAA"]["fills"] > 0
    assert "no IEX quotes" in rows["BBB"]["error"]


def test_combine_curves_holds_each_symbols_last_value():
    a = [[0, 1.0, 100.0], [20, 3.0, 0.0]]
    b = [[10, -2.0, 50.0]]
    assert u.combine_curves([a, b]) == [[0, 1.0, 100.0], [10, -1.0, 150.0], [20, 1.0, 50.0]]


def test_portfolio_summary_compounds_days_on_the_bankroll():
    rows = [
        {"day": "d1", "symbol": "A", "pnl": 30.0, "shares": 100, "fills": 4, "curve": [[0, -20.0, 500.0], [10, 30.0, 0.0]]},
        {"day": "d1", "symbol": "B", "pnl": -10.0, "shares": 50, "fills": 2, "curve": [[0, 0.0, 400.0], [10, -10.0, 0.0]]},
        {"day": "d2", "symbol": "A", "pnl": -5.0, "shares": 20, "fills": 1, "curve": [[0, -5.0, 100.0]]},
        {"day": "d2", "symbol": "B", "error": "boom"},
    ]
    s = u.portfolio_summary(rows, bankroll=1000)
    assert [d["pnl"] for d in s["days"]] == [20.0, -5.0]
    assert [d["ending_bankroll"] for d in s["days"]] == [1020.0, 1015.0]
    assert s["total_pnl"] == 15.0 and s["ending_bankroll"] == 1015.0 and s["return_pct"] == 1.5
    assert s["days"][0]["peak_exposure"] == 900.0  # both symbols held at once
    assert s["peak_exposure"] == 900.0 and s["peak_exposure_pct"] == 90.0
    assert s["days"][0]["max_drawdown"] == 20.0 and s["days"][0]["up_symbols"] == 1
    # The account dipped to 980 at d1's start, then from the 1020 high down to 1015.
    assert s["max_drawdown"] == 20.0 and s["max_drawdown_pct"] == 2.0
    assert s["up_days"] == 1 and s["errors"] == 1 and s["replays"] == 4 and s["cents_per_share"] == 8.824
    assert "Ending bankroll    $1,015.00" in u.format_portfolio(s)


def test_store_round_trips_a_run(tmp_path):
    from market_maker.store import ResultStore

    store = ResultStore(str(tmp_path / "runs.db"))
    rows = [{"day": "d1", "symbol": "A", "pnl": 3.0, "shares": 10, "fills": 2, "halted": False,
             "curve": [[0, 3.0, 10.0]]}]
    run_id = store.create_run(config={"api": {"key": "secret"}, "market_making": {"order_size": 2}},
                              days=["d1"], symbols=None, bankroll=500, name="x")
    store.finish_run(run_id, rows, u.portfolio_summary(rows, 500))
    run = store.get_run(run_id)
    assert run["status"] == "done" and run["params"]["order_size"] == 2 and "api" not in run["config"]
    assert run["summary"]["total_pnl"] == 3.0 and run["day_results"][0]["curve"] == [[0, 3.0, 10.0]]
    assert run["rows"][0]["symbol"] == "A" and run["rows"][0]["halted"] is False
    assert [r["id"] for r in store.list_runs()] == [run_id]


def test_sweep_reports_markouts_by_day_and_walk_forward_can_choose_on_them():
    combos = [{"k": "a"}, {"k": "b"}]
    rows = []
    # a's P&L looks better early on, but its fills go bad within 30 seconds; b's don't.
    for day, a, b in [("d1", 9, 1), ("d2", 9, 1), ("d3", -5, 2), ("d4", -5, 4)]:
        for symbol in ("X", "Y"):
            rows.append({"config_id": 0, "day": day, "symbol": symbol, "pnl": a, "shares": 100, "fills": 1, "markout_30s": -2.0})
            rows.append({"config_id": 1, "day": day, "symbol": symbol, "pnl": b, "shares": 100, "fills": 1, "markout_30s": 1.0})

    a, b = u.summarize_sweep(rows, combos, train_days=2)
    assert a["test_markout"] == -8.0 and b["test_markout"] == 4.0  # 4 rows x 100 shares x cents
    assert b["test_t"] == 3.0  # day totals 4 and 8: mean 6 over a standard error of 2
    assert "30s mark" in u.format_sweep([a, b], ["k"])

    assert u.rolling_walk_forward(rows, combos, lookback=2)["pnl"] == -20  # a, both days
    assert u.rolling_walk_forward(rows, combos, lookback=2, choose_by="markout")["pnl"] == 12


def test_batched_download_writes_the_same_files_without_a_benchmark(tmp_path):
    window = (["2026-12-14"], "10:00", "10:02")
    quiet = {"client": _FakeMarket(unknown={"GONE"}), "log": lambda *_: None}
    single, batched = str(tmp_path / "single"), str(tmp_path / "batched")
    u.download_universe({}, ["AAA", "BBB", "GONE"], *window, root=single, **quiet)
    u.download_universe({}, ["AAA", "BBB", "GONE"], *window, root=batched, batch=3, benchmark=False, **quiet)

    assert u.list_symbols(batched, "2026-12-14") == ["AAA", "BBB"]
    assert not os.path.exists(os.path.join(batched, "2026-12-14", u.BENCHMARK_FILE))
    for name in ("AAA.csv", "AAA.trades.csv", "BBB.csv", "BBB.trades.csv"):
        with open(os.path.join(single, "2026-12-14", name)) as a, open(os.path.join(batched, "2026-12-14", name)) as b:
            assert sorted(a) == sorted(b)
    assert not os.path.exists(os.path.join(batched, "2026-12-14", "_partial"))
