import asyncio
import json
from types import SimpleNamespace

import pytest

from market_maker.backtest import QuoteEvent
from market_maker.config_manager import ConfigManager
from market_maker.dashboard.server import DashboardServer, ReplayRunner

T0 = 1_765_000_000.0


@pytest.fixture
def config(tmp_path):
    path = tmp_path / "config.json"
    path.write_text(json.dumps({
        "market_making": {"allow_short": True, "spread_factor": 0.2, "order_size": 2, "order_refresh_seconds": 1, "min_spread_bps": 5},
    }))
    return ConfigManager(config_file=str(path))


def _quotes():
    return [
        QuoteEvent(T0, "AAPL", 99.95, 100.05, 100, 100),
        QuoteEvent(T0 + 0.5, "AAPL", 100.06, 100.16, 100, 100),  # sells into our 100.05 offer
        QuoteEvent(T0 + 1.5, "AAPL", 99.84, 99.94, 100, 100),    # buys at our 99.95 bid
        QuoteEvent(T0 + 2.0, "SPY", 600.0, 600.02, 100, 100),
    ]


async def test_runner_streams_init_ticks_fills_and_summary(config):
    sent = []

    async def send(msg):
        sent.append(msg)

    runner = ReplayRunner(_quotes(), config, send, speed=0)  # as fast as possible
    await runner.run()

    kinds = [m["type"] for m in sent]
    assert kinds[0] == "init" and kinds[-1] == "done"
    assert sent[0]["symbols"] == ["AAPL"]
    assert sent[0]["quote_total"] == 4

    ticks = [m for m in sent if m["type"] == "tick"]
    last = ticks[-1]
    assert last["quotes_done"] == 4
    assert last["fill_count"] == 2
    assert last["realized"] == pytest.approx(0.20)
    assert last["books"]["AAPL"]["position"] == 0
    # Every fill is streamed exactly once across ticks.
    fills = [f for t in ticks for f in t["fills"]]
    assert [(f["qty"], f["price"]) for f in fills] == [(-2, pytest.approx(100.05)), (2, pytest.approx(99.95))]
    assert "=== Backtest summary ===" in sent[-1]["summary"]
    # The drawdown tile uses every 1s equity point, as the summary does.
    assert last["max_drawdown"] == pytest.approx(runner.session.result().max_drawdown)


async def test_runner_paces_replay_time_by_speed(config):
    async def send(msg):
        pass

    # 2s of replay at 20x should take about 0.1s of wall time, not 2s.
    runner = ReplayRunner(_quotes(), config, send, speed=20)
    loop = asyncio.get_running_loop()
    began = loop.time()
    await runner.run()
    elapsed = loop.time() - began

    assert 0.05 < elapsed < 1.0


async def test_runner_can_be_stopped(config):
    sent = []

    async def send(msg):
        sent.append(msg)

    runner = ReplayRunner(_quotes(), config, send, speed=0.01)  # would take minutes
    task = asyncio.create_task(runner.run())
    await asyncio.sleep(0.2)
    runner.stop()
    await asyncio.wait_for(task, timeout=2)

    assert sent[-1]["type"] == "done" and sent[-1]["stopped"] is True


def _write_quotes(path):
    path.write_text(
        "timestamp,symbol,bid,ask,bid_size,ask_size\n"
        + "".join(f"{q.timestamp},{q.symbol},{q.bid},{q.ask},100,100\n" for q in _quotes())
    )


async def test_server_lists_datasets_and_runs_with_param_overrides(tmp_path, config):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    _write_quotes(data_dir / "day.csv")
    server = DashboardServer(str(data_dir), config.config_file)

    hello = server.describe()
    assert [d["name"] for d in hello["datasets"]] == ["day.csv"]
    assert hello["params"]["order_size"] == 2

    sent = []

    async def send(msg):
        sent.append(msg)

    await server.handle({"type": "start", "dataset": "day.csv", "speed": 0,
                         "params": {"order_size": 1, "max_inventory_skew": 1}}, send)
    await asyncio.wait_for(server.runner_task, timeout=5)

    assert sent[-1]["type"] == "done"
    fills = [f for m in sent if m["type"] == "tick" for f in m["fills"]]
    assert {abs(f["qty"]) for f in fills} == {1}  # the order_size override took effect
    # The override applies to that run only, not to config.json.
    assert server.describe()["params"]["order_size"] == 2


async def test_server_rejects_paths_outside_the_data_dir(tmp_path, config):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    _write_quotes(tmp_path / "secret.csv")
    server = DashboardServer(str(data_dir), config.config_file)

    async def send(msg):
        pass

    with pytest.raises(FileNotFoundError):
        await server.handle({"type": "start", "dataset": "../secret.csv", "speed": 0}, send)


def test_http_serves_the_page_and_404s_everything_else(tmp_path, config):
    server = DashboardServer(str(tmp_path), config.config_file)
    connection = SimpleNamespace(respond=lambda status, text: SimpleNamespace(status_code=status.value))

    page = server.process_request(connection, SimpleNamespace(path="/"))
    assert page.status_code == 200
    assert b"<title>Market maker</title>" in page.body
    assert server.process_request(connection, SimpleNamespace(path="/ws")) is None
    assert server.process_request(connection, SimpleNamespace(path="/config.json")).status_code == 404


async def test_server_pairs_quote_files_with_their_trades(tmp_path, config):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    _write_quotes(data_dir / "day.csv")
    (data_dir / "day.trades.csv").write_text(
        "timestamp,symbol,price,size,exchange,conditions\n"
        f"{T0 + 0.2},AAPL,100.05,50,V,@\n"
    )
    _write_quotes(data_dir / "other.csv")
    server = DashboardServer(str(data_dir), config.config_file)

    datasets = {d["name"]: d["trades"] for d in server.describe()["datasets"]}
    assert datasets == {"day.csv": True, "other.csv": False}  # trades files aren't listed on their own

    sent = []

    async def send(msg):
        sent.append(msg)

    await server.handle({"type": "start", "dataset": "day.csv", "speed": 0}, send)
    await asyncio.wait_for(server.runner_task, timeout=5)
    init = next(m for m in sent if m["type"] == "init")
    assert (init["quote_total"], init["trade_total"]) == (4, 1)
    assert "Trades replayed:   1" in sent[-1]["summary"]


async def test_server_backtests_many_days_saves_the_run_and_lists_it(tmp_path, config):
    from market_maker import universe as u
    from tests.test_universe import _FakeMarket

    data_dir = tmp_path / "data"
    days = ["2026-12-14", "2026-12-15"]
    u.download_universe({}, ["AAA", "BBB"], days, "10:00", "10:02", root=str(data_dir / "universe"),
                        client=_FakeMarket(), log=lambda *_: None)
    server = DashboardServer(str(data_dir), config.config_file)
    hello = server.describe()
    assert [d["day"] for d in hello["days"]] == days and hello["days"][0]["symbols"] == 2
    assert {p["group"] for p in hello["param_schema"]} >= {"Account", "Orders", "Pricing", "Simulation"}
    assert hello["params"]["starting_bankroll"] == 25000  # the built-in default

    sent = []

    async def send(msg):
        sent.append(msg)

    await server.handle({"type": "batch", "days": days, "name": "test run",
                         "params": {"starting_bankroll": 10000, "order_size": 1, "order_notional": 0,
                                    "max_position_per_symbol": 1000, "max_inventory_skew": 1,
                                    "latency": 0}}, send)
    await server.batch["task"]

    kinds = [m["type"] for m in sent]
    assert kinds[0] == "batch_started" and "batch_progress" in kinds and "batch_done" in kinds
    (run,) = [m for m in sent if m["type"] == "run"]
    s = run["summary"]
    assert run["run"]["name"] == "test run" and run["run"]["bankroll"] == 10000
    assert run["run"]["params"]["order_size"] == 1
    assert [d["day"] for d in s["days"]] == days and s["day_count"] == 2
    assert s["ending_bankroll"] == pytest.approx(10000 + s["total_pnl"])
    assert s["return_pct"] == pytest.approx(s["total_pnl"] / 100, abs=1e-3)
    assert all(d["curve"] for d in s["days"]) and s["exposure_measured"]
    assert {sym["symbol"] for sym in run["symbols"]} == {"AAA", "BBB"}
    json.dumps(run)  # goes over the websocket as JSON

    listed = server.runs_payload()["runs"]
    assert [r["id"] for r in listed] == [run["run"]["id"]] and listed[0]["status"] == "done"
    assert "api" not in json.dumps(server.store.get_run(run["run"]["id"])["config"])

    # A new page gets the run list and the latest run straight away.
    await server.handle({"type": "load_run", "id": run["run"]["id"]}, send)
    assert sent[-1]["summary"]["total_pnl"] == s["total_pnl"]
    await server.handle({"type": "delete_run", "id": run["run"]["id"]}, send)
    assert sent[-1] == {"type": "runs", "runs": []}


async def test_server_replays_a_downloaded_day(tmp_path, config):
    from market_maker import universe as u
    from tests.test_universe import _FakeMarket

    data_dir = tmp_path / "data"
    u.download_universe({}, ["AAA", "BBB"], ["2026-12-14"], "10:00", "10:01", root=str(data_dir / "universe"),
                        client=_FakeMarket(), log=lambda *_: None)
    server = DashboardServer(str(data_dir), config.config_file)
    sent = []

    async def send(msg):
        sent.append(msg)

    await server.handle({"type": "start", "source": "universe", "day": "2026-12-14", "symbols": ["aaa", "BBB"],
                         "speed": 0, "params": {"starting_bankroll": 5000}}, send)
    await server.runner_task
    init = next(m for m in sent if m["type"] == "init")
    assert set(init["symbols"]) == {"AAA", "BBB"} and init["bankroll"] == 5000
    assert sent[-1]["type"] == "done"
