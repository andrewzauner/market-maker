"""Local SQLite database of backtest runs, so results survive restarts and can be compared.

    data/market_maker.db
      runs      one row per run: when, what settings, which days and symbols, totals
      run_days  one row per (run, day): that day's P&L across every symbol, and its
                10-second portfolio curve
      run_rows  one row per (run, day, symbol): the per-replay result

SQLite needs no server and ships with Python; the file can be opened with any
SQLite tool (e.g. ``sqlite3 data/market_maker.db "select * from runs"``).
"""

import json
import os
import sqlite3
import time
from typing import Dict, List, Optional

DEFAULT_PATH = os.path.join("data", "market_maker.db")

ROW_COLUMNS = [
    "day", "symbol", "price", "spread_cents", "spread_bps", "one_tick_pct", "touch_shares",
    "quotes_per_min", "lit_shares_per_min", "lit_dollars_per_min", "turnover_per_min", "vol_bps_1m",
    "spread_to_vol", "quotes", "trades", "orders", "fills", "shares", "realized_pnl", "unrealized_pnl",
    "pnl", "fees", "max_drawdown", "peak_exposure", "end_position", "halted", "markout_fill",
    "markout_1s", "markout_5s", "markout_30s", "seconds", "error",
]
TEXT_COLUMNS = {"day", "symbol", "error"}

SCHEMA = f"""
CREATE TABLE IF NOT EXISTS runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created REAL NOT NULL,
    finished REAL,
    status TEXT NOT NULL,              -- running, done, cancelled, failed
    kind TEXT NOT NULL,                -- backtest (many days) or replay (watched live)
    name TEXT,
    days TEXT NOT NULL,                -- JSON list
    symbols TEXT,                      -- JSON list, or null for every symbol on disk
    feed TEXT NOT NULL DEFAULT 'sip',  -- what the strategy saw: sip, or iex (fills still on sip)
    bankroll REAL NOT NULL,
    latency REAL NOT NULL DEFAULT 0,
    fee_per_share REAL NOT NULL DEFAULT 0,
    config TEXT NOT NULL,              -- JSON: the full strategy/risk config used
    summary TEXT                       -- JSON: portfolio totals (see universe.portfolio_summary)
);
CREATE TABLE IF NOT EXISTS run_days (
    run_id INTEGER NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    day TEXT NOT NULL,
    pnl REAL, shares REAL, fills REAL, symbols INTEGER, up_symbols INTEGER,
    ending_bankroll REAL, max_drawdown REAL, peak_exposure REAL,
    curve TEXT,                        -- JSON [[epoch seconds, total P&L, gross exposure], ...]
    PRIMARY KEY (run_id, day)
);
CREATE TABLE IF NOT EXISTS run_rows (
    run_id INTEGER NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    {", ".join(f"{c} {'TEXT' if c in TEXT_COLUMNS else 'REAL'}" for c in ROW_COLUMNS)},
    PRIMARY KEY (run_id, day, symbol)
);
"""


class ResultStore:
    def __init__(self, path: str = DEFAULT_PATH):
        self.path = path
        if path != ":memory:":
            os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA foreign_keys = ON")
        self.db.executescript(SCHEMA)

    def close(self):
        self.db.close()

    def create_run(self, *, config: dict, days: List[str], symbols: Optional[List[str]], bankroll: float,
                   kind: str = "backtest", name: Optional[str] = None, feed: str = "sip",
                   latency: float = 0.0, fee_per_share: float = 0.0) -> int:
        config = {k: v for k, v in config.items() if k != "api"}  # never store credentials
        with self.db:
            cur = self.db.execute(
                "INSERT INTO runs (created, status, kind, name, days, symbols, feed, bankroll, latency,"
                " fee_per_share, config) VALUES (?, 'running', ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (time.time(), kind, name, json.dumps(list(days)),
                 json.dumps(list(symbols)) if symbols else None, feed or "sip", bankroll, latency,
                 fee_per_share, json.dumps(config)))
        return cur.lastrowid

    def finish_run(self, run_id: int, rows: List[dict], summary: dict, status: str = "done") -> None:
        """Save a run's per-replay rows and its portfolio summary (with per-day curves)."""
        days = summary.get("days", [])
        with self.db:
            self.db.executemany(
                f"INSERT OR REPLACE INTO run_rows (run_id, {', '.join(ROW_COLUMNS)}) "
                f"VALUES (?, {', '.join('?' * len(ROW_COLUMNS))})",
                [(run_id, *[_cell(r.get(c)) for c in ROW_COLUMNS]) for r in rows])
            self.db.executemany(
                "INSERT OR REPLACE INTO run_days (run_id, day, pnl, shares, fills, symbols, up_symbols,"
                " ending_bankroll, max_drawdown, peak_exposure, curve) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [(run_id, d["day"], d["pnl"], d["shares"], d["fills"], d["symbols"], d.get("up_symbols"),
                  d.get("ending_bankroll"), d["max_drawdown"], d["peak_exposure"],
                  json.dumps(d.get("curve") or [])) for d in days])
            light = {k: v for k, v in summary.items() if k != "days"}
            self.db.execute("UPDATE runs SET status = ?, finished = ?, summary = ? WHERE id = ?",
                            (status, time.time(), json.dumps(light), run_id))

    def fail_run(self, run_id: int, status: str = "failed", message: str = "") -> None:
        with self.db:
            self.db.execute("UPDATE runs SET status = ?, finished = ?, summary = ? WHERE id = ?",
                            (status, time.time(), json.dumps({"message": message}), run_id))

    def delete_run(self, run_id: int) -> None:
        with self.db:
            self.db.execute("DELETE FROM runs WHERE id = ?", (run_id,))

    def list_runs(self, limit: int = 100) -> List[dict]:
        runs = self.db.execute("SELECT * FROM runs ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        return [self._run_dict(r) for r in runs]

    def get_run(self, run_id: int) -> Optional[dict]:
        """A run with its days (and curves) and its per-replay rows."""
        r = self.db.execute("SELECT * FROM runs WHERE id = ?", (run_id,)).fetchone()
        if r is None:
            return None
        run = self._run_dict(r)
        run["config"] = json.loads(r["config"])
        run["day_results"] = [
            {**{k: d[k] for k in d.keys() if k not in ("run_id", "curve")}, "curve": json.loads(d["curve"] or "[]")}
            for d in self.db.execute("SELECT * FROM run_days WHERE run_id = ? ORDER BY day", (run_id,))]
        run["rows"] = [
            {k: row[k] for k in row.keys() if k != "run_id"}
            for row in self.db.execute("SELECT * FROM run_rows WHERE run_id = ? ORDER BY day, symbol", (run_id,))]
        for row in run["rows"]:
            row["halted"] = bool(row["halted"])
        return run

    @staticmethod
    def _run_dict(r: sqlite3.Row) -> dict:
        return {
            "id": r["id"], "created": r["created"], "finished": r["finished"], "status": r["status"],
            "kind": r["kind"], "name": r["name"], "days": json.loads(r["days"]),
            "symbols": json.loads(r["symbols"]) if r["symbols"] else None, "feed": r["feed"],
            "bankroll": r["bankroll"], "latency": r["latency"], "fee_per_share": r["fee_per_share"],
            "params": _strategy_params(json.loads(r["config"])),
            "summary": json.loads(r["summary"]) if r["summary"] else None,
        }


def _cell(v):
    if isinstance(v, bool):
        return int(v)
    return v


def _strategy_params(config: dict) -> Dict[str, object]:
    """The flat key -> value settings a run used, for listing and comparing runs."""
    flat = {}
    for section in ("market_making", "risk_parameters", "account"):
        flat.update(config.get(section) or {})
    return flat
