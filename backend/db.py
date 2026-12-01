"""DuckDB analytical telemetry store and SQLite operational metadata/audit store."""

from __future__ import annotations

import json
import sqlite3
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

import duckdb
import pandas as pd

from causaltwin.benchmark_data import NodeMetadata


def _utc_now_iso() -> str:
    """Return current UTC ISO-8601 timestamp string."""
    return datetime.now(UTC).isoformat()


def serialize_node_metadata(node_metadata: dict[str, NodeMetadata]) -> str:
    """Serialize a mapping of ``NodeMetadata`` objects to JSON."""
    payload = {
        name: {
            "name": meta.name,
            "role": meta.role,
            "controllable": bool(meta.controllable),
            "tier": int(meta.tier),
            "unit": meta.unit,
            "bounds": list(meta.bounds) if meta.bounds is not None else None,
        }
        for name, meta in node_metadata.items()
    }
    return json.dumps(payload)


def deserialize_node_metadata(raw_json: str | None) -> dict[str, NodeMetadata]:
    """Deserialize JSON metadata back into ``dict[str, NodeMetadata]``."""
    if not raw_json:
        return {}
    parsed = json.loads(raw_json)
    result: dict[str, NodeMetadata] = {}
    for name, item in parsed.items():
        raw_bounds = item.get("bounds")
        bounds = (
            (float(raw_bounds[0]), float(raw_bounds[1]))
            if raw_bounds is not None and len(raw_bounds) == 2
            else None
        )
        result[name] = NodeMetadata(
            name=str(item.get("name", name)),
            role=str(item.get("role", "state")),
            controllable=bool(item.get("controllable", False)),
            tier=int(item.get("tier", 1)),
            unit=str(item.get("unit", "")),
            bounds=bounds,
        )
    return result


class DatabaseManager:
    """Dual local persistence manager backed by DuckDB (telemetry) and SQLite (metadata)."""

    def __init__(
        self,
        duckdb_path: str | Path = Path("data/causaltwin_telemetry.duckdb"),
        sqlite_path: str | Path = Path("data/causaltwin_meta.db"),
    ) -> None:
        self.duckdb_path = str(duckdb_path)
        self.sqlite_path = str(sqlite_path)
        self._lock = threading.RLock()
        self._duck: duckdb.DuckDBPyConnection | None = None
        self._sqlite: sqlite3.Connection | None = None

    def __enter__(self) -> DatabaseManager:
        self.initialize()
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def initialize(self) -> None:
        """Open DuckDB and SQLite connections and ensure schema tables/indexes exist."""
        with self._lock:
            if self.duckdb_path != ":memory:":
                Path(self.duckdb_path).parent.mkdir(parents=True, exist_ok=True)
            if self.sqlite_path != ":memory:":
                Path(self.sqlite_path).parent.mkdir(parents=True, exist_ok=True)

            if self._duck is None:
                self._duck = duckdb.connect(database=self.duckdb_path)
                self._duck.execute(
                    """
                    CREATE TABLE IF NOT EXISTS telemetry_points (
                        run_id          VARCHAR NOT NULL,
                        timestamp_s     DOUBLE NOT NULL,
                        channel         VARCHAR NOT NULL,
                        value           DOUBLE NOT NULL,
                        is_controllable BOOLEAN DEFAULT FALSE
                    );
                    CREATE INDEX IF NOT EXISTS idx_telemetry_run_ts
                        ON telemetry_points (run_id, timestamp_s);

                    CREATE TABLE IF NOT EXISTS discrete_events (
                        run_id        VARCHAR NOT NULL,
                        timestamp_s   DOUBLE NOT NULL,
                        event_type    VARCHAR NOT NULL,
                        severity      DOUBLE DEFAULT 1.0,
                        metadata_json VARCHAR
                    );
                    CREATE INDEX IF NOT EXISTS idx_events_run_ts
                        ON discrete_events (run_id, timestamp_s);
                    """
                )

            if self._sqlite is None:
                self._sqlite = sqlite3.connect(self.sqlite_path, check_same_thread=False)
                self._sqlite.row_factory = sqlite3.Row
                self._sqlite.execute("PRAGMA foreign_keys = ON;")
                self._sqlite.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS runs (
                        run_id         TEXT PRIMARY KEY,
                        dataset_source TEXT NOT NULL,
                        scenario_name  TEXT NOT NULL,
                        seed           INTEGER,
                        status         TEXT NOT NULL,
                        target_var     TEXT NOT NULL DEFAULT 'Failure_Risk',
                        metadata_json  TEXT NOT NULL DEFAULT '{}',
                        created_at     TEXT NOT NULL
                    );

                    CREATE TABLE IF NOT EXISTS causal_graphs (
                        graph_id     TEXT PRIMARY KEY,
                        run_id       TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
                        nodes_json   TEXT NOT NULL,
                        edges_json   TEXT NOT NULL,
                        metrics_json TEXT NOT NULL,
                        created_at   TEXT NOT NULL
                    );

                    CREATE TABLE IF NOT EXISTS intervention_audits (
                        audit_id       TEXT PRIMARY KEY,
                        run_id         TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
                        variable       TEXT NOT NULL,
                        delta_pct      REAL NOT NULL,
                        baseline_risk  REAL NOT NULL,
                        predicted_risk REAL NOT NULL,
                        e_value        REAL,
                        placebo_effect REAL,
                        created_at     TEXT NOT NULL
                    );
                    """
                )
                self._sqlite.commit()

    def close(self) -> None:
        """Close DuckDB and SQLite database connections cleanly."""
        with self._lock:
            if self._duck is not None:
                self._duck.close()
                self._duck = None
            if self._sqlite is not None:
                self._sqlite.close()
                self._sqlite = None

    @property
    def is_connected(self) -> tuple[bool, bool]:
        """Return ``(duckdb_connected, sqlite_connected)`` status flags."""
        return (self._duck is not None, self._sqlite is not None)

    def _require_duck(self) -> duckdb.DuckDBPyConnection:
        if self._duck is None:
            raise RuntimeError("DatabaseManager is not initialized (DuckDB closed).")
        return self._duck

    def _require_sqlite(self) -> sqlite3.Connection:
        if self._sqlite is None:
            raise RuntimeError("DatabaseManager is not initialized (SQLite closed).")
        return self._sqlite

    # ------------------------------------------------------------------
    # SQLite: Runs, Causal Graphs, Intervention Audits
    # ------------------------------------------------------------------

    def create_run(
        self,
        run_id: str,
        dataset_source: str,
        scenario_name: str,
        seed: int | None = None,
        status: str = "created",
        target_var: str = "Failure_Risk",
        node_metadata: dict[str, NodeMetadata] | None = None,
        created_at: str | None = None,
    ) -> dict[str, Any]:
        """Persist a new run record in SQLite."""
        ts = created_at or _utc_now_iso()
        meta_json = serialize_node_metadata(node_metadata or {})
        with self._lock:
            conn = self._require_sqlite()
            conn.execute(
                """
                INSERT INTO runs (
                    run_id, dataset_source, scenario_name, seed, status,
                    target_var, metadata_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (run_id, dataset_source, scenario_name, seed, status, target_var, meta_json, ts),
            )
            conn.commit()
        return {
            "run_id": run_id,
            "dataset_source": dataset_source,
            "scenario_name": scenario_name,
            "seed": seed,
            "status": status,
            "target_var": target_var,
            "node_metadata": node_metadata or {},
            "created_at": ts,
        }

    def update_run_status(self, run_id: str, status: str) -> None:
        """Update lifecycle status (``created`` -> ``discovered`` -> ``ready``) for a run."""
        with self._lock:
            conn = self._require_sqlite()
            conn.execute("UPDATE runs SET status = ? WHERE run_id = ?", (status, run_id))
            conn.commit()

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        """Fetch a single run metadata row from SQLite, or ``None`` if missing."""
        with self._lock:
            conn = self._require_sqlite()
            row = conn.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()
        if row is None:
            return None
        return self._row_to_run_dict(row)

    def list_runs(self) -> list[dict[str, Any]]:
        """List all persisted runs ordered newest-first."""
        with self._lock:
            conn = self._require_sqlite()
            rows = conn.execute("SELECT * FROM runs ORDER BY created_at DESC").fetchall()
        return [self._row_to_run_dict(r) for r in rows]

    @staticmethod
    def _row_to_run_dict(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "run_id": str(row["run_id"]),
            "dataset_source": str(row["dataset_source"]),
            "scenario_name": str(row["scenario_name"]),
            "seed": int(row["seed"]) if row["seed"] is not None else None,
            "status": str(row["status"]),
            "target_var": str(row["target_var"]),
            "node_metadata": deserialize_node_metadata(row["metadata_json"]),
            "created_at": str(row["created_at"]),
        }

    def save_causal_graph(
        self,
        run_id: str,
        nodes: list[dict[str, Any]],
        edges: list[dict[str, Any]],
        metrics: dict[str, Any],
        graph_id: str | None = None,
    ) -> str:
        """Persist a discovered causal graph snapshot to SQLite and return ``graph_id``."""
        gid = graph_id or f"graph-{uuid4().hex[:12]}"
        ts = _utc_now_iso()
        with self._lock:
            conn = self._require_sqlite()
            conn.execute(
                """
                INSERT INTO causal_graphs (
                    graph_id, run_id, nodes_json, edges_json, metrics_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    gid,
                    run_id,
                    json.dumps(nodes),
                    json.dumps(edges),
                    json.dumps(metrics),
                    ts,
                ),
            )
            conn.commit()
        return gid

    def get_latest_causal_graph(self, run_id: str) -> dict[str, Any] | None:
        """Return the most recently discovered causal graph snapshot for ``run_id``."""
        with self._lock:
            conn = self._require_sqlite()
            row = conn.execute(
                """
                SELECT * FROM causal_graphs
                WHERE run_id = ?
                ORDER BY created_at DESC, rowid DESC
                LIMIT 1
                """,
                (run_id,),
            ).fetchone()
        if row is None:
            return None
        return {
            "graph_id": str(row["graph_id"]),
            "run_id": str(row["run_id"]),
            "nodes": json.loads(row["nodes_json"]),
            "edges": json.loads(row["edges_json"]),
            "metrics": json.loads(row["metrics_json"]),
            "created_at": str(row["created_at"]),
        }

    def log_intervention_audit(
        self,
        run_id: str,
        variable: str,
        delta_pct: float,
        baseline_risk: float,
        predicted_risk: float,
        e_value: float | None = None,
        placebo_effect: float | None = None,
        audit_id: str | None = None,
    ) -> str:
        """Record an intervention simulation or recourse audit entry in SQLite."""
        aid = audit_id or f"audit-{uuid4().hex[:12]}"
        ts = _utc_now_iso()
        with self._lock:
            conn = self._require_sqlite()
            conn.execute(
                """
                INSERT INTO intervention_audits (
                    audit_id, run_id, variable, delta_pct,
                    baseline_risk, predicted_risk, e_value, placebo_effect, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    aid,
                    run_id,
                    variable,
                    float(delta_pct),
                    float(baseline_risk),
                    float(predicted_risk),
                    float(e_value) if e_value is not None else None,
                    float(placebo_effect) if placebo_effect is not None else None,
                    ts,
                ),
            )
            conn.commit()
        return aid

    def list_intervention_audits(self, run_id: str) -> list[dict[str, Any]]:
        """Return intervention audit records for ``run_id`` ordered newest-first."""
        with self._lock:
            conn = self._require_sqlite()
            rows = conn.execute(
                """
                SELECT * FROM intervention_audits
                WHERE run_id = ?
                ORDER BY created_at DESC, rowid DESC
                """,
                (run_id,),
            ).fetchall()
        return [
            {
                "audit_id": str(row["audit_id"]),
                "run_id": str(row["run_id"]),
                "variable": str(row["variable"]),
                "delta_pct": float(row["delta_pct"]),
                "baseline_risk": float(row["baseline_risk"]),
                "predicted_risk": float(row["predicted_risk"]),
                "e_value": float(row["e_value"]) if row["e_value"] is not None else None,
                "placebo_effect": (
                    float(row["placebo_effect"]) if row["placebo_effect"] is not None else None
                ),
                "created_at": str(row["created_at"]),
            }
            for row in rows
        ]

    # ------------------------------------------------------------------
    # DuckDB: Continuous Telemetry & Discrete Events
    # ------------------------------------------------------------------

    def insert_telemetry(
        self,
        run_id: str,
        telemetry: pd.DataFrame,
        node_metadata: dict[str, NodeMetadata] | None = None,
        timestamp_col: str = "timestamp",
    ) -> int:
        """Bulk-insert wide telemetry DataFrame into DuckDB ``telemetry_points`` via view melt."""
        if telemetry.empty:
            return 0
        ts_col = timestamp_col if timestamp_col in telemetry.columns else "timestamp_s"
        if ts_col not in telemetry.columns:
            raise ValueError("Telemetry DataFrame must include a 'timestamp' or 'timestamp_s' col.")

        channels = [
            c
            for c in telemetry.columns
            if c != ts_col and pd.api.types.is_numeric_dtype(telemetry[c])
        ]
        if not channels:
            return 0

        sub = telemetry[[ts_col, *channels]].copy()
        long_df = sub.melt(
            id_vars=[ts_col],
            value_vars=channels,
            var_name="channel",
            value_name="value",
        )
        long_df = long_df.dropna(subset=["value"])
        if long_df.empty:
            return 0

        ctrl_map = {name: bool(meta.controllable) for name, meta in (node_metadata or {}).items()}
        insert_df = pd.DataFrame(
            {
                "run_id": run_id,
                "timestamp_s": long_df[ts_col].to_numpy(dtype=float),
                "channel": long_df["channel"].astype(str),
                "value": long_df["value"].to_numpy(dtype=float),
                "is_controllable": long_df["channel"]
                .map(lambda ch: ctrl_map.get(str(ch), False))
                .astype(bool),
            }
        )

        view_name = f"_tmp_tel_{uuid4().hex}"
        with self._lock:
            duck = self._require_duck()
            duck.register(view_name, insert_df)
            try:
                duck.execute(
                    f"""
                    INSERT INTO telemetry_points
                    SELECT run_id, timestamp_s, channel, value, is_controllable
                    FROM {view_name}
                    """
                )
            finally:
                duck.unregister(view_name)
        return len(insert_df)

    def insert_events(
        self,
        run_id: str,
        events: pd.DataFrame | None,
        timestamp_col: str = "timestamp",
    ) -> int:
        """Bulk-insert asynchronous discrete events into DuckDB ``discrete_events``."""
        if events is None or events.empty:
            return 0
        ts_col = timestamp_col if timestamp_col in events.columns else "timestamp_s"
        if ts_col not in events.columns or "event_type" not in events.columns:
            raise ValueError("Events DataFrame must include timestamp and event_type columns.")

        sev = events["severity"].fillna(1.0) if "severity" in events.columns else 1.0
        if "metadata_json" in events.columns:
            meta_series = events["metadata_json"].fillna("{}").astype(str)
        else:
            meta_series = pd.Series(["{}"] * len(events), index=events.index)

        insert_df = pd.DataFrame(
            {
                "run_id": run_id,
                "timestamp_s": events[ts_col].to_numpy(dtype=float),
                "event_type": events["event_type"].astype(str),
                "severity": pd.Series(sev, index=events.index).to_numpy(dtype=float),
                "metadata_json": meta_series,
            }
        )
        view_name = f"_tmp_ev_{uuid4().hex}"
        with self._lock:
            duck = self._require_duck()
            duck.register(view_name, insert_df)
            try:
                duck.execute(
                    f"""
                    INSERT INTO discrete_events
                    SELECT run_id, timestamp_s, event_type, severity, metadata_json
                    FROM {view_name}
                    """
                )
            finally:
                duck.unregister(view_name)
        return len(insert_df)

    def query_telemetry(
        self,
        run_id: str,
        start_s: float | None = None,
        end_s: float | None = None,
        channels: list[str] | None = None,
        limit: int | None = None,
    ) -> pd.DataFrame:
        """Query DuckDB telemetry for ``run_id`` and return wide ``timestamp``-indexed DataFrame."""
        clauses = ["run_id = ?"]
        params: list[Any] = [run_id]

        if start_s is not None:
            clauses.append("timestamp_s >= ?")
            params.append(float(start_s))
        if end_s is not None:
            clauses.append("timestamp_s <= ?")
            params.append(float(end_s))
        if channels:
            placeholders = ", ".join("?" for _ in channels)
            clauses.append(f"channel IN ({placeholders})")
            params.extend(channels)

        where_sql = " AND ".join(clauses)
        sql = (
            f"SELECT timestamp_s, channel, value FROM telemetry_points "
            f"WHERE {where_sql} ORDER BY timestamp_s ASC"
        )

        with self._lock:
            duck = self._require_duck()
            long_df = duck.execute(sql, params).df()

        if long_df.empty:
            return pd.DataFrame(columns=["timestamp"])

        wide = (
            long_df.pivot_table(
                index="timestamp_s",
                columns="channel",
                values="value",
                aggfunc="last",
            )
            .sort_index()
            .reset_index()
        )
        wide = wide.rename(columns={"timestamp_s": "timestamp"})
        wide.columns.name = None

        if channels:
            ordered = ["timestamp", *[c for c in channels if c in wide.columns]]
            wide = wide[ordered]

        if limit is not None and limit > 0:
            wide = wide.iloc[:limit].reset_index(drop=True)
        return wide

    def query_telemetry_windowed(
        self,
        run_id: str,
        bucket_seconds: float,
        start_s: float | None = None,
        end_s: float | None = None,
    ) -> pd.DataFrame:
        """Run analytical time-bucketed aggregation over DuckDB ``telemetry_points``."""
        if bucket_seconds <= 0.0:
            raise ValueError("bucket_seconds must be positive.")

        clauses = ["run_id = ?"]
        params: list[Any] = [float(bucket_seconds), float(bucket_seconds), run_id]
        if start_s is not None:
            clauses.append("timestamp_s >= ?")
            params.append(float(start_s))
        if end_s is not None:
            clauses.append("timestamp_s <= ?")
            params.append(float(end_s))

        where_sql = " AND ".join(clauses)
        sql = f"""
            SELECT
                FLOOR(timestamp_s / ?) * ? AS bucket_s,
                channel,
                AVG(value) AS avg_value,
                MIN(value) AS min_value,
                MAX(value) AS max_value,
                COUNT(*) AS n_samples
            FROM telemetry_points
            WHERE {where_sql}
            GROUP BY bucket_s, channel
            ORDER BY bucket_s ASC, channel ASC
        """
        with self._lock:
            duck = self._require_duck()
            return duck.execute(sql, params).df()

    def query_events(
        self,
        run_id: str,
        start_s: float | None = None,
        end_s: float | None = None,
    ) -> pd.DataFrame:
        """Query discrete events for ``run_id`` within an optional timestamp window."""
        clauses = ["run_id = ?"]
        params: list[Any] = [run_id]
        if start_s is not None:
            clauses.append("timestamp_s >= ?")
            params.append(float(start_s))
        if end_s is not None:
            clauses.append("timestamp_s <= ?")
            params.append(float(end_s))

        where_sql = " AND ".join(clauses)
        sql = (
            f"SELECT timestamp_s AS timestamp, event_type, severity, metadata_json "
            f"FROM discrete_events WHERE {where_sql} ORDER BY timestamp_s ASC"
        )
        with self._lock:
            duck = self._require_duck()
            return duck.execute(sql, params).df()

    def count_run_records(self, run_id: str) -> tuple[int, int]:
        """Return ``(distinct_timestamps, event_count)`` for ``run_id``."""
        with self._lock:
            duck = self._require_duck()
            tel_row = duck.execute(
                "SELECT COUNT(DISTINCT timestamp_s) FROM telemetry_points WHERE run_id = ?",
                [run_id],
            ).fetchone()
            ev_row = duck.execute(
                "SELECT COUNT(*) FROM discrete_events WHERE run_id = ?",
                [run_id],
            ).fetchone()
        n_points = int(tel_row[0]) if tel_row else 0
        n_events = int(ev_row[0]) if ev_row else 0
        return n_points, n_events

    def count_all_run_records(self) -> dict[str, tuple[int, int]]:
        """Return ``{run_id: (distinct_timestamps, event_count)}`` in two aggregate queries."""
        with self._lock:
            duck = self._require_duck()
            tel_rows = duck.execute(
                "SELECT run_id, COUNT(DISTINCT timestamp_s) FROM telemetry_points GROUP BY run_id"
            ).fetchall()
            ev_rows = duck.execute(
                "SELECT run_id, COUNT(*) FROM discrete_events GROUP BY run_id"
            ).fetchall()
        tel_map = {str(r[0]): int(r[1]) for r in tel_rows}
        ev_map = {str(r[0]): int(r[1]) for r in ev_rows}
        all_ids = set(tel_map) | set(ev_map)
        return {rid: (tel_map.get(rid, 0), ev_map.get(rid, 0)) for rid in all_ids}
