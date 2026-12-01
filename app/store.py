"""SQLite-backed run/round state with the confirmation state machine.

Invariants enforced here (and covered by tests):

* A round stores exactly one shuffled order; switching the process count never
  rewrites it.
* ``confirmed_steps`` only ever advances by one, when *every* rank of the
  current process group has acknowledged that step against the expected
  per-rank sample list.
* Any acknowledgement carrying a stale ``generation`` (i.e. from a process
  group that was replaced by a switch) is rejected and leaves progress
  untouched.
"""

from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass

from . import engine

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    id             TEXT PRIMARY KEY,
    total_samples  INTEGER NOT NULL,
    seed           TEXT    NOT NULL,
    global_batch   INTEGER NOT NULL,
    process_count  INTEGER NOT NULL,
    generation     INTEGER NOT NULL,
    current_round  INTEGER NOT NULL,
    created_at     REAL    NOT NULL
);

CREATE TABLE IF NOT EXISTS rounds (
    run_id          TEXT    NOT NULL,
    round_no        INTEGER NOT NULL,
    seed            TEXT    NOT NULL,
    total_samples   INTEGER NOT NULL,
    global_batch    INTEGER NOT NULL,
    order_blob      BLOB    NOT NULL,
    order_digest    TEXT    NOT NULL,
    confirmed_steps INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (run_id, round_no)
);

CREATE TABLE IF NOT EXISTS step_acks (
    run_id     TEXT    NOT NULL,
    round_no   INTEGER NOT NULL,
    generation INTEGER NOT NULL,
    step       INTEGER NOT NULL,
    rank       INTEGER NOT NULL,
    samples    TEXT    NOT NULL,
    created_at REAL    NOT NULL,
    PRIMARY KEY (run_id, round_no, generation, step, rank)
);

-- Append-only audit trail: one row per *real* sample each time a whole step
-- reaches full confirmation.  Rows are never updated or deleted:
--   * partial confirmations insert nothing (a step is recorded only when the
--     last required rank acks inside the same transaction as the progress bump),
--   * padding slots (sample_id IS NULL in the plan) never train and are skipped,
--   * re-reporting an already confirmed step returns early, so no row is added,
--   * reset keeps history; re-running the same step appends fresh rows whose
--     generation identifies the new attempt,
--   * generation/process_count/rank describe the process group that *completed*
--     the step, which may differ from the group that started the round.
CREATE TABLE IF NOT EXISTS sample_step_records (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id        TEXT    NOT NULL,
    round_no      INTEGER NOT NULL,
    step          INTEGER NOT NULL,
    generation    INTEGER NOT NULL,
    process_count INTEGER NOT NULL,
    rank          INTEGER NOT NULL,
    sample_id     INTEGER NOT NULL,
    confirmed_at  REAL    NOT NULL
);

-- Point lookups for one (run, round, sample) triple never scan the round:
-- the query is served straight from this index.
CREATE INDEX IF NOT EXISTS idx_sample_step_records_lookup
    ON sample_step_records (run_id, round_no, sample_id, id);
"""


class StoreError(Exception):
    """Domain error carrying an HTTP-ish code."""

    def __init__(self, message: str, status: int = 409, reason: str = "conflict"):
        super().__init__(message)
        self.status = status
        self.reason = reason


@dataclass
class RunRow:
    id: str
    total_samples: int
    seed: str
    global_batch: int
    process_count: int
    generation: int
    current_round: int
    created_at: float


@dataclass
class RoundRow:
    run_id: str
    round_no: int
    seed: str
    total_samples: int
    global_batch: int
    order_blob: bytes
    order_digest: str
    confirmed_steps: int


def _seed_text(seed: int | str) -> str:
    return str(seed)


def _seed_value(text: str) -> int | str:
    try:
        return int(text)
    except ValueError:
        return text


class Store:
    def __init__(self, path: str):
        self.path = path
        # Writes are serialised by _write_lock; trace queries use a separate
        # read-only-ish connection under _read_lock so a long audit query never
        # blocks (and is never blocked by) an in-flight step confirmation.
        self._write_lock = threading.RLock()
        self._read_lock = threading.RLock()
        self._conn: sqlite3.Connection | None = None
        self._read_conn: sqlite3.Connection | None = None

    def _connection(self) -> sqlite3.Connection:
        """Open the writer database connection on first use (no disk at import)."""
        if self._conn is None:
            with self._write_lock:
                if self._conn is None:
                    directory = os.path.dirname(os.path.abspath(self.path))
                    os.makedirs(directory, exist_ok=True)
                    conn = sqlite3.connect(
                        self.path, check_same_thread=False,
                        isolation_level=None, timeout=30,
                    )
                    conn.row_factory = sqlite3.Row
                    conn.execute("PRAGMA journal_mode=WAL")
                    conn.execute("PRAGMA synchronous=NORMAL")
                    conn.execute("PRAGMA foreign_keys=ON")
                    conn.executescript(SCHEMA)
                    self._conn = conn
        return self._conn

    def _reader(self) -> sqlite3.Connection:
        """Separate connection for audit/trace reads.

        Under WAL this connection can read committed data while the writer holds
        an open ``BEGIN IMMEDIATE`` transaction, so trace queries do not block
        training-step confirmations.
        """
        if self._read_conn is None:
            # Make sure the schema exists first; the writer also creates the file.
            self._connection()
            with self._read_lock:
                if self._read_conn is None:
                    conn = sqlite3.connect(
                        self.path, check_same_thread=False,
                        isolation_level=None, timeout=30,
                    )
                    conn.row_factory = sqlite3.Row
                    conn.execute("PRAGMA query_only = ON")
                    conn.execute("PRAGMA busy_timeout = 30000")
                    self._read_conn = conn
        return self._read_conn

    # ------------------------------------------------------------------ utils
    @contextmanager
    def txn(self):
        with self._write_lock:
            conn = self._connection()
            conn.execute("BEGIN IMMEDIATE")
            try:
                yield conn
            except BaseException:
                conn.execute("ROLLBACK")
                raise
            else:
                conn.execute("COMMIT")

    @contextmanager
    def read(self):
        """Read on the writer connection (sees this process's uncommitted txns)."""
        with self._write_lock:
            yield self._connection()

    @contextmanager
    def audit_read(self):
        """Read on the standalone connection without taking the write lock."""
        with self._read_lock:
            yield self._reader()

    # ------------------------------------------------------------------ reads
    def _run(self, conn, run_id: str) -> RunRow:
        row = conn.execute("SELECT * FROM runs WHERE id = ?", (run_id,)).fetchone()
        if row is None:
            raise StoreError(f"unknown run {run_id}", 404, "not_found")
        return RunRow(**dict(row))

    def _round(self, conn, run_id: str, round_no: int) -> RoundRow:
        row = conn.execute(
            "SELECT * FROM rounds WHERE run_id = ? AND round_no = ?",
            (run_id, round_no),
        ).fetchone()
        if row is None:
            raise StoreError(
                f"unknown round {round_no} for run {run_id}", 404, "not_found"
            )
        return RoundRow(**dict(row))

    def get_run(self, run_id: str) -> RunRow:
        with self.read() as conn:
            return self._run(conn, run_id)

    def get_round(self, run_id: str, round_no: int | None = None) -> RoundRow:
        with self.read() as conn:
            run = self._run(conn, run_id)
            return self._round(conn, run_id, run.current_round if round_no is None else round_no)

    def list_runs(self) -> list[RunRow]:
        with self.read() as conn:
            rows = conn.execute(
                "SELECT * FROM runs ORDER BY created_at DESC"
            ).fetchall()
            return [RunRow(**dict(r)) for r in rows]

    def order(self, run_id: str, round_no: int | None = None) -> list[int]:
        return engine.decode_order(self.get_round(run_id, round_no).order_blob)

    def acks_for(self, run_id: str, round_no: int, generation: int, step: int) -> dict[int, list]:
        with self.read() as conn:
            rows = conn.execute(
                "SELECT rank, samples FROM step_acks "
                "WHERE run_id=? AND round_no=? AND generation=? AND step=? "
                "ORDER BY rank",
                (run_id, round_no, generation, step),
            ).fetchall()
        return {r["rank"]: json.loads(r["samples"]) for r in rows}

    # --------------------------------------------------- sample -> step tracing
    def trace_sample(
        self, run_id: str, round_no: int, sample_id: int
    ) -> dict:
        """Every whole-step confirmation that trained ``sample_id``.

        Served from the standalone read connection through the
        ``(run_id, round_no, sample_id, id)`` index: locating one sample never
        decodes or scans that round's full order, and the write lock is not
        taken, so confirmations keep working while a query runs.
        """
        with self.audit_read() as conn:
            if not conn.execute(
                "SELECT 1 FROM runs WHERE id = ?", (run_id,)
            ).fetchone():
                raise StoreError(f"unknown run {run_id}", 404, "not_found")
            if round_no < 0:
                raise StoreError("round_no must be >= 0", 422, "invalid_request")
            rnd_row = conn.execute(
                "SELECT total_samples FROM rounds WHERE run_id=? AND round_no=?",
                (run_id, round_no),
            ).fetchone()
            if rnd_row is None:
                raise StoreError(
                    f"unknown round {round_no} for run {run_id}", 404, "not_found"
                )
            if sample_id < 0 or sample_id >= rnd_row["total_samples"]:
                raise StoreError(
                    f"sample_id {sample_id} outside round {round_no} "
                    f"(0..{rnd_row['total_samples'] - 1})",
                    422,
                    "invalid_request",
                )
            rows = conn.execute(
                "SELECT step, generation, process_count, rank, confirmed_at "
                "FROM sample_step_records "
                "WHERE run_id=? AND round_no=? AND sample_id=? "
                "ORDER BY id ASC",
                (run_id, round_no, sample_id),
            ).fetchall()
        return {
            "run_id": run_id,
            "round_no": round_no,
            "sample_id": sample_id,
            # Each row corresponds to one completed whole-step confirmation;
            # reset + re-run appends additional rows instead of replacing them.
            "records": [
                {
                    "step": r["step"],
                    "generation": r["generation"],
                    "process_count": r["process_count"],
                    "rank": r["rank"],
                    "confirmed_at": r["confirmed_at"],
                }
                for r in rows
            ],
        }

    # ----------------------------------------------------------------- writes
    def create_run(
        self,
        *,
        total_samples: int,
        seed: int | str,
        global_batch: int,
        process_count: int,
        run_id: str | None = None,
    ) -> RunRow:
        if total_samples < 1:
            raise StoreError("total_samples must be >= 1", 422, "invalid_request")
        if global_batch < 1:
            raise StoreError("global_batch must be >= 1", 422, "invalid_request")
        if global_batch % process_count != 0:
            raise StoreError(
                f"process_count {process_count} must divide global_batch {global_batch}",
                422,
                "invalid_request",
            )
        run_id = run_id or uuid.uuid4().hex[:12]
        seed_text = _seed_text(seed)
        order = engine.generate_order(total_samples, seed_text)
        blob = engine.encode_order(order)
        digest = engine.order_digest(blob)
        now = time.time()
        with self.txn() as conn:
            if conn.execute("SELECT 1 FROM runs WHERE id = ?", (run_id,)).fetchone():
                raise StoreError(f"run {run_id} already exists", 409, "conflict")
            conn.execute(
                "INSERT INTO runs (id,total_samples,seed,global_batch,process_count,"
                "generation,current_round,created_at) VALUES (?,?,?,?,?,?,?,?)",
                (run_id, total_samples, seed_text, global_batch, process_count, 1, 0, now),
            )
            conn.execute(
                "INSERT INTO rounds (run_id,round_no,seed,total_samples,global_batch,"
                "order_blob,order_digest,confirmed_steps) VALUES (?,?,?,?,?,?,?,0)",
                (run_id, 0, seed_text, total_samples, global_batch, blob, digest),
            )
        return self.get_run(run_id)

    def switch_process_count(
        self, run_id: str, process_count: int, expected_generation: int
    ) -> RunRow:
        """Rotate to a new process group.

        The round order is untouched: the same slots are re-cut into a new
        number of equal shards.  Unconfirmed progress is preserved.
        """
        with self.txn() as conn:
            run = self._run(conn, run_id)
            if run.generation != expected_generation:
                raise StoreError(
                    f"stale generation {expected_generation}; current is {run.generation}",
                    409,
                    "stale_generation",
                )
            if run.global_batch % process_count != 0:
                raise StoreError(
                    f"process_count {process_count} must divide global_batch "
                    f"{run.global_batch}",
                    422,
                    "invalid_request",
                )
            conn.execute(
                "UPDATE runs SET process_count = ?, generation = generation + 1 WHERE id = ?",
                (process_count, run_id),
            )
        return self.get_run(run_id)

    def start_next_round(self, run_id: str) -> RunRow:
        """Begin a fresh round once every step of the current one is confirmed."""
        with self.txn() as conn:
            run = self._run(conn, run_id)
            rnd = self._round(conn, run_id, run.current_round)
            steps = engine.steps_for(rnd.total_samples, rnd.global_batch)
            if rnd.confirmed_steps < steps:
                raise StoreError(
                    f"round {rnd.round_no} has {steps - rnd.confirmed_steps} "
                    "unconfirmed step(s)",
                    409,
                    "round_incomplete",
                )
            next_no = run.current_round + 1
            derived = engine.round_seed(_seed_value(run.seed), next_no)
            order = engine.generate_order(run.total_samples, derived)
            blob = engine.encode_order(order)
            conn.execute(
                "INSERT INTO rounds (run_id,round_no,seed,total_samples,global_batch,"
                "order_blob,order_digest,confirmed_steps) VALUES (?,?,?,?,?,?,?,0)",
                (
                    run_id,
                    next_no,
                    _seed_text(derived),
                    run.total_samples,
                    run.global_batch,
                    blob,
                    engine.order_digest(blob),
                ),
            )
            conn.execute(
                "UPDATE runs SET current_round = ?, generation = generation + 1 WHERE id = ?",
                (next_no, run_id),
            )
        return self.get_run(run_id)

    def confirm_step(
        self,
        *,
        run_id: str,
        generation: int,
        process_count: int,
        round_no: int,
        step: int,
        rank: int,
        samples: list | None,
    ) -> dict:
        """Record one rank's acknowledgement for one whole step.

        Advancing ``confirmed_steps`` happens only inside the same transaction,
        and only after every rank of the current generation has acked.
        """
        with self.txn() as conn:
            run = self._run(conn, run_id)
            rnd = self._round(conn, run_id, round_no)

            if generation != run.generation:
                raise StoreError(
                    f"stale generation {generation}; current is {run.generation}",
                    409,
                    "stale_generation",
                )
            if process_count != run.process_count:
                raise StoreError(
                    f"process_count {process_count} does not match the active "
                    f"group ({run.process_count})",
                    409,
                    "stale_process_count",
                )
            steps = engine.steps_for(rnd.total_samples, rnd.global_batch)
            if step < 0 or step >= steps:
                raise StoreError(
                    f"step {step} outside round (0..{steps - 1})", 422, "invalid_request"
                )
            if rank < 0 or rank >= run.process_count:
                raise StoreError(
                    f"rank {rank} outside process group (0..{run.process_count - 1})",
                    422,
                    "invalid_request",
                )
            if step < rnd.confirmed_steps:
                return {
                    "status": "duplicate",
                    "confirmed_steps": rnd.confirmed_steps,
                    "message": f"step {step} was already confirmed",
                }
            if step > rnd.confirmed_steps:
                raise StoreError(
                    f"step {step} is out of order; next required step is "
                    f"{rnd.confirmed_steps}",
                    409,
                    "out_of_order",
                )

            order = engine.decode_order(rnd.order_blob)
            expected = engine.rank_samples(
                order, rnd.global_batch, run.process_count, step, rank
            )
            if samples is not None:
                received = [None if s is None else int(s) for s in samples]
                if received != expected:
                    raise StoreError(
                        "reported samples do not match this rank's assignment",
                        409,
                        "sample_mismatch",
                    )
            conn.execute(
                "INSERT OR REPLACE INTO step_acks "
                "(run_id,round_no,generation,step,rank,samples,created_at) "
                "VALUES (?,?,?,?,?,?,?)",
                (run_id, round_no, generation, step, rank, json.dumps(expected), time.time()),
            )
            acked = {
                r["rank"]
                for r in conn.execute(
                    "SELECT rank FROM step_acks WHERE run_id=? AND round_no=? "
                    "AND generation=? AND step=?",
                    (run_id, round_no, generation, step),
                ).fetchall()
            }
            missing = sorted(set(range(run.process_count)) - acked)
            if missing:
                return {
                    "status": "partial",
                    "confirmed_steps": rnd.confirmed_steps,
                    "missing_ranks": missing,
                    "message": f"waiting for rank(s) {missing}",
                }
            # Whole-step confirmation: the audit trail must take effect together
            # with the progress bump (same transaction).  Only real samples are
            # recorded; padding slots (None) never train.  The recorded group is
            # exactly the one completing this confirmation.
            confirmed_at = time.time()
            trace_rows = []
            for rank in range(run.process_count):
                for sample_id in engine.rank_samples(
                    order, rnd.global_batch, run.process_count, step, rank
                ):
                    if sample_id is None:
                        continue
                    trace_rows.append(
                        (
                            run_id,
                            round_no,
                            step,
                            run.generation,
                            run.process_count,
                            rank,
                            int(sample_id),
                            confirmed_at,
                        )
                    )
            conn.executemany(
                "INSERT INTO sample_step_records "
                "(run_id,round_no,step,generation,process_count,rank,sample_id,"
                "confirmed_at) VALUES (?,?,?,?,?,?,?,?)",
                trace_rows,
            )
            conn.execute(
                "UPDATE rounds SET confirmed_steps = ? WHERE run_id=? AND round_no=?",
                (step + 1, run_id, round_no),
            )
            confirmed = step + 1
            conn.execute(
                "DELETE FROM step_acks WHERE run_id=? AND round_no=? AND step<?",
                (run_id, round_no, confirmed),
            )
            return {
                "status": "advanced",
                "confirmed_steps": confirmed,
                "message": f"step {step} fully confirmed",
                "trace_records": len(trace_rows),
            }

    def reset_run(self, run_id: str) -> RunRow:
        """Test/demo helper: keep the configured round but drop progress."""
        with self.txn() as conn:
            run = self._run(conn, run_id)
            conn.execute(
                "UPDATE rounds SET confirmed_steps = 0 WHERE run_id=? AND round_no=?",
                (run_id, run.current_round),
            )
            conn.execute(
                "DELETE FROM step_acks WHERE run_id=? AND round_no=?",
                (run_id, run.current_round),
            )
            conn.execute(
                "UPDATE runs SET generation = generation + 1 WHERE id = ?", (run_id,)
            )
        return self.get_run(run_id)
