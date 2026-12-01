"""Tests for the question-sample -> training-step audit trail."""

import threading
import time

import pytest
from fastapi.testclient import TestClient

from app.main import create_app


@pytest.fixture()
def client(tmp_path):
    app = create_app(str(tmp_path / "test.db"))
    with TestClient(app) as c:
        yield c


def make_run(client, total=53, seed=20261201, gb=8, pc=2):
    res = client.post(
        "/api/runs",
        json={
            "total_samples": total,
            "seed": seed,
            "global_batch": gb,
            "process_count": pc,
        },
    )
    assert res.status_code == 201, res.text
    return res.json()


def confirm_all(client, run, step, pc=None, gen=None, round_no=None):
    pc = run["process_count"] if pc is None else pc
    gen = run["generation"] if gen is None else gen
    out = []
    for rank in range(pc):
        payload = {"generation": gen, "process_count": pc, "step": step, "rank": rank}
        if round_no is not None:
            payload["round_no"] = round_no
        out.append(client.post(f"/api/runs/{run['run_id']}/confirm", json=payload))
    return out


def trace(client, rid, round_no, sample_id):
    return client.get(
        f"/api/runs/{rid}/trace",
        params={"round_no": round_no, "sample_id": sample_id},
    )


def test_no_records_before_any_confirmation(client):
    run = make_run(client)
    res = trace(client, run["run_id"], 0, 0)
    assert res.status_code == 200
    assert res.json()["records"] == []


def test_whole_step_confirmation_records_each_real_sample_once(client):
    run = make_run(client)
    rid = run["run_id"]
    confirm_all(client, run, 0)
    # Every real sample of step 0 appears exactly once, with step/gen/rank set.
    plan = client.get(f"/api/runs/{rid}/plan?start_step=0&num_steps=1").json()
    seen = []
    for rk in plan["steps"][0]["ranks"]:
        for sample_id in rk["samples"]:
            if sample_id is None:
                continue
            seen.append((sample_id, rk["rank"]))
            body = trace(client, rid, 0, sample_id).json()
            assert len(body["records"]) == 1
            rec = body["records"][0]
            assert (rec["step"], rec["generation"], rec["rank"]) == (0, 1, rk["rank"])
            assert rec["process_count"] == 2
    # distinct samples only
    assert len({s for s, _ in seen}) == len(seen)


def test_partial_confirmation_leaves_no_trace(client):
    run = make_run(client)
    rid = run["run_id"]
    client.post(
        f"/api/runs/{rid}/confirm",
        json={"generation": 1, "process_count": 2, "step": 0, "rank": 0},
    )
    plan = client.get(f"/api/runs/{rid}/plan?start_step=0&num_steps=1").json()
    sample_id = plan["steps"][0]["ranks"][0]["samples"][0]
    assert trace(client, rid, 0, sample_id).json()["records"] == []


def test_padding_slots_are_never_recorded(client):
    # 53 samples / batch 8 -> last step has 3 padding slots.
    run = make_run(client)
    rid = run["run_id"]
    for step in range(run["steps_total"]):
        confirm_all(client, run, step)
    # The trace table holds one row per real sample of the whole round.
    with client.app.state.store.audit_read() as conn:
        total = conn.execute(
            "SELECT COUNT(*) AS n FROM sample_step_records WHERE run_id=?", (rid,)
        ).fetchone()["n"]
    assert total == 53
    # And every id of the round is reachable through the point lookup.
    for sample_id in range(53):
        recs = trace(client, rid, 0, sample_id).json()["records"]
        assert len(recs) == 1


def test_rank_reflects_the_group_that_completed_the_step_after_switch(client):
    run = make_run(client)
    rid = run["run_id"]
    confirm_all(client, run, 0)  # gen 1, 2 processes
    client.post(f"/api/runs/{rid}/switch", json={"process_count": 4, "generation": 1})

    plan = client.get(f"/api/runs/{rid}/plan?start_step=1&num_steps=1").json()
    expect = {}
    for rk in plan["steps"][0]["ranks"]:
        for sample_id in rk["samples"]:
            if sample_id is not None:
                expect[sample_id] = rk["rank"]
    confirm_all(client, run, 1, pc=4, gen=2)
    for sample_id, rank in expect.items():
        rec = trace(client, rid, 0, sample_id).json()["records"][0]
        assert rec == {
            "step": 1,
            "generation": 2,
            "process_count": 4,
            "rank": rank,
            "confirmed_at": pytest.approx(rec["confirmed_at"]),
        }


def test_re_reporting_completed_step_adds_no_record(client):
    run = make_run(client)
    rid = run["run_id"]
    confirm_all(client, run, 0)
    plan = client.get(f"/api/runs/{rid}/plan?start_step=0&num_steps=1").json()
    sample_id = plan["steps"][0]["ranks"][0]["samples"][0]
    before = trace(client, rid, 0, sample_id).json()["records"]

    # Every rank re-acks the finished step; each is a duplicate, no new rows.
    confirm_all(client, run, 0)
    after = trace(client, rid, 0, sample_id).json()["records"]
    assert after == before
    assert client.get(f"/api/runs/{rid}").json()["confirmed_steps"] == 1


def test_reset_keeps_old_rows_and_rerun_appends_new_ones(client):
    run = make_run(client)
    rid = run["run_id"]
    confirm_all(client, run, 0)  # gen 1 completes step 0
    plan = client.get(f"/api/runs/{rid}/plan?start_step=0&num_steps=1").json()
    sample_id = plan["steps"][0]["ranks"][0]["samples"][0]

    client.post(f"/api/runs/{rid}/reset")
    reset = client.get(f"/api/runs/{rid}").json()
    assert reset["generation"] == 2 and reset["confirmed_steps"] == 0
    # Old record is still there after the reset.
    old = trace(client, rid, 0, sample_id).json()["records"]
    assert len(old) == 1 and old[0]["generation"] == 1

    confirm_all(client, reset, 0, pc=2, gen=2)
    both = trace(client, rid, 0, sample_id).json()["records"]
    assert [r["generation"] for r in both] == [1, 2]
    assert all(r["step"] == 0 for r in both)


def test_records_survive_store_restart(tmp_path):
    db = str(tmp_path / "persist.db")
    app = create_app(db)
    with TestClient(app) as c:
        run = make_run(c)
        confirm_all(c, run, 0)
        plan = c.get(
            f"/api/runs/{run['run_id']}/plan?start_step=0&num_steps=1"
        ).json()
        sample_id = plan["steps"][0]["ranks"][0]["samples"][0]
        rid = run["run_id"]
    # Reopen the same database file with a brand new store.
    app2 = create_app(db)
    with TestClient(app2) as c2:
        recs = trace(c2, rid, 0, sample_id).json()["records"]
        assert len(recs) == 1 and recs[0]["step"] == 0


def test_trace_404_for_unknown_run_and_round(client):
    run = make_run(client)
    res = client.get(
        "/api/runs/nope/trace", params={"round_no": 0, "sample_id": 0}
    )
    assert res.status_code == 404
    res = trace(client, run["run_id"], 9, 0)
    assert res.status_code == 404


def test_trace_rejects_sample_outside_round(client):
    run = make_run(client)
    res = trace(client, run["run_id"], 0, run["total_samples"])
    assert res.status_code == 422
    assert res.json()["reason"] == "invalid_request"
    res = client.get(
        f"/api/runs/{run['run_id']}/trace",
        params={"round_no": -1, "sample_id": 0},
    )
    assert res.status_code == 422


def test_trace_lookup_uses_index_not_full_scan(client):
    run = make_run(client, total=200, gb=8, pc=2)
    rid = run["run_id"]
    store = client.app.state.store
    with store.audit_read() as conn:
        plan_rows = conn.execute(
            "EXPLAIN QUERY PLAN SELECT step FROM sample_step_records "
            "WHERE run_id=? AND round_no=? AND sample_id=? ORDER BY id",
            (rid, 0, 7),
        ).fetchall()
    detail = " ".join(r["detail"] for r in plan_rows)
    assert "SCAN sample_step_records" not in detail
    assert "idx_sample_step_records_lookup" in detail


def test_failed_trace_write_rolls_back_progress(client, monkeypatch):
    run = make_run(client)
    rid = run["run_id"]
    store = client.app.state.store
    conn = store._connection()

    class FailingConn:
        """Wrap the real connection and fail only the trace insert."""

        def __init__(self, real):
            self._real = real

        def executemany(self, sql, params):
            if "INSERT INTO sample_step_records" in sql:
                raise RuntimeError("simulated trace write failure")
            return self._real.executemany(sql, params)

        def __getattr__(self, name):
            return getattr(self._real, name)

    monkeypatch.setattr(store, "_conn", FailingConn(conn))
    with pytest.raises(Exception):
        # Last ack triggers the trace insert inside the confirmation txn.
        confirm_all(client, run, 0)
    monkeypatch.undo()
    # Progress did not move and no partial trace survived.
    assert client.get(f"/api/runs/{rid}").json()["confirmed_steps"] == 0
    with store.audit_read() as conn2:
        n = conn2.execute(
            "SELECT COUNT(*) AS n FROM sample_step_records WHERE run_id=?", (rid,)
        ).fetchone()["n"]
    assert n == 0
    # The step can still be confirmed cleanly afterwards.
    confirm_all(client, run, 0)
    assert client.get(f"/api/runs/{rid}").json()["confirmed_steps"] == 1


def test_trace_query_does_not_block_in_flight_confirmation(tmp_path):
    from app.store import Store

    db = str(tmp_path / "concurrent.db")
    store = Store(db)
    run = store.create_run(total_samples=64, seed=11, global_batch=8, process_count=2)
    rid = run.id
    store.confirm_step(
        run_id=rid, generation=1, process_count=2, round_no=0,
        step=0, rank=0, samples=None,
    )
    # Warm the standalone read connection before the writer holds its lock.
    store._reader()

    writer_entered = threading.Event()
    release_writer = threading.Event()
    query_result = {}

    def hold_write_txn():
        with store._write_lock:
            conn = store._connection()
            conn.execute("BEGIN IMMEDIATE")
            writer_entered.set()
            release_writer.wait(5)
            conn.execute("ROLLBACK")

    def query_while_locked():
        writer_entered.wait(5)
        started = time.time()
        query_result["body"] = store.trace_sample(rid, 0, 0)
        query_result["elapsed"] = time.time() - started

    writer = threading.Thread(target=hold_write_txn)
    reader = threading.Thread(target=query_while_locked)
    writer.start()
    reader.start()
    reader.join(timeout=10)
    release_writer.set()
    writer.join(timeout=5)
    assert not reader.is_alive(), "trace query was blocked by the writer lock"
    assert query_result["elapsed"] < 2.0
    assert query_result["body"]["sample_id"] == 0


def test_legacy_database_without_trace_table_migrates_on_open(tmp_path):
    """A database written before the feature existed must gain the new table."""
    import sqlite3

    db = str(tmp_path / "legacy.db")
    conn = sqlite3.connect(db)
    conn.executescript(
        """
        CREATE TABLE runs (id TEXT PRIMARY KEY, total_samples INTEGER, seed TEXT,
            global_batch INTEGER, process_count INTEGER, generation INTEGER,
            current_round INTEGER, created_at REAL);
        CREATE TABLE rounds (run_id TEXT, round_no INTEGER, seed TEXT,
            total_samples INTEGER, global_batch INTEGER, order_blob BLOB,
            order_digest TEXT, confirmed_steps INTEGER DEFAULT 0,
            PRIMARY KEY (run_id, round_no));
        CREATE TABLE step_acks (run_id TEXT, round_no INTEGER, generation INTEGER,
            step INTEGER, rank INTEGER, samples TEXT, created_at REAL,
            PRIMARY KEY (run_id, round_no, generation, step, rank));
        """
    )
    conn.commit()
    conn.close()

    app = create_app(db)
    with TestClient(app) as c:
        run = make_run(c)
        confirm_all(c, run, 0)
        plan = c.get(
            f"/api/runs/{run['run_id']}/plan?start_step=0&num_steps=1"
        ).json()
        sample_id = plan["steps"][0]["ranks"][0]["samples"][0]
        recs = trace(c, run["run_id"], 0, sample_id).json()["records"]
        assert len(recs) == 1
        assert recs[0]["step"] == 0


def test_next_round_traces_are_keyed_per_round(client):
    run = make_run(client, total=16, gb=8, pc=2)
    rid = run["run_id"]
    for step in range(run["steps_total"]):
        confirm_all(client, run, step)
    nxt = client.post(f"/api/runs/{rid}/next-round").json()
    # Pick a real sample that belongs to round 1 step 0 (order is re-shuffled).
    plan = client.get(f"/api/runs/{rid}/plan?start_step=0&num_steps=1").json()
    sample_id = next(
        s for rk in plan["steps"][0]["ranks"] for s in rk["samples"] if s is not None
    )
    # Before confirming round 1, the round-1 lookup is empty.
    assert trace(client, rid, 1, sample_id).json()["records"] == []
    confirm_all(client, nxt, 0)
    r1 = trace(client, rid, 1, sample_id).json()["records"]
    assert len(r1) == 1 and r1[0]["generation"] == nxt["generation"]
    # The same id under round 0 is a separate, untouched record set.
    r0 = trace(client, rid, 0, sample_id).json()["records"]
    assert all(rec["step"] is not None for rec in r0)
    assert all(rec["step"] is not None for rec in r1)
