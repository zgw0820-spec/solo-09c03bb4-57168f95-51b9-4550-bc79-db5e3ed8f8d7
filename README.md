# GradientSync Sampler — reshard-aware sample scheduler

A FastAPI service plus a single-page operator console that hands out
per-rank sample ids for multi-GPU training **and keeps the same round's data
flowing after GPUs are added or removed mid-training**.

## What it guarantees

| Requirement | How it is met |
|---|---|
| One shuffled order per round | Seed → one permutation of `0..N-1`, persisted as a blob with a SHA-256 digest. |
| Each id appears exactly once per round | The permutation is sliced into consecutive global batches; padding only fills the tail. |
| Process count must divide the global batch | Validated on create, switch and confirm; the UI only offers divisors. |
| Tail padding never trains | Padding slots are serialised as `null` and flagged in the UI; per-rank `padding_slots` is reported. |
| Progress advances only by whole, in-order steps | `confirmed_steps` moves from `k` to `k+1` only when **every** rank of the current generation has acked step `k`, inside one SQLite transaction. |
| Switch resumes from the first unconfirmed batch | Switching re-shards the same slot sequence for the new rank count; progress and digest are untouched. |
| No regeneration of the whole round on switch | Only `process_count` and `generation` change; `order_blob` is never rewritten. |
| Late acks from old process groups are rejected | Every ack carries a `generation`; anything stale gets `409 stale_generation` and progress is unchanged. |
| A question sample traces to every step that trained it | Each whole-step confirmation appends one `sample_step_records` row per real sample (step, generation, process count, rank) inside the same transaction as the progress bump. |
| Partial confirms and padding leave no trace | Rows are inserted only when the last required rank acks; `null` padding slots never train and are skipped. Re-reporting a finished step returns early and adds nothing. |
| The group that *completes* a step is the group on record | Mid-round switches only change later rows; a step finished after a switch is recorded with the new generation/process count. Reset keeps history — re-running the same step appends a fresh row instead of replacing it. |
| Auditing never blocks training | Trace lookups use a dedicated read connection (WAL) and the `(run_id, round_no, sample_id, id)` index: no round-order scan, and confirmations keep advancing while queries run. |
| Audit history survives restarts | The trail lives in the same SQLite database (`sampler-data` volume); only steps confirmed **after this feature was enabled** have rows — the console states this explicitly. |

## Layout

```
app/
  engine.py     pure permutation / batching / sharding logic
  store.py      SQLite persistence + confirmation state machine
  main.py       FastAPI routes + models
  static/       operator console (index.html)
tests/
  test_engine.py   unit tests
  test_api.py      API contract tests (FastAPI TestClient)
  test_trace.py    sample->step audit-trail tests (incl. switch/reset/restart/concurrency)
  demo_flow.py     end-to-end script against a live server
Dockerfile, docker-compose.yml, requirements.txt
```

## Run with Docker Compose

```bash
docker compose up --build
# open http://localhost:8000
```

The SQLite database lives in the `sampler-data` volume (`/data/scheduler.db`),
so runs and progress survive container restarts.

## Run locally

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --port 8000
```

## Tests

```bash
python3 -m pytest -q
python3 tests/demo_flow.py http://127.0.0.1:8000   # needs a running server
```

## Using the console

1. Enter **样本总数**, **种子**, **全局批大小** and pick a **进程数** that divides it.
   Click **创建 / 载入轮次**.
2. The plan table lists, for the next few steps, every rank's slot range and
   sample ids; padding shows as a yellow `补位` chip.
3. **预取下一批** loads the next step's per-rank ids; **确认当前批** lets every
   rank submit them in order. Progress only moves when the whole step is
   confirmed.
4. Change **进程数** at any time — the switch is immediate, progress is kept,
   and the next prefetch is re-cut for the new rank count from the same order.
5. **下一轮** is enabled once every step is confirmed; **重置进度** rewinds the
   demo.
6. In **问题样本追溯**, query by run id, round and sample id (or click any id in
   the order preview). The result lists every whole-step confirmation's step
   number, generation, completing process group and rank. Partial confirms and
   padding are absent; a reset re-run shows up as an additional row. The panel
   notes that only steps confirmed after the feature was enabled are covered.

## Simulating a process-group change from code

```python
# ack step 0 with the 2-process group
POST /api/runs/{id}/confirm {"generation":1,"process_count":2,"step":0,"rank":0}
POST /api/runs/{id}/confirm {"generation":1,"process_count":2,"step":0,"rank":1}

# replace the group with 4 processes
POST /api/runs/{id}/switch  {"process_count":4,"generation":1}

# the old group waking up late is rejected, progress stays at 1
POST /api/runs/{id}/confirm {"generation":1,"process_count":2,"step":1,"rank":0}
# -> 409 {"reason":"stale_generation"}

# the new group continues from step 1
GET  /api/runs/{id}/plan?start_step=1&num_steps=1
```

## API summary

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/health` | liveness |
| GET | `/api/process-counts?global_batch=` | divisors of the batch size |
| POST | `/api/runs` | create a round (persists the order) |
| GET | `/api/runs` | list runs |
| GET | `/api/runs/{id}` | run summary, progress, digest, next-step preview |
| GET | `/api/runs/{id}/plan?start_step=&num_steps=` | per-rank assignment |
| GET | `/api/runs/{id}/order?offset=&limit=` | paginated whole-round order |
| POST | `/api/runs/{id}/switch` | change process count (new generation) |
| POST | `/api/runs/{id}/confirm` | one rank acknowledges one step |
| GET | `/api/runs/{id}/trace?round_no=&sample_id=` | every whole-step confirmation that trained one sample |
| POST | `/api/runs/{id}/next-round` | start the next round when complete |
| POST | `/api/runs/{id}/reset` | demo helper: rewind progress (audit history is kept) |
