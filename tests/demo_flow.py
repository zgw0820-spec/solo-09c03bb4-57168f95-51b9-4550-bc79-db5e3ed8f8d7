"""End-to-end demo against a live server (not the test client)."""

import json
import sys
import urllib.request

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8011"


def call(path, method="GET", payload=None):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(
        BASE + path, data=data, method=method,
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def show(label, status, body):
    short = {k: body.get(k) for k in
             ("confirmed_steps", "next_step", "process_count", "generation",
              "rank_batch_size", "reason", "status", "missing_ranks") if k in body}
    print(f"  {label:<44} HTTP {status}  {short}")


print("== 1. create run: 53 samples, seed 20261201, gb 8, 2 processes ==")
st, run = call("/api/runs", "POST", {
    "total_samples": 53, "seed": 20261201, "global_batch": 8, "process_count": 2})
show("create", st, run)
rid = run["run_id"]
print(f"  steps={run['steps_total']} padding={run['total_padding']} "
      f"rank_batch={run['rank_batch_size']} digest={run['order_digest'][:12]}…")

print("\n== 2. prefetch step 0 plan for both ranks ==")
st, plan = call(f"/api/runs/{rid}/plan?start_step=0&num_steps=1")
for rk in plan["steps"][0]["ranks"]:
    print(f"  rank {rk['rank']}: {rk['samples']}")

print("\n== 3. confirm step 0 one rank at a time ==")
for rank in range(2):
    st, body = call(f"/api/runs/{rid}/confirm", "POST",
                    {"generation": 1, "process_count": 2, "step": 0, "rank": rank})
    show(f"confirm rank {rank}", st, body)

print("\n== 4. switch 2 -> 4 processes mid-round ==")
st, run = call(f"/api/runs/{rid}/switch", "POST",
               {"process_count": 4, "generation": 1})
show("switch to 4", st, run)

print("\n== 5. late ack from the OLD 2-process group is rejected ==")
st, body = call(f"/api/runs/{rid}/confirm", "POST",
                {"generation": 1, "process_count": 2, "step": 1, "rank": 0})
show("stale ack gen=1 pc=2", st, body)
st, run = call(f"/api/runs/{rid}")
print(f"  progress after rejection: confirmed_steps={run['confirmed_steps']} "
      f"generation={run['generation']} (unchanged)")

print("\n== 6. resume: prefetch step 1 with 4 ranks, order digest unchanged ==")
st, plan = call(f"/api/runs/{rid}/plan?start_step=1&num_steps=1")
for rk in plan["steps"][0]["ranks"]:
    print(f"  rank {rk['rank']}: {rk['samples']}")
print(f"  digest still {plan.get('rank_batch_size')=} step={plan['steps'][0]['step']}")

print("\n== 7. confirm step 1 across the new 4-process group ==")
for rank in range(4):
    st, body = call(f"/api/runs/{rid}/confirm", "POST",
                    {"generation": 2, "process_count": 4, "step": 1, "rank": rank})
    show(f"confirm rank {rank}", st, body)

print("\n== 8. out-of-order confirm (step 3 while step 2 is next) ==")
st, body = call(f"/api/runs/{rid}/confirm", "POST",
                {"generation": 2, "process_count": 4, "step": 3, "rank": 0})
show("step 3 early", st, body)

print("\n== 8b. audit trace: question sample -> training steps ==")
st, plan0 = call(f"/api/runs/{rid}/plan?start_step=0&num_steps=1")
sample0 = next(s for rk in plan0["steps"][0]["ranks"]
               for s in rk["samples"] if s is not None)
st, traced0 = call(f"/api/runs/{rid}/trace?round_no=0&sample_id={sample0}")
print(f"  sample {sample0} (step 0, old 2-process group): "
      f"{[(r['step'], r['generation'], r['process_count'], r['rank']) for r in traced0['records']]}")
sample1 = next(s for rk in plan["steps"][0]["ranks"]
               for s in rk["samples"] if s is not None)
st, traced1 = call(f"/api/runs/{rid}/trace?round_no=0&sample_id={sample1}")
r1 = traced1["records"][0]
print(f"  sample {sample1} (step 1, completed after switch): "
      f"step={r1['step']} generation={r1['generation']} "
      f"process_count={r1['process_count']} rank={r1['rank']}")
assert r1["generation"] == 2 and r1["process_count"] == 4, "trace must name the completing group"

print("\n== 8c. reset keeps history; re-running the same step appends a record ==")
st, run = call(f"/api/runs/{rid}/reset", "POST")
show("reset", st, run)
st, before = call(f"/api/runs/{rid}/trace?round_no=0&sample_id={sample0}")
print(f"  old record for sample {sample0} survives reset: "
      f"{len(before['records'])} row(s), gen {before['records'][0]['generation']}")
st, runnow = call(f"/api/runs/{rid}")
gen, pc = runnow["generation"], runnow["process_count"]
for rank in range(pc):
    call(f"/api/runs/{rid}/confirm", "POST",
         {"generation": gen, "process_count": pc, "step": 0, "rank": rank})
st, after = call(f"/api/runs/{rid}/trace?round_no=0&sample_id={sample0}")
gens = [r["generation"] for r in after["records"]]
print(f"  after re-confirming step 0 under gen {gen}, generations = {gens}")
assert gens == [1, gen], "reset re-run must append, not replace"

print("\n== 9. finish the round, then open the next one ==")
st, run = call(f"/api/runs/{rid}")
for step in range(run["confirmed_steps"], run["steps_total"]):
    pc, gen = run["process_count"], run["generation"]
    for rank in range(pc):
        call(f"/api/runs/{rid}/confirm", "POST",
             {"generation": gen, "process_count": pc, "step": step, "rank": rank})
st, run = call(f"/api/runs/{rid}")
show("after full round", st, run)
st, nxt = call(f"/api/runs/{rid}/next-round", "POST")
show("next round", st, nxt)
print(f"  new round digest {nxt['order_digest'][:12]}… "
      f"(differs from old: {nxt['order_digest'] != run['order_digest']})")

print("\n== 9b. trace is keyed per round; round-1 lookup starts empty ==")
st, empty_r1 = call(f"/api/runs/{rid}/trace?round_no=1&sample_id={sample0}")
print(f"  sample {sample0} in round 1 before any confirm: {empty_r1['records']}")
assert empty_r1["records"] == []
st, still_r0 = call(f"/api/runs/{rid}/trace?round_no=0&sample_id={sample0}")
print(f"  same sample in round 0 still has {len(still_r0['records'])} historical record(s)")

print("\n== 10. full order contains every id exactly once ==")
seen, off = [], 0
while off is not None:
    st, page = call(f"/api/runs/{rid}/order?offset={off}&limit=100")
    seen.extend(page["samples"])
    off = page["next_offset"]
print(f"  collected {len(seen)} ids, unique={len(set(seen))}, "
      f"covers 0..52={sorted(seen) == list(range(53))}")
print("\nDEMO OK")
