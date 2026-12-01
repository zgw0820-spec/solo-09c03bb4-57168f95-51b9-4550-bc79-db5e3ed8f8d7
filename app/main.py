"""FastAPI surface: sampling API plus a single-page operator UI."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field, field_validator

from . import engine
from .store import RunRow, Store, StoreError

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
DB_PATH = os.environ.get("GSB_DB_PATH", str(BASE_DIR.parent / "data" / "scheduler.db"))


class CreateRun(BaseModel):
    total_samples: int = Field(ge=1, le=50_000_000)
    seed: int = Field(ge=0, le=2**63 - 1)
    global_batch: int = Field(ge=1, le=65_536)
    process_count: int = Field(ge=1, le=1_024)

    @field_validator("process_count")
    @classmethod
    def _divides(cls, value: int, info) -> int:
        global_batch = info.data.get("global_batch")
        if global_batch and global_batch % value != 0:
            raise ValueError(
                f"process_count {value} must divide global_batch {global_batch}"
            )
        return value


class SwitchProcess(BaseModel):
    process_count: int = Field(ge=1, le=1_024)
    generation: int = Field(ge=1)
    round_no: int | None = None


class ConfirmStep(BaseModel):
    generation: int = Field(ge=1)
    process_count: int = Field(ge=1)
    round_no: int | None = None
    step: int = Field(ge=0)
    rank: int = Field(ge=0)
    samples: list[int | None] | None = None


def create_app(db_path: str | None = None) -> FastAPI:
    app = FastAPI(
        title="GradientSync Sampler",
        description="Reshard-aware sample scheduler for multi-GPU training rounds.",
        version="1.0.0",
    )
    store = Store(db_path or DB_PATH)
    app.state.store = store

    @app.exception_handler(StoreError)
    async def _store_error(_: Request, exc: StoreError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status,
            content={"error": str(exc), "reason": exc.reason},
        )

    # ------------------------------------------------------------- serializers
    def _run_payload(run: RunRow) -> dict[str, Any]:
        rnd = store.get_round(run.id, run.current_round)
        order = engine.decode_order(rnd.order_blob)
        steps = engine.steps_for(rnd.total_samples, rnd.global_batch)
        width = rnd.global_batch // run.process_count
        nxt = rnd.confirmed_steps
        preview = None
        if nxt < steps:
            preview = engine.build_plan(
                order,
                rnd.global_batch,
                run.process_count,
                nxt,
                1,
                rnd.confirmed_steps,
            )[0]
        return {
            "run_id": run.id,
            "total_samples": run.total_samples,
            "seed": run.seed,
            "global_batch": run.global_batch,
            "process_count": run.process_count,
            "generation": run.generation,
            "current_round": run.current_round,
            "round_seed": rnd.seed,
            "order_digest": rnd.order_digest,
            "steps_total": steps,
            "confirmed_steps": rnd.confirmed_steps,
            "next_step": None if nxt >= steps else nxt,
            "progress": round(rnd.confirmed_steps / steps, 4) if steps else 0.0,
            "rank_batch_size": width,
            "total_padding": engine.total_padding(rnd.total_samples, rnd.global_batch),
            "valid_process_counts": engine.valid_process_counts(rnd.global_batch),
            "next_preview": preview,
            "round_complete": nxt >= steps,
        }

    # ------------------------------------------------------------------ routes
    @app.get("/api/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/api/process-counts")
    def process_counts(global_batch: int) -> dict[str, Any]:
        if global_batch < 1:
            raise StoreError("global_batch must be >= 1", 422, "invalid_request")
        return {
            "global_batch": global_batch,
            "process_counts": engine.valid_process_counts(global_batch),
        }

    @app.post("/api/runs", status_code=201)
    def create_run(body: CreateRun) -> dict[str, Any]:
        run = store.create_run(
            total_samples=body.total_samples,
            seed=body.seed,
            global_batch=body.global_batch,
            process_count=body.process_count,
        )
        return _run_payload(run)

    @app.get("/api/runs")
    def list_runs() -> dict[str, Any]:
        return {"runs": [_run_payload(run) for run in store.list_runs()]}

    @app.get("/api/runs/{run_id}")
    def get_run(run_id: str) -> dict[str, Any]:
        return _run_payload(store.get_run(run_id))

    @app.get("/api/runs/{run_id}/plan")
    def get_plan(
        run_id: str, start_step: int | None = None, num_steps: int = 2
    ) -> dict[str, Any]:
        run = store.get_run(run_id)
        rnd = store.get_round(run_id)
        order = engine.decode_order(rnd.order_blob)
        steps = engine.steps_for(rnd.total_samples, rnd.global_batch)
        start = rnd.confirmed_steps if start_step is None else max(0, start_step)
        count = max(1, min(num_steps, 32))
        plan = engine.build_plan(
            order,
            rnd.global_batch,
            run.process_count,
            start,
            count,
            rnd.confirmed_steps,
        )
        return {
            "run_id": run_id,
            "generation": run.generation,
            "process_count": run.process_count,
            "global_batch": rnd.global_batch,
            "steps_total": steps,
            "confirmed_steps": rnd.confirmed_steps,
            "rank_batch_size": rnd.global_batch // run.process_count,
            "steps": plan,
        }

    @app.get("/api/runs/{run_id}/order")
    def get_order(run_id: str, offset: int = 0, limit: int = 64) -> dict[str, Any]:
        """Full shuffled order, paginated. Each id appears exactly once."""
        run = store.get_run(run_id)
        rnd = store.get_round(run_id)
        order = engine.decode_order(rnd.order_blob)
        offset = max(0, offset)
        limit = max(1, min(limit, 4096))
        return {
            "run_id": run_id,
            "size": len(order),
            "order_digest": rnd.order_digest,
            "offset": offset,
            "samples": order[offset : offset + limit],
            "next_offset": offset + limit if offset + limit < len(order) else None,
            "process_count": run.process_count,
            "generation": run.generation,
        }

    @app.post("/api/runs/{run_id}/switch")
    def switch(run_id: str, body: SwitchProcess) -> dict[str, Any]:
        run = store.switch_process_count(run_id, body.process_count, body.generation)
        return _run_payload(run)

    @app.post("/api/runs/{run_id}/confirm")
    def confirm(run_id: str, body: ConfirmStep) -> dict[str, Any]:
        run = store.get_run(run_id)
        round_no = run.current_round if body.round_no is None else body.round_no
        result = store.confirm_step(
            run_id=run_id,
            generation=body.generation,
            process_count=body.process_count,
            round_no=round_no,
            step=body.step,
            rank=body.rank,
            samples=body.samples,
        )
        result["run"] = _run_payload(store.get_run(run_id))
        return result

    @app.post("/api/runs/{run_id}/next-round")
    def next_round(run_id: str) -> dict[str, Any]:
        return _run_payload(store.start_next_round(run_id))

    @app.post("/api/runs/{run_id}/reset")
    def reset(run_id: str) -> dict[str, Any]:
        return _run_payload(store.reset_run(run_id))

    @app.get("/api/runs/{run_id}/trace")
    def trace_sample(run_id: str, round_no: int, sample_id: int) -> dict[str, Any]:
        """Trace one question sample to every whole step that trained it."""
        return store.trace_sample(run_id, round_no, sample_id)

    # --------------------------------------------------------------------- ui
    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    return app


app = create_app()
