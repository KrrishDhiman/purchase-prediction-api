"""Stateless FastAPI service for real-time session purchase prediction (Step 6).

Endpoints:
- POST /score        : score a session prefix + optional prior-ended-session summary
- GET  /health/live  : liveness probe (200 while process is running)
- GET  /health/ready : readiness probe (200 only after model + vocab/scaler are loaded)
- GET  /health       : combined health summary
"""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException, Response
from pydantic import BaseModel, Field

from serve.predictor import ServingPredictor


class EventItem(BaseModel):
    event_time: str = Field(..., description="ISO-8601 timestamp (UTC or with offset)")
    event_type: str = Field(..., description="Event type: view, cart, purchase, ...")
    product_id: int | None = Field(default=0)
    category_id: int | None = Field(default=None)
    price: float | None = Field(default=0.0)


class UserHistoryItem(BaseModel):
    prev_sessions: int = Field(default=0, ge=0)
    prev_purchases: int = Field(default=0, ge=0)
    prev_buy_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    prev_events_total: int = Field(default=0, ge=0)
    prev_carts_total: int = Field(default=0, ge=0)
    hours_since_last_session: float = Field(default=-1.0)
    last_session_end_time: str | None = Field(default=None)


class ScoreRequest(BaseModel):
    events: list[EventItem] = Field(..., min_length=1)
    user_history: UserHistoryItem | None = Field(default=None)


class ScoreResponse(BaseModel):
    purchase_probability: float
    events_used: int
    has_user_history: bool
    model_version: str
    server_ms: float
    warnings: list[str]


predictor = ServingPredictor()


@asynccontextmanager
async def lifespan(app: FastAPI):
    predictor.load()
    yield


app = FastAPI(
    title="Real-Time Purchase Prediction Service",
    version=os.environ.get("MODEL_VERSION", "gru-b-3seed-v1"),
    lifespan=lifespan,
)


@app.get("/health/live")
def health_live() -> dict[str, str]:
    return {"status": "alive"}


@app.get("/health/ready")
def health_ready(response: Response) -> dict[str, Any]:
    if not predictor.ready:
        response.status_code = 503
        return {"status": "not_ready", "model_loaded": False}
    return {
        "status": "ready",
        "model_loaded": True,
        "model_version": predictor.model_version,
        "num_threads": predictor.num_threads,
        "seeds": list(predictor.seeds),
    }


@app.get("/health")
def health(response: Response) -> dict[str, Any]:
    return health_ready(response)


@app.post("/score", response_model=ScoreResponse)
def score(req: ScoreRequest, response: Response) -> ScoreResponse:
    if not predictor.ready:
        raise HTTPException(status_code=503, detail="Model not ready")
    pod_name = os.environ.get("POD_NAME", "local")
    response.headers["X-Pod-Name"] = pod_name
    try:
        events_dicts = [e.model_dump() for e in req.events]
        hist_dict = req.user_history.model_dump() if req.user_history is not None else None
        result = predictor.score_request(events_dicts, hist_dict)
        return ScoreResponse(**result)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
