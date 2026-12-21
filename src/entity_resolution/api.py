"""FastAPI service: synchronous resolve endpoint plus async-batch placeholders.

Latency budget (docs/architecture.md): a 20k-record batch blocks + scores in
seconds on CPU. Requests above the synchronous ceiling must go through the
worker path (compose service ``worker``), never through this endpoint.
"""

from __future__ import annotations

from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from entity_resolution import __version__
from entity_resolution.config import Settings
from entity_resolution.drift import DriftMonitor
from entity_resolution.pipeline import EntityResolutionPipeline
from entity_resolution.schema import Record

MAX_SYNC_RECORDS = 20_000

app = FastAPI(title="entity-resolution-scale", version=__version__)
_settings = Settings.from_env()
_pipeline = EntityResolutionPipeline(_settings)
_drift = DriftMonitor(psi_alert=_settings.drift.psi_alert, ks_alpha=_settings.drift.ks_alpha)


class RecordIn(BaseModel):
    record_id: str = Field(min_length=1)
    fields: dict[str, str] = Field(default_factory=dict)
    source: str = "api"


class ResolveRequest(BaseModel):
    records: list[RecordIn]
    threshold: float | None = Field(default=None, ge=0.0, le=1.0)


class ResolveResponse(BaseModel):
    clusters: list[list[str]]
    candidate_pairs: int
    comparison_reduction: float | None
    high_risk_merges: list[dict[str, Any]]


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "version": __version__}


@app.post("/resolve", response_model=ResolveResponse)
def resolve(req: ResolveRequest) -> ResolveResponse:
    if len(req.records) > MAX_SYNC_RECORDS:
        raise HTTPException(413, f"batch over sync ceiling ({MAX_SYNC_RECORDS}); use worker path")
    records = [Record(record_id=r.record_id, fields=r.fields, source=r.source) for r in req.records]
    try:
        out = _pipeline.run(records)
    except ValueError as exc:  # e.g. degenerate empty corpus after blocking
        raise HTTPException(422, str(exc)) from exc
    return ResolveResponse(
        clusters=sorted(out.clusters.values(), key=len, reverse=True),
        candidate_pairs=len(out.scored_pairs),
        comparison_reduction=out.blocking.get("comparison_reduction"),
        high_risk_merges=[
            {"pair": sorted(c["edge"]), "cluster_size": c["cluster_size"]}
            for c in out.cascade.get("worst_cascades", [])  # type: ignore[union-attr]
        ],
    )


@app.get("/drift/status")
def drift_status() -> dict[str, Any]:
    if _drift.reference is None:
        return {"status": "no_reference_window", "hint": "run a validated batch, then set_reference"}
    return {"status": "armed", "reference_size": _drift.reference.candidate_count}


def main() -> None:
    """Console-script entry point (`er-api`)."""
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
