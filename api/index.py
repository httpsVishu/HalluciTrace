"""
api/index.py — FastAPI entry point
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from dotenv import load_dotenv

load_dotenv()

sys.path.insert(0, str(Path(__file__).parent / "engine"))

from extractor  import extract_claims, Claim
from verifier   import build_verifier, verify_all
from propagator import build_propagation_edges, summarize_propagation, compute_blast_radii
from replay     import build_replay_frames

app = FastAPI(title="HalluciTrace", version="1.0.0")
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"],
)

DATA_DIR   = Path(__file__).parent.parent / "data"
PUBLIC_DIR = Path(__file__).parent.parent / "public"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load(filename: str) -> list:
    p = DATA_DIR / filename
    if not p.exists():
        return []
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def _get_client(api_key: str = ""):
    key = api_key or os.getenv("OPENAI_API_KEY", "").strip()
    if not key:
        return None
    try:
        from openai import OpenAI
        return OpenAI(api_key=key)
    except Exception:
        return None


def _pipeline(steps: list[dict], refs: list[dict], api_key: str = "") -> dict:
    client = _get_client(api_key)

    # 1. Extract claims
    all_claims: list[Claim] = []
    for item in steps:
        claims = extract_claims(item["output"], step_id=int(item["step"]), client=client)
        all_claims.extend(claims)

    if not all_claims:
        raise HTTPException(400, "No claims could be extracted from the trace.")

    # 2. Verify — pass client so verifier can use OpenAI embeddings
    verifier = build_verifier(refs, client=client)
    results  = verify_all(all_claims, verifier)

    # 3. Propagation — pass client for embedding-based similarity
    edges   = build_propagation_edges(results, client=client)
    summary = summarize_propagation(results, edges)
    blast   = compute_blast_radii(results, edges)

    # 4. Replay frames
    frames = build_replay_frames(results, edges, blast)

    # 5. Heatmap matrix
    all_step_ids = sorted(set(r.step_id for r in results))
    step_index   = {s: i for i, s in enumerate(all_step_ids)}
    n = len(all_step_ids)
    matrix     = [[0] * n for _ in range(n)]
    edge_types = [[None] * n for _ in range(n)]

    for e in edges:
        si = step_index.get(e.source_step_id)
        ti = step_index.get(e.target_step_id)
        if si is not None and ti is not None and si != ti:
            matrix[si][ti] += 1
            if edge_types[si][ti] is None:
                edge_types[si][ti] = e.edge_type

    # 6. Per-step stats
    step_stats: dict[str, dict] = {}
    for r in results:
        sid = str(r.step_id)
        if sid not in step_stats:
            step_stats[sid] = {"true": 0, "false": 0, "unknown": 0, "total": 0}
        step_stats[sid][r.status] += 1
        step_stats[sid]["total"]  += 1
    for sid in step_stats:
        s = step_stats[sid]
        s["hallu_rate"] = round((s["false"] + s["unknown"]) / max(s["total"], 1), 4)

    return {
        "summary":  summary.to_dict(),
        "results":  [r.to_dict() for r in results],
        "edges":    [e.to_dict() for e in edges],
        "replay":   [f.to_dict() for f in frames],
        "heatmap": {
            "steps":      all_step_ids,
            "matrix":     matrix,
            "edge_types": edge_types,
            "step_stats": step_stats,
        },
    }


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

class TraceStep(BaseModel):
    step: int
    output: str

class RefClaim(BaseModel):
    claim: str
    status: str
    explanation: str = ""

class AnalyzeRequest(BaseModel):
    steps: list[TraceStep]
    reference_claims: list[RefClaim]
    openai_api_key: Optional[str] = None


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.get("/api/demos")
def list_demos():
    return [
        {"key": "tesla",    "name": "Tesla Research Agent (12 steps)"},
        {"key": "security", "name": "Security Audit Agent (10 steps)"},
    ]


@app.get("/api/demo/{name}")
def run_demo(name: str):
    mapping = {
        "tesla":    ("sample_run.json",       "reference_claims.json"),
        "security": ("security_run.json",     "security_reference.json"),
    }
    if name not in mapping:
        raise HTTPException(404, f"Demo '{name}' not found.")
    trace_file, ref_file = mapping[name]
    steps = _load(trace_file)
    refs  = _load(ref_file)
    if not steps or not refs:
        raise HTTPException(500, "Demo data files missing.")
    return _pipeline(steps, refs)


@app.post("/api/analyze")
def analyze(req: AnalyzeRequest):
    steps = [{"step": s.step, "output": s.output} for s in req.steps]
    refs  = [{"claim": r.claim, "status": r.status, "explanation": r.explanation}
             for r in req.reference_claims]
    return _pipeline(steps, refs, req.openai_api_key or "")

if os.getenv("VERCEL") != "1" and PUBLIC_DIR.exists():
    app.mount("/", StaticFiles(directory=str(PUBLIC_DIR), html=True), name="static")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "index:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        app_dir=str(Path(__file__).parent),
    )