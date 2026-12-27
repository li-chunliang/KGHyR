"""FastAPI backend for KGHyR (serves the search engine and the demo UI).

Run:
    python -X utf8 -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
"""
from __future__ import annotations

import json
import os
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from engine.embed import TransE
from engine.kg import Graph
from engine.llm import LLMClient
from engine.models import (Calibrator, FeatureExtractor, ValueModel, lexical_scores,
                           plan_scores_from_relations)
from engine.plan import get_plan
from engine.search import DualEngine, Params, ga_path
import random

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", "metaqa")
RES = os.path.join(ROOT, "results")
FRONT = os.path.join(ROOT, "frontend")

app = FastAPI(title="KGHyR", version="1.0")

GRAPH = Graph.load(os.path.join(DATA, "kb.txt"))
EMB = TransE.load(os.path.join(RES, "transe.npz")) if os.path.exists(os.path.join(RES, "transe.npz")) else None
CALIB = Calibrator.load(os.path.join(RES, "calib.npz")) if os.path.exists(os.path.join(RES, "calib.npz")) else None
VALUE = ValueModel.load(os.path.join(RES, "value.npz")) if os.path.exists(os.path.join(RES, "value.npz")) else None
CLIENT = LLMClient(cache_path=os.path.join(RES, "llm_cache.jsonl"))
TUNED = {}
if os.path.exists(os.path.join(RES, "ga_params.json")):
    TUNED = json.load(open(os.path.join(RES, "ga_params.json"), encoding="utf-8"))
RNG = random.Random(7)


class AskRequest(BaseModel):
    question: str
    topic: str
    hop: int = 2
    budget: int = 200
    use_ga: bool = True
    use_check: bool = True


def _plan(question: str, topic: str):
    try:
        return get_plan(CLIENT, question, topic, GRAPH.rels), True
    except Exception:
        return {"hops": None, "relations": [], "llm": False}, False


def _run(question: str, topic: str, hop: int, budget: int, params: Params):
    plan, llm_ok = _plan(question, topic)
    fx = FeatureExtractor(GRAPH, plan_scores_from_relations(plan["relations"]),
                          lexical_scores(question, GRAPH.rels), EMB,
                          plan_members=set(plan["relations"]), plan_list=plan["relations"])
    params.hop = hop
    params.budget = budget
    eng = DualEngine(GRAPH, fx, CALIB, VALUE, params, answers=set())
    t0 = time.time()
    out = eng.run(topic)
    ms = (time.time() - t0) * 1000
    best = out["answers"]
    target_rel = plan["relations"][-1] if plan["relations"] else None
    items = sorted(best.items(), key=lambda x: -x[1])[:10]
    if items:
        top = items[0][1]
        items = [(e, s) for e, s in items if s >= top - 0.5]
    cands = [(e, eng.best_path.get(e, ())) for e, _ in items[:6]]
    rescored = ga_path(cands, {e: best[e] for e in best}, RNG) if cands else {}
    order = sorted(rescored.items(), key=lambda x: -x[1])[: max(1, len(items))]

    def conforms(a):
        st = eng.best_path.get(a)
        return bool(st) and (target_rel is None or st[-1][1] == target_rel)

    answers = [{"entity": e, "score": round(float(s), 4), "supported": conforms(e)} for e, s in order]
    return {
        "plan": plan,
        "llm_ok": llm_ok,
        "answers": answers,
        "best_path": [{"direction": d, "relation": r, "entity": n} for d, r, n in
                      (eng.best_path.get(order[0][0], ()) if order else ())],
        "stats": {
            "expansions": out["expansions"],
            "latency_ms": round(ms, 1),
            "llm_calls": 1 if llm_ok else 0,
            "candidates": len(best),
        },
    }


@app.get("/api/health")
def health():
    return {"status": "ok", "entities": len(GRAPH.ent_degree), "triples": GRAPH.triples,
            "llm": CLIENT.alive(), "tuned": TUNED}


@app.get("/api/graph")
def graph(entity: str, hop: int = 1):
    """Small neighbourhood for the path panel."""
    nodes, edges, seen = {entity}, [], {entity}
    frontier = [entity]
    for _ in range(max(1, min(hop, 2))):
        nxt = []
        for e in frontier:
            for d, r, nb in GRAPH.neighbours(e)[:14]:
                edges.append({"source": e if d == "fwd" else nb, "target": nb if d == "fwd" else e,
                              "relation": r})
                if nb not in seen:
                    seen.add(nb)
                    nxt.append(nb)
        frontier = nxt
        if len(seen) > 40:
            break
    return {"nodes": sorted(seen), "edges": edges}


@app.post("/api/ask")
def ask(req: AskRequest):
    p = Params(budget=req.budget)
    if req.use_ga and TUNED:
        for k, v in TUNED.items():
            if hasattr(p, k):
                setattr(p, k, float(v))
    res = _run(req.question, req.topic, req.hop, req.budget, p)
    if req.use_check:
        res["answers"] = [a for a in res["answers"] if a["supported"]]
        res["abstain"] = len(res["answers"]) == 0
    return JSONResponse(res)


@app.post("/api/compare")
def compare(req: AskRequest):
    """Left: uncalibrated LLM prior + beam-like greedy walk; right: full KGHyR."""
    p_raw = Params(budget=req.budget, hop=req.hop, use_calib=False, use_memory=False, use_value=False,
                   prior_mix=1.0, prune=0.0, split=0.0)
    raw = _run(req.question, req.topic, req.hop, req.budget, p_raw)
    tuned = Params(budget=req.budget)
    if TUNED:
        for k, v in TUNED.items():
            if hasattr(tuned, k):
                setattr(tuned, k, float(v))
    full = _run(req.question, req.topic, req.hop, req.budget, tuned)
    return JSONResponse({"raw": raw, "full": full})


@app.get("/api/metrics")
def metrics():
    path = os.path.join(RES, "eval_main.json")
    if not os.path.exists(path):
        return {"summary": {}, "prior": {}}
    d = json.load(open(path, encoding="utf-8"))
    return {"summary": d["summary"], "prior": d.get("prior", {}), "config": d.get("config", {})}


app.mount("/static", StaticFiles(directory=FRONT), name="static")


@app.get("/")
def index():
    return FileResponse(os.path.join(FRONT, "index.html"))

