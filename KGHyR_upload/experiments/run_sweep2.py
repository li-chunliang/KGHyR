"""Sensitivity of the dual engine to (lam, c_puct) on 2-hop MetaQA questions.

Same selection protocol as run_eval.py (AnswerReranker), MAXHOP search.
usage: python -X utf8 experiments/run_sweep2.py [n]
"""
from __future__ import annotations

import json
import math
import os
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from engine.embed import TransE
from engine.kg import Graph, load_qa
from engine.llm import LLMClient
from engine.models import (AnswerReranker, Calibrator, FeatureExtractor, ValueModel,
                           lexical_scores, plan_scores_from_relations)
from engine.plan import get_plan
from engine.search import DualEngine, Params
from experiments.run_eval import MAXHOP, select_by_rerank

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", "metaqa")
RES = os.path.join(ROOT, "results")
LAMS = [0.4, 0.7, 1.1, 1.6, 2.2]
CPUCTS = [0.6, 1.0, 1.4, 2.0]


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 150
    t0 = time.time()
    g = Graph.load(os.path.join(DATA, "kb.txt"))
    emb = TransE.load(os.path.join(RES, "transe.npz"))
    calib = Calibrator.load(os.path.join(RES, "calib.npz"))
    value = ValueModel.load(os.path.join(RES, "value.npz"))
    reranker = AnswerReranker.load(os.path.join(RES, "rerank.npz"))
    client = LLMClient(cache_path=os.path.join(RES, "llm_cache.jsonl"))
    max_deg = max(1.0, math.log(1 + max(g.ent_degree.values())))
    items = load_qa(os.path.join(DATA, "qa_test_2hop.txt"), limit=n, seed=2028)
    cases = []
    for it in items:
        plan = get_plan(client, it["question"], it["topic"], g.rels, max_hop=MAXHOP)
        fx = FeatureExtractor(g, plan_scores_from_relations(plan["relations"]),
                              lexical_scores(it["question"], g.rels), emb,
                              plan_members=set(plan["relations"]), plan_list=plan["relations"])
        cases.append((it, plan, fx))
    print(f"[sweep2] {len(cases)} 2-hop questions", flush=True)

    grid = []
    for lam in LAMS:
        row = []
        for cp in CPUCTS:
            hits = []
            for it, plan, fx in cases:
                p = Params(lam=lam, c_puct=cp, hop=MAXHOP)
                eng = DualEngine(g, fx, calib, value, p, answers=set())
                out = eng.run(it["topic"])
                cands = {}
                for e, sc in eng.best.items():
                    depth, _mean, pmax = eng.node_info.get(e, (len(eng.best_path.get(e, ())) or 1, sc, 0.0))
                    cands[e] = (eng.best_path.get(e, ()), max(1, depth), sc, pmax, eng.support.get(e, 1))
                pred, _top = select_by_rerank(reranker, cands, g, plan["relations"], max_deg,
                                              plan["hops"] or 0)
                hits.append(1.0 if (pred and pred[0] in set(it["answers"])) else 0.0)
            row.append(round(100 * statistics.mean(hits), 2))
            print(f"lam={lam} c_puct={cp} hits1={row[-1]}", flush=True)
        grid.append(row)
    out = {"lams": LAMS, "cpucts": CPUCTS, "hits1": grid, "n": len(cases),
           "elapsed_s": round(time.time() - t0, 1)}
    with open(os.path.join(RES, "sweep2.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(json.dumps(grid))
    print("done", round(time.time() - t0, 1), "s")


if __name__ == "__main__":
    main()
