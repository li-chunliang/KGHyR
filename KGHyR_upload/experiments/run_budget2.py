"""Budget scaling under the SAME protocol as run_eval.py (reranker selection, MAXHOP search).

usage: python -X utf8 experiments/run_budget2.py [n] [hops]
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
BUDGETS = [40, 80, 120, 200, 320, 480]


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 150
    hops = [int(h) for h in (sys.argv[2] if len(sys.argv) > 2 else "2,3").split(",")]
    t0 = time.time()

    g = Graph.load(os.path.join(DATA, "kb.txt"))
    emb = TransE.load(os.path.join(RES, "transe.npz"))
    calib = Calibrator.load(os.path.join(RES, "calib.npz"))
    value = ValueModel.load(os.path.join(RES, "value.npz"))
    reranker = AnswerReranker.load(os.path.join(RES, "rerank.npz"))
    client = LLMClient(cache_path=os.path.join(RES, "llm_cache.jsonl"))
    max_deg = max(1.0, math.log(1 + max(g.ent_degree.values())))

    rows = []
    for hop in hops:
        items = load_qa(os.path.join(DATA, f"qa_test_{hop}hop.txt"), limit=n, seed=2026 + hop)
        cases = []
        for it in items:
            plan = get_plan(client, it["question"], it["topic"], g.rels, max_hop=MAXHOP)
            fx = FeatureExtractor(g, plan_scores_from_relations(plan["relations"]),
                                  lexical_scores(it["question"], g.rels), emb,
                                  plan_members=set(plan["relations"]),
                                  plan_list=plan["relations"])
            cases.append((it, plan, fx))
        print(f"[budget2] {hop}-hop: {len(cases)} questions", flush=True)
        for b in BUDGETS:
            hits, exps, ms, abst, pool = [], [], [], [], []
            for it, plan, fx in cases:
                p = Params(budget=b, hop=MAXHOP)
                eng = DualEngine(g, fx, calib, value, p, answers=set())
                t = time.time()
                out = eng.run(it["topic"])
                ms.append((time.time() - t) * 1000)
                cands = {}
                for e, sc in eng.best.items():
                    depth, _mean, pmax = eng.node_info.get(e, (len(eng.best_path.get(e, ())) or 1, sc, 0.0))
                    cands[e] = (eng.best_path.get(e, ()), max(1, depth), sc, pmax, eng.support.get(e, 1))
                pred, _top = select_by_rerank(reranker, cands, g, plan["relations"], max_deg,
                                              plan["hops"] or 0)
                gold = set(it["answers"])
                hits.append(1.0 if (pred and pred[0] in gold) else 0.0)
                pool.append(1.0 if (gold & set(cands)) else 0.0)
                abst.append(0.0 if pred else 1.0)
                exps.append(out["expansions"])
            rows.append({"hop": hop, "budget": b, "n": len(cases),
                         "hits1": round(100 * statistics.mean(hits), 2),
                         "pool_hit": round(100 * statistics.mean(pool), 1),
                         "expansions": round(statistics.mean(exps), 1),
                         "ms": round(statistics.mean(ms), 1),
                         "abstain": round(100 * statistics.mean(abst), 2)})
            print(f"  budget={b:4d} hits1={rows[-1]['hits1']:5.2f} pool={rows[-1]['pool_hit']:5.1f} "
                  f"exp={rows[-1]['expansions']:7.1f} {rows[-1]['ms']:.0f}ms", flush=True)

    with open(os.path.join(RES, "budget2.json"), "w", encoding="utf-8") as f:
        json.dump({"rows": rows, "budgets": BUDGETS, "elapsed_s": round(time.time() - t0, 1)},
                  f, ensure_ascii=False, indent=2)
    print("done", round(time.time() - t0, 1), "s")


if __name__ == "__main__":
    main()
