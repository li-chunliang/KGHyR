"""Sensitivity of the dual engine to (lam, c_puct) on 2-hop MetaQA questions."""
from __future__ import annotations

import json
import os
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from engine.embed import TransE
from engine.kg import Graph, load_qa
from engine.llm import LLMClient
from engine.models import Calibrator, FeatureExtractor, ValueModel, lexical_scores, plan_scores_from_relations
from engine.plan import get_plan
from engine.search import DualEngine, Params

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", "metaqa")
RES = os.path.join(ROOT, "results")
LAMS = [0.4, 0.7, 1.1, 1.6, 2.2]
CPUCTS = [0.6, 1.0, 1.4, 2.0]


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 30
    t0 = time.time()
    g = Graph.load(os.path.join(DATA, "kb.txt"))
    emb = TransE.load(os.path.join(RES, "transe.npz"))
    calib = Calibrator.load(os.path.join(RES, "calib.npz"))
    value = ValueModel.load(os.path.join(RES, "value.npz"))
    client = LLMClient(cache_path=os.path.join(RES, "llm_cache.jsonl"))
    items = load_qa(os.path.join(DATA, "qa_test_2hop.txt"), limit=n, seed=2028)
    cases = []
    for it in items:
        plan = get_plan(client, it["question"], it["topic"], g.rels)
        fx = FeatureExtractor(g, plan_scores_from_relations(plan["relations"]),
                              lexical_scores(it["question"], g.rels), emb,
                              plan_members=set(plan["relations"]), plan_list=plan["relations"])
        cases.append((it, fx))
    grid = []
    for lam in LAMS:
        row = []
        for cp in CPUCTS:
            hits = []
            for it, fx in cases:
                p = Params(lam=lam, c_puct=cp, hop=2)
                eng = DualEngine(g, fx, calib, value, p, answers=set())
                out = eng.run(it["topic"])
                best = out["answers"]
                if best:
                    top = max(best.values())
                    pred = [e for e, s in sorted(best.items(), key=lambda x: -x[1])[:10] if s >= top - 0.5]
                else:
                    pred = []
                hits.append(1.0 if (pred and pred[0] in set(it["answers"])) else 0.0)
            row.append(round(100 * statistics.mean(hits), 2))
            print(f"lam={lam} c_puct={cp} hits1={row[-1]}", flush=True)
        grid.append(row)
    out = {"lams": LAMS, "cpucts": CPUCTS, "hits1": grid, "n": len(cases),
           "elapsed_s": round(time.time() - t0, 1)}
    with open(os.path.join(RES, "sweep.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(json.dumps(grid))
    print("done", round(time.time() - t0, 1), "s")


if __name__ == "__main__":
    main()
