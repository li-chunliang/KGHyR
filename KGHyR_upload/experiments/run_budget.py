"""Budget scaling of the dual engine: Hits@1 / expansions / latency vs. total expansion budget."""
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
BUDGETS = [40, 80, 120, 200, 320, 480]


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 60
    t0 = time.time()
    g = Graph.load(os.path.join(DATA, "kb.txt"))
    emb = TransE.load(os.path.join(RES, "transe.npz"))
    calib = Calibrator.load(os.path.join(RES, "calib.npz"))
    value = ValueModel.load(os.path.join(RES, "value.npz"))
    client = LLMClient(cache_path=os.path.join(RES, "llm_cache.jsonl"))

    rows = []
    for hop in (2, 3):
        items = load_qa(os.path.join(DATA, f"qa_test_{hop}hop.txt"), limit=n, seed=2026 + hop)
        cases = []
        for it in items:
            plan = get_plan(client, it["question"], it["topic"], g.rels)
            fx = FeatureExtractor(g, plan_scores_from_relations(plan["relations"]),
                                  lexical_scores(it["question"], g.rels), emb,
                                  plan_members=set(plan["relations"]), plan_list=plan["relations"])
            cases.append((it, fx))
        print(f"[budget] {hop}-hop: {len(cases)} questions", flush=True)
        for b in BUDGETS:
            hits, exps, ms, abst = [], [], [], []
            for it, fx in cases:
                p = Params(budget=b, hop=hop)
                eng = DualEngine(g, fx, calib, value, p, answers=set())
                t = time.time()
                out = eng.run(it["topic"])
                ms.append((time.time() - t) * 1000)
                best = out["answers"]
                top = max(best.values()) if best else None
                pred = [e for e, s in sorted(best.items(), key=lambda x: -x[1])[:10] if s >= top - 0.5] if best else []
                hits.append(1.0 if (pred and pred[0] in set(it["answers"])) else 0.0)
                abst.append(1.0 if not pred else 0.0)
                exps.append(out["expansions"])
            rows.append({"hop": hop, "budget": b, "n": len(cases),
                         "hits1": round(100 * statistics.mean(hits), 2),
                         "expansions": round(statistics.mean(exps), 1),
                         "ms": round(statistics.mean(ms), 1),
                         "abstain": round(100 * statistics.mean(abst), 2)})
            print(f"  budget={b:4d} hits1={rows[-1]['hits1']:5.2f} exp={rows[-1]['expansions']:7.1f} "
                  f"{rows[-1]['ms']:.0f}ms", flush=True)

    with open(os.path.join(RES, "budget.json"), "w", encoding="utf-8") as f:
        json.dump({"rows": rows, "budgets": BUDGETS, "elapsed_s": round(time.time() - t0, 1)}, f,
                  ensure_ascii=False, indent=2)
    print("done", round(time.time() - t0, 1), "s")


if __name__ == "__main__":
    main()
