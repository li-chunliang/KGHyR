"""Same protocol as check_plan.py, but with the prompt version the pipeline actually uses (v5)."""
from __future__ import annotations

import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from engine.kg import Graph, load_qa
from engine.llm import LLMClient
from engine.plan import get_plan
from experiments.check_plan import gold_relations

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", "metaqa")


def main():
    g = Graph.load(os.path.join(DATA, "kb.txt"))
    client = LLMClient(cache_path=os.path.join(ROOT, "results", "llm_cache.jsonl"))
    rng = random.Random(7)
    stats = {"n": 0, "set_cov": 0.0, "order_hit": 0, "hop_hit": 0, "raw_set_full": 0}
    for hop in (1, 2, 3):
        items = rng.sample(load_qa(os.path.join(DATA, f"qa_dev_{hop}hop.txt")), 12)
        for it in items:
            seqs = gold_relations(g, it["topic"], set(it["answers"]), hop)
            if not seqs:
                continue
            gold_rel_sets = {frozenset(s) for s in seqs}
            gold_first = {s[0] for s in seqs}
            plan = get_plan(client, it["question"], it["topic"], g.rels, version="v5")
            pred = set(plan["relations"])
            best = max((len(pred & s) / max(1, len(s | pred)) for s in gold_rel_sets), default=0.0)
            stats["n"] += 1
            stats["set_cov"] += best
            stats["order_hit"] += int(bool(plan["relations"]) and plan["relations"][0] in gold_first)
            stats["hop_hit"] += int(plan["hops"] == hop)
            stats["raw_set_full"] += int(frozenset(pred) in gold_rel_sets)
    n = max(1, stats["n"])
    out = {"n": stats["n"],
           "relation_set_jaccard": round(stats["set_cov"] / n, 4),
           "first_relation_hit": round(stats["order_hit"] / n, 4),
           "hop_accuracy": round(stats["hop_hit"] / n, 4),
           "exact_set": round(stats["raw_set_full"] / n, 4)}
    print(out)
    import json
    with open(os.path.join(ROOT, "results", "plan_quality_v5.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
