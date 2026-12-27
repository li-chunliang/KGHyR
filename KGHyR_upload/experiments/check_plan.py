"""Quick quality check of LLM plans (relation-set coverage & order accuracy) on dev questions."""
from __future__ import annotations

import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from engine.kg import Graph, load_qa
from engine.llm import LLMClient, stable_key
from engine.plan import REL_DOC, parse_plan, get_plan

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", "metaqa")

SHOTS = """Examples:

Question: what movies did [Tom Hanks] star in
Topic entity: Tom Hanks
Answer: {"hops": 1, "relations": ["starred_actors"]}

Question: who directed the movies that [Meg Ryan] starred in
Topic entity: Meg Ryan
Answer: {"hops": 2, "relations": ["starred_actors", "directed_by"]}

Question: what languages were the films written by the writer of [Heat] in
Topic entity: Heat
Answer: {"hops": 3, "relations": ["written_by", "written_by", "in_language"]}

"""


def prompt_v2(question, topic, rels):
    rel_txt = "\n".join(f"- {r}: {REL_DOC.get(r, r)}" for r in rels)
    return (f"{SHOTS}Question: {question.replace('[', '').replace(']', '')}\nTopic entity: {topic}\n\n"
            f"Relation types you may use:\n{rel_txt}\n\n"
            'Reply with one JSON object only, like {"hops": 2, "relations": ["starred_actors", "directed_by"]}. '
            "Relations must be listed in the order they are traversed, and repeated if a hop uses the same relation twice.")


def gold_relations(g, topic, answers, hop):
    """All relation sequences of paths topic -> answer with length == hop (deduplicated)."""
    seqs = set()

    def dfs(ent, depth, seq):
        if depth == hop:
            if ent in answers:
                seqs.add(tuple(seq))
            return
        for _d, r, nb in g.neighbours(ent):
            dfs(nb, depth + 1, seq + [r])

    dfs(topic, 0, [])
    return seqs


def main():
    g = Graph.load(os.path.join(DATA, "kb.txt"))
    client = LLMClient(cache_path=os.path.join(ROOT, "results", "llm_cache_v2.jsonl"))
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
            plan = get_plan(client, it["question"], it["topic"], g.rels, version="v4")
            pred = set(plan["relations"])
            best = max((len(pred & s) / max(1, len(s | pred)) for s in gold_rel_sets), default=0.0)
            stats["n"] += 1
            stats["set_cov"] += best
            stats["order_hit"] += int(bool(plan["relations"]) and plan["relations"][0] in gold_first)
            stats["hop_hit"] += int(plan["hops"] == hop)
            stats["raw_set_full"] += int(frozenset(pred) in gold_rel_sets)
    n = max(1, stats["n"])
    print({"n": stats["n"],
           "relation_set_jaccard": round(stats["set_cov"] / n, 4),
           "first_relation_hit": round(stats["order_hit"] / n, 4),
           "hop_accuracy": round(stats["hop_hit"] / n, 4),
           "exact_set": round(stats["raw_set_full"] / n, 4)})


if __name__ == "__main__":
    main()

