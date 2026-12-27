"""GA-Opt: offline evolution of the search hyper-parameters on the dev split.

Genome = [lam, c_puct, prior_mix, prune, split]; fitness = Hits@1 - 0.0004 * mean expansions.
Writes results/ga_opt.json (best genome + per-generation statistics for the convergence curve).
"""
from __future__ import annotations

import argparse
import json
import os
import random
import statistics
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from engine.embed import TransE
from engine.kg import Graph, load_qa
from engine.llm import LLMClient
from engine.models import (Calibrator, FeatureExtractor, ValueModel, lexical_scores,
                           plan_scores_from_relations)
from engine.plan import get_plan
from engine.search import DualEngine, Params

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", "metaqa")
RES = os.path.join(ROOT, "results")

BOUNDS = [(0.2, 2.5), (0.5, 3.0), (0.3, 1.0), (0.0, 0.12), (0.2, 0.8)]
NAMES = ["lam", "c_puct", "prior_mix", "prune", "split"]


def build_cases(g, client, items_by_hop):
    cases = []
    for hop, items in items_by_hop.items():
        for it in items:
            plan = get_plan(client, it["question"], it["topic"], g.rels)
            cases.append({
                "hop": hop, "topic": it["topic"], "answers": set(it["answers"]),
                "fx": FeatureExtractor(g, plan_scores_from_relations(plan["relations"]),
                                       lexical_scores(it["question"], g.rels), EMB,
                                       plan_members=set(plan["relations"]), plan_list=plan["relations"]),
            })
    return cases


def evaluate(g, calib, value, cases, genome, budget):
    lam, c_puct, prior_mix, prune, split = genome
    p = Params(lam=lam, c_puct=c_puct, prior_mix=prior_mix, prune=prune, split=split, budget=budget)
    hits, exps = 0, []
    for c in cases:
        p.hop = c["hop"]
        eng = DualEngine(g, c["fx"], calib, value, p, answers=set())
        out = eng.run(c["topic"])
        best = out["answers"]
        exps.append(out["expansions"])
        if best:
            top = max(best.items(), key=lambda x: x[1])[0]
            hits += int(top in c["answers"])
    return hits / max(1, len(cases)), statistics.mean(exps)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pop", type=int, default=12)
    ap.add_argument("--gens", type=int, default=8)
    ap.add_argument("--dev-n", type=int, default=40)
    ap.add_argument("--budget", type=int, default=200)
    args = ap.parse_args()

    global EMB
    g = Graph.load(os.path.join(DATA, "kb.txt"))
    EMB = TransE.load(os.path.join(RES, "transe.npz"))
    calib = Calibrator.load(os.path.join(RES, "calib.npz"))
    value = ValueModel.load(os.path.join(RES, "value.npz"))
    client = LLMClient(cache_path=os.path.join(RES, "llm_cache.jsonl"))
    rng = random.Random(2026)

    dev2 = load_qa(os.path.join(DATA, "qa_dev_2hop.txt"), limit=args.dev_n // 2, seed=31)
    dev3 = load_qa(os.path.join(DATA, "qa_dev_3hop.txt"), limit=args.dev_n - args.dev_n // 2, seed=32)
    cases = build_cases(g, client, {2: dev2, 3: dev3})
    print(f"[ga] {len(cases)} dev cases", flush=True)

    def rand_genome():
        return [rng.uniform(*b) for b in BOUNDS]

    pop = [rand_genome() for _ in range(args.pop)]
    default = [0.5, 1.0, 0.5, 0.0, 0.5]
    pop[0] = default[:]
    history = []
    best_hist = []
    t0 = time.time()
    cache: dict[tuple, float] = {}

    for gen in range(args.gens):
        scored = []
        for genome in pop:
            key = tuple(round(x, 3) for x in genome)
            if key in cache:
                f = cache[key]
            else:
                h, e = evaluate(g, calib, value, cases, genome, args.budget)
                f = h - 0.0004 * e
                cache[key] = f
            scored.append((f, genome))
        scored.sort(key=lambda x: -x[0])
        best_hist.append({"gen": gen + 1, "best": round(scored[0][0], 4),
                          "mean": round(statistics.mean(s[0] for s in scored), 4),
                          "top5": [round(s[0], 4) for s in scored[:5]]})
        print(f"[ga] gen {gen + 1}/{args.gens} best={scored[0][0]:.4f} "
              f"mean={best_hist[-1]['mean']:.4f} gene={[round(x, 3) for x in scored[0][1]]}", flush=True)
        # elitism + blend crossover + gaussian mutation
        elite = [s[1] for s in scored[:2]]
        children = [e[:] for e in elite]
        while len(children) < args.pop:
            a, b = rng.sample(elite, 2) if len(elite) > 1 else (elite[0], elite[0])
            child = []
            for i, (lo, hi) in enumerate(BOUNDS):
                w = rng.random()
                v = w * a[i] + (1 - w) * b[i]
                if rng.random() < 0.35:
                    v += rng.gauss(0, 0.12 * (hi - lo))
                child.append(min(hi, max(lo, v)))
            children.append(child)
        pop = children

    best = max(cache.items(), key=lambda kv: kv[1])[0]
    genome = dict(zip(NAMES, [round(x, 3) for x in best]))
    hits, exps = evaluate(g, calib, value, cases, list(best), args.budget)
    out = {
        "genome": genome,
        "dev_hits1": round(100 * hits, 2),
        "dev_expansions": round(exps, 1),
        "default": dict(zip(NAMES, default)),
        "history": best_hist,
        "evals": len(cache),
        "genome_evals_total": len(cache) * len(cases),
        "elapsed_s": round(time.time() - t0, 1),
        "llm_calls": client.calls,
    }
    with open(os.path.join(RES, "ga_opt.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    with open(os.path.join(RES, "ga_params.json"), "w", encoding="utf-8") as f:
        json.dump(genome, f, ensure_ascii=False, indent=2)
    print(json.dumps({k: v for k, v in out.items() if k != "history"}, ensure_ascii=False, indent=2))
    print(json.dumps(best_hist, ensure_ascii=False))


if __name__ == "__main__":
    main()
