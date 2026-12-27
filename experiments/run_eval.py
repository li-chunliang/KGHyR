"""Main evaluation driver: all methods on the local MetaQA test splits.

Every method returns a candidate set {entity: (steps, depth, mean_logp, prior_max, support)}; one
shared answer-level reranker then decides which candidate is the answer, so no method is told the
gold hop count.  Budget = number of expanded nodes, identical across methods.

Usage:
  python -X utf8 experiments/run_eval.py --n 300 --tag main
  python -X utf8 experiments/run_eval.py --n 300 --methods kghyr,kghyr_nocalib,kghyr_novalue,kghyr_noplan --tag ablation
"""
from __future__ import annotations

import argparse
import json
import math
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
from engine.models import (AnswerReranker, Calibrator, FeatureExtractor, GoldOracle, ValueModel, ece,
                           lexical_scores, plan_scores_from_relations)
from engine.plan import get_plan
from engine.search import AStar, DualEngine, MCTS, Params, ga_path

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", "metaqa")
RES = os.path.join(ROOT, "results")
MAXHOP = 3
TOPK = 25


# ------------------------------------------------------------------ helpers
def reachable(g: Graph, src: str, dst: str, hop: int, cap: int = 4000) -> bool:
    if src == dst:
        return hop >= 0
    frontier, seen = {src}, {src}
    for _ in range(hop):
        nxt = set()
        for e in frontier:
            for _d, _r, nb in g.neighbours(e):
                if nb == dst:
                    return True
                if nb not in seen:
                    seen.add(nb)
                    nxt.add(nb)
        frontier = nxt
        if not frontier or len(seen) > cap:
            return False
    return False


def f1_score(pred: list[str], gold: list[str]) -> float:
    p, gt = set(pred), set(gold)
    if not p or not gt:
        return 0.0
    tp = len(p & gt)
    if tp == 0:
        return 0.0
    prec, rec = tp / len(p), tp / len(gt)
    return 2 * prec * rec / (prec + rec)


def select_by_rerank(reranker: AnswerReranker, cands: dict, g: Graph, plan_list: list[str],
                     max_deg: float, plan_hops: int = 0, margin: float = 0.5) -> tuple[list[str], float]:
    """Rank candidates with the fitted answer model; keep those within `margin` probability of the best."""
    if not cands:
        return [], 0.0
    ents, X = AnswerReranker.matrix(cands, g, plan_list, max_deg, plan_hops, TOPK)
    if not ents:
        return [], 0.0
    p = reranker.predict(X)
    order = np.argsort(-p)
    top = float(p[order[0]])
    keep = [ents[i] for i in order if p[i] >= max(top - margin, 0.5 * top)][:10]
    return keep, top


# ------------------------------------------------------------------ baselines
def run_bfs_subgraph(g: Graph, topic: str, max_hop: int = MAXHOP, maxdeg: int = 40):
    """Enumerate the k-hop neighbourhood; candidate score = path mass (normalised to a log-prob)."""
    paths: dict[str, list[tuple]] = {topic: [()]}
    frontier = [topic]
    exp = 0
    for _ in range(max_hop):
        nxt_frontier = []
        for e in frontier:
            edges = g.neighbours(e)
            exp += len(edges)
            for d, r, nb in edges[:maxdeg]:
                for st in paths.get(e, [])[:4]:
                    paths.setdefault(nb, []).append(st + ((d, r, nb),))
                if nb not in nxt_frontier:
                    nxt_frontier.append(nb)
        frontier = nxt_frontier
        if not frontier:
            break
    total = sum(len(v) for k, v in paths.items() if k != topic) or 1
    cands = {}
    for e, ps in paths.items():
        if e == topic or not ps:
            continue
        best = min(ps, key=len)
        mass = len(ps) / total
        lp = math.log(max(mass, 1e-6))
        cands[e] = (best, len(best), lp, lp, len(ps))
    return cands, exp


def run_beam(g: Graph, topic: str, scorer, width: int = 8, max_hop: int = MAXHOP):
    """Beam search to depth `max_hop`; every beam node is a candidate, score = summed log prior."""
    beams = [((), topic, 0.0)]
    cands: dict[str, tuple] = {}
    exp = 0
    for depth in range(1, max_hop + 1):
        nxt = []
        for steps, ent, sc in beams:
            for d, r, nb in g.neighbours(ent):
                exp += 1
                s = sc + scorer(ent, d, r, nb)
                nxt.append((steps + ((d, r, nb),), nb, s))
        if not nxt:
            break
        nxt.sort(key=lambda x: -x[2])
        beams = nxt[:width]
        for steps, ent, sc in beams:
            mean = sc / depth
            prev = cands.get(ent)
            if prev is None or mean > prev[2]:
                cands[ent] = (steps, depth, mean, mean - sc / depth + sc, 1)
    return cands, exp


# ------------------------------------------------------------------ main
METHODS = ["bfs_subgraph", "transe_beam", "llm_beam", "astar", "mcts", "kghyr",
           "kghyr_nocalib", "kghyr_nomem", "kghyr_novalue", "kghyr_noplan", "kghyr_defparams",
           "kghyr_nogapath", "kghyr_noslack"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--hops", default="1,2,3")
    ap.add_argument("--methods", default="bfs_subgraph,transe_beam,llm_beam,astar,mcts,kghyr")
    ap.add_argument("--tag", default="main")
    ap.add_argument("--budget", type=int, default=200)
    ap.add_argument("--params", default="", help="json file with tuned params")
    args = ap.parse_args()

    t_start = time.time()
    g = Graph.load(os.path.join(DATA, "kb.txt"))
    emb = TransE.load(os.path.join(RES, "transe.npz"))
    calib = Calibrator.load(os.path.join(RES, "calib.npz"))
    value = ValueModel.load(os.path.join(RES, "value.npz"))
    reranker = AnswerReranker.load(os.path.join(RES, "rerank.npz"))
    oracle = GoldOracle(g)
    client = LLMClient(cache_path=os.path.join(RES, "llm_cache.jsonl"))
    max_deg = max(1.0, math.log(1 + max(g.ent_degree.values())))

    base = Params(budget=args.budget, hop=MAXHOP)
    if args.params and os.path.exists(args.params):
        with open(args.params, encoding="utf-8") as f:
            tuned = json.load(f)
        for k, v in tuned.items():
            if hasattr(base, k):
                setattr(base, k, type(getattr(base, k))(v))
        print("[params] tuned:", tuned, flush=True)

    rng = random.Random(11)
    records: dict[str, list] = {m: [] for m in args.methods.split(",")}
    edge_pred: dict[str, list] = {"raw": [], "calibrated": []}
    edge_lab: list[float] = []

    for hop in [int(h) for h in args.hops.split(",")]:
        items = load_qa(os.path.join(DATA, f"qa_test_{hop}hop.txt"), limit=args.n, seed=2026 + hop)
        print(f"[data] {hop}-hop: {len(items)} questions", flush=True)
        for qi, it in enumerate(items):
            plan = get_plan(client, it["question"], it["topic"], g.rels, max_hop=MAXHOP)
            pscores = plan_scores_from_relations(plan["relations"])
            lex = lexical_scores(it["question"], g.rels)
            fx = FeatureExtractor(g, pscores, lex, emb, plan_members=set(plan["relations"]),
                                  plan_list=plan["relations"])
            gold = it["answers"]
            gold_set = set(gold)

            # ---------- prior quality bookkeeping (edge level, for ECE) ----------
            dist_ans = oracle.distances(gold, hop)
            if qi < 60:
                for _d, r, nb in g.neighbours(it["topic"]):
                    x = fx.features(it["topic"], _d, r, nb, 0)
                    d = dist_ans.get(nb)
                    lab = 1.0 if (d is not None and d <= hop - 1) else 0.0
                    edge_pred["raw"].append(Calibrator.raw_prior(x))
                    edge_pred["calibrated"].append(calib(x))
                    edge_lab.append(lab)

            for method in records:
                p = Params(**{**base.__dict__})
                t0 = time.time()
                if method == "bfs_subgraph":
                    cands, exp = run_bfs_subgraph(g, it["topic"])
                elif method == "transe_beam":
                    cands, exp = run_beam(g, it["topic"], lambda c, d, r, n: emb.score(c, r, n))
                elif method == "llm_beam":
                    cands, exp = run_beam(g, it["topic"], lambda c, d, r, n:
                                          float(np.log(Calibrator.raw_prior(fx.features(c, d, r, n, 0)) + 1e-6)))
                else:
                    if method == "kghyr_nocalib":
                        p.use_calib = False
                    elif method == "kghyr_nomem":
                        p.use_memory = False
                    elif method == "kghyr_novalue":
                        p.use_value = False
                    elif method == "kghyr_noplan":
                        p.use_plan = False
                    elif method == "kghyr_noslack":
                        p.slack = 1.0
                    elif method == "kghyr_defparams":
                        p.lam, p.c_puct, p.prior_mix, p.split = Params().lam, 1.0, 0.5, 0.5
                    eng_cls = {"astar": AStar, "mcts": MCTS}.get(method, DualEngine)
                    eng = eng_cls(g, fx, calib, value, p, answers=set())
                    out = eng.run(it["topic"]) if eng_cls is DualEngine else eng.run(it["topic"], p.budget)
                    exp = out["expansions"]
                    cands = {}
                    for e, sc in eng.best.items():
                        depth, _mean, pmax = eng.node_info.get(e, (len(eng.best_path.get(e, ())) or 1, sc, 0.0))
                        cands[e] = (eng.best_path.get(e, ()), max(1, depth), sc, pmax,
                                    eng.support.get(e, 1))
                ms = (time.time() - t0) * 1000

                pool_hit = 1.0 if (gold_set & set(cands)) else 0.0
                pool_n = len(cands)
                pred, top = select_by_rerank(reranker, cands, g, plan["relations"], max_deg, plan["hops"] or 0)
                if method.startswith("kghyr") and method != "kghyr_nogapath" and len(pred) > 1:
                    sub = {e: cands[e][2] for e in pred[:6]}
                    rescored = ga_path([(e, cands[e][0]) for e in pred[:6]], sub, rng)
                    blend = {e: 0.8 * cands[e][2] + 0.2 * rescored.get(e, cands[e][2]) for e in pred[:6]}
                    pred = [e for e, _ in sorted(blend.items(), key=lambda x: -x[1])]

                # grounding: the answer path should close with the relation the plan names last
                target_rel = plan["relations"][-1] if plan["relations"] else None

                def conforms(a: str) -> bool:
                    st = cands.get(a, ((),))[0]
                    if not st:
                        return False
                    return target_rel is None or st[-1][1] == target_rel

                grounded = [a for a in pred if conforms(a)]
                conform_rate = (len(grounded) / len(pred)) if pred else 0.0
                supported = grounded if grounded else pred
                abstain = 1.0 if not supported else 0.0
                pred1 = supported[0] if supported else ""
                rec = {
                    "q": it["question"], "hop": hop, "plan_rels": plan["relations"], "plan_hop": plan["hops"],
                    "gold": gold, "n_pred": len(supported), "pred1": pred1,
                    "hit1": 1.0 if pred1 in gold_set else 0.0,
                    "f1": f1_score(supported, gold), "exp": exp, "ms": round(ms, 2),
                    "abstain": abstain, "gold_len": len(gold), "conform": round(conform_rate, 3),
                    "pool_hit": pool_hit, "pool_n": pool_n,
                    "top_score": round(float(top), 4),
                }
                records[method].append(rec)
            if (qi + 1) % 50 == 0:
                print(f"[{hop}-hop] {qi + 1}/{len(items)}  {time.time() - t_start:.0f}s", flush=True)

    # ---------- aggregate ----------
    summary = {}
    for method, recs in records.items():
        per_hop = {}
        for hop in sorted({r["hop"] for r in recs}):
            rs = [r for r in recs if r["hop"] == hop]
            per_hop[f"{hop}hop"] = {
                "n": len(rs),
                "hits1": round(100 * statistics.mean(r["hit1"] for r in rs), 2),
                "f1": round(100 * statistics.mean(r["f1"] for r in rs), 2),
                "exp": round(statistics.mean(r["exp"] for r in rs), 1),
                "ms": round(statistics.mean(r["ms"] for r in rs), 1),
                "abstain": round(100 * statistics.mean(r["abstain"] for r in rs), 2),
                "conform": round(100 * statistics.mean(r["conform"] for r in rs), 2),
                "pool_hit": round(100 * statistics.mean(r.get("pool_hit", 0) for r in rs), 2),
                "pool_n": round(statistics.mean(r.get("pool_n", 0) for r in rs), 1),
            }
        summary[method] = per_hop
    out = {
        "config": vars(args),
        "summary": summary,
        "prior": {
            "ece_raw": round(ece(np.array(edge_pred["raw"]), np.array(edge_lab)), 4),
            "ece_calibrated": round(ece(np.array(edge_pred["calibrated"]), np.array(edge_lab)), 4),
            "edges": len(edge_lab),
        },
        "elapsed_s": round(time.time() - t_start, 1),
        "llm_calls": client.calls,
    }
    os.makedirs(RES, exist_ok=True)
    with open(os.path.join(RES, f"eval_{args.tag}.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    with open(os.path.join(RES, f"records_{args.tag}.jsonl"), "w", encoding="utf-8") as f:
        for method, recs in records.items():
            for r in recs:
                f.write(json.dumps({"method": method, **r}, ensure_ascii=False) + "\n")
    print(json.dumps(out["summary"], ensure_ascii=False, indent=2))
    print(json.dumps(out["prior"], ensure_ascii=False))


if __name__ == "__main__":
    main()
