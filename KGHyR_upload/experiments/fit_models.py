"""Fit the two light-weight modules: small-sample calibrator and value model.

Usage:  python -X utf8 experiments/fit_models.py [--no-llm]
Outputs results/calib.npz, results/value.npz and results/fit_report.json
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from engine.embed import TransE
from engine.kg import Graph, load_qa
from engine.llm import LLMClient
from engine.models import (Calibrator, FeatureExtractor, GoldOracle, ValueModel, ece, lexical_scores,
                           plan_scores_from_relations)
from engine.plan import get_plan

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", "metaqa")
RES = os.path.join(ROOT, "results")


def collect_edge_samples(g, oracle, items, hop, emb, client, rng, per_state_neg=3):
    X, y = [], []
    for it in items:
        plan = get_plan(client, it["question"], it["topic"], g.rels, max_hop=3)
        fx = FeatureExtractor(g, plan_scores_from_relations(plan["relations"]),
                              lexical_scores(it["question"], g.rels), emb,
                              plan_members=set(plan["relations"]), plan_list=plan["relations"])
        dist = oracle.distances(it["answers"], hop)
        frontier = [(it["topic"], ())]
        seen = {it["topic"]}
        for depth in range(hop):
            nxt_frontier = []
            for ent, steps in frontier:
                edges = g.neighbours(ent)
                pos, neg = [], []
                for direction, rel, nxt in edges:
                    x = fx.features(ent, direction, rel, nxt, depth)
                    d = dist.get(nxt)
                    if d is not None and d <= hop - (depth + 1):
                        pos.append(x)
                    else:
                        neg.append(x)
                    if depth + 1 < hop and nxt not in seen and len(nxt_frontier) < 60:
                        seen.add(nxt)
                        nxt_frontier.append((nxt, steps + ((direction, rel, nxt),)))
                for x in pos:
                    X.append(x)
                    y.append(1.0)
                if len(neg) > per_state_neg:
                    neg = rng.sample(neg, per_state_neg)
                for x in neg:
                    X.append(x)
                    y.append(0.0)
            frontier = nxt_frontier
            if not frontier:
                break
    return np.array(X), np.array(y)


def collect_value_samples(g, oracle, items, hop, fx, rng, max_states=60):
    X, y = [], []
    max_deg = max(1.0, np.log(1 + max(g.ent_degree.values())))
    for it in items:
        dist = oracle.distances(it["answers"], hop)
        frontier = [(it["topic"], 0, 0.0, 0.0)]
        seen = set()
        for depth in range(hop + 1):
            nxt_frontier = []
            for ent, d, cost, pmax in frontier:
                if (ent, d) in seen or len(seen) > 400:
                    continue
                seen.add((ent, d))
                label = 1.0 if (dist.get(ent) is not None and dist[ent] <= hop - d) else 0.0
                if rng.random() < 0.5 or label > 0:
                    X.append(np.array([d / hop, -cost / max(1, d), pmax,
                                       -np.log(1 + g.degree(ent)) / max_deg,
                                       -cost / max(1, d), 0.0]))
                    y.append(label)
                if d < hop:
                    edges = g.neighbours(ent)
                    edges = sorted(edges, key=lambda e: rng.random())[: max(4, min(8, len(edges)))]
                    for direction, rel, nb in edges:
                        p = fx.features(ent, direction, rel, nb)
                        pr = float(min(max(0.05 + 0.6 * p[0] + 0.3 * p[1], 0.02), 0.98))
                        nxt_frontier.append((nb, d + 1, cost - np.log(pr), max(pmax, pr)))
            frontier = nxt_frontier
            if len(X) > max_states * len(items):
                break
    return np.array(X), np.array(y)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-llm", action="store_true")
    ap.add_argument("--calib-q", type=int, default=50)
    ap.add_argument("--value-q", type=int, default=100)
    args = ap.parse_args()

    os.makedirs(RES, exist_ok=True)
    g = Graph.load(os.path.join(DATA, "kb.txt"))
    oracle = GoldOracle(g)
    emb_path = os.path.join(RES, "transe.npz")
    emb = TransE.load(emb_path) if os.path.exists(emb_path) else None
    client = None if args.no_llm else LLMClient(cache_path=os.path.join(RES, "llm_cache.jsonl"))
    rng = random.Random(2026)

    dev = {h: load_qa(os.path.join(DATA, f"qa_dev_{h}hop.txt")) for h in (1, 2, 3)}
    report = {"llm": not args.no_llm, "emb": emb is not None}

    t0 = time.time()
    calib_items = rng.sample(dev[1], 20) + rng.sample(dev[2], 20) + rng.sample(dev[3], 20)
    calib_items = calib_items[: args.calib_q]
    chunks = [(calib_items[:15], 1), (calib_items[15:32], 2), (calib_items[32:], 3)]
    Xs, ys = [], []
    for items, hop in chunks:
        if not items:
            continue
        x, y = collect_edge_samples(g, oracle, items, hop, emb, client, rng)
        Xs.append(x)
        ys.append(y)
    X = np.vstack(Xs)
    y = np.concatenate(ys)
    idx = list(range(len(X)))
    rng.shuffle(idx)
    cut = int(len(X) * 0.8)
    tr, te = idx[:cut], idx[cut:]
    calib = Calibrator().fit(X[tr], y[tr])
    p_cal = calib.model.predict(X[te])
    p_raw = np.array([Calibrator.raw_prior(x) for x in X[te]])
    report["calib"] = {
        "questions": len(calib_items),
        "edge_samples": int(len(X)),
        "positive_rate": round(float(y.mean()), 4),
        "ece_raw": round(ece(p_raw, y[te]), 4),
        "ece_calibrated": round(ece(p_cal, y[te]), 4),
        "acc_raw": round(float(((p_raw > 0.5) == (y[te] > 0.5)).mean()), 4),
        "acc_calibrated": round(float(((p_cal > 0.5) == (y[te] > 0.5)).mean()), 4),
        "weights": [round(float(w), 3) for w in calib.model.w.tolist()],
    }
    calib.save(os.path.join(RES, "calib.npz"))

    val_items = rng.sample(dev[2], 50) + rng.sample(dev[3], 50)
    vx, vy = [], []
    for items, hop in [(val_items[:50], 2), (val_items[50:], 3)]:
        fx = FeatureExtractor(g, {}, lexical_scores("", g.rels), emb)
        x, yy = collect_value_samples(g, oracle, items, hop, fx, rng)
        vx.append(x)
        vy.append(yy)
    VX = np.vstack(vx)
    VY = np.concatenate(vy)
    vidx = list(range(len(VX)))
    rng.shuffle(vidx)
    vcut = int(len(VX) * 0.8)
    vm = ValueModel().fit(VX[vidx[:vcut]], VY[vidx[:vcut]])
    pv = vm.model.predict(VX[vidx[vcut:]])
    report["value"] = {
        "questions": len(val_items),
        "states": int(len(VX)),
        "positive_rate": round(float(VY.mean()), 4),
        "acc": round(float(((pv > 0.5) == (VY[vidx[vcut:]] > 0.5)).mean()), 4),
        "brier": round(float(((pv - VY[vidx[vcut:]]) ** 2).mean()), 4),
    }
    vm.save(os.path.join(RES, "value.npz"))

    report["elapsed_s"] = round(time.time() - t0, 1)
    report["llm_calls"] = 0 if client is None else client.calls
    with open(os.path.join(RES, "fit_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
