"""Fit the answer-level reranker on the MetaQA dev split.

For every dev question the search is run to depth 3 regardless of the gold hop count, the candidates
are collected with their paths, and a logistic model learns which candidate is the answer.
Writes results/rerank.npz and results/rerank_report.json.
"""
from __future__ import annotations

import json
import os
import statistics
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from engine.embed import TransE
from engine.kg import Graph, load_qa
from engine.llm import LLMClient
from engine.models import (AnswerReranker, Calibrator, FeatureExtractor, RERANK_FEATS, ValueModel,
                           lexical_scores, plan_scores_from_relations)
from engine.plan import get_plan
from engine.search import DualEngine, Params, ga_path
import random

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", "metaqa")
RES = os.path.join(ROOT, "results")
TOPK = 25


def auc(y, s):
    y, s = np.asarray(y), np.asarray(s)
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    order = np.argsort(np.concatenate([pos, neg]))
    ranks = np.empty(len(order))
    ranks[order] = np.arange(1, len(order) + 1)
    rp = ranks[: len(pos)].sum()
    return float((rp - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    t0 = time.time()
    g = Graph.load(os.path.join(DATA, "kb.txt"))
    emb = TransE.load(os.path.join(RES, "transe.npz"))
    calib = Calibrator.load(os.path.join(RES, "calib.npz"))
    value = ValueModel.load(os.path.join(RES, "value.npz"))
    client = LLMClient(cache_path=os.path.join(RES, "llm_cache.jsonl"))
    max_deg = max(1.0, np.log(1 + max(g.ent_degree.values())))

    X, y, meta = [], [], []
    for hop in (1, 2, 3):
        items = load_qa(os.path.join(DATA, f"qa_dev_{hop}hop.txt"), limit=n, seed=31 + hop)
        for it in items:
            plan = get_plan(client, it["question"], it["topic"], g.rels)
            fx = FeatureExtractor(g, plan_scores_from_relations(plan["relations"]),
                                  lexical_scores(it["question"], g.rels), emb,
                                  plan_members=set(plan["relations"]), plan_list=plan["relations"])
            p = Params(budget=200, hop=3)
            eng = DualEngine(g, fx, calib, value, p, answers=set())
            eng.run(it["topic"])
            gold = set(it["answers"])
            cands = {}
            for ent, sc in eng.best.items():
                depth, _mean, pmax = eng.node_info.get(ent, (len(eng.best_path.get(ent, ())) or 1, sc, 0.0))
                cands[ent] = (eng.best_path.get(ent, ()), max(1, depth), sc, pmax, eng.support.get(ent, 1))
            ents, Xq = AnswerReranker.matrix(cands, g, plan["relations"], max_deg, plan["hops"] or 0, TOPK)
            for i, ent in enumerate(ents):
                X.append(Xq[i])
                y.append(1.0 if ent in gold else 0.0)
        print(f"[rerank] {hop}-hop done  {time.time() - t0:.0f}s", flush=True)

    X = np.array(X)
    y = np.array(y)
    print(f"[rerank] samples={len(y)} positives={int(y.sum())} ({100 * y.mean():.1f}%)", flush=True)
    rng = np.random.RandomState(0)
    idx = rng.permutation(len(y))
    cut = int(0.8 * len(idx))
    tr, te = idx[:cut], idx[cut:]
    m = AnswerReranker().fit(X[tr], y[tr])
    ptr, pte = m.predict(X[tr]), m.predict(X[te])
    acc_tr = float(((ptr > 0.5) == (y[tr] > 0.5)).mean())
    acc_te = float(((pte > 0.5) == (y[te] > 0.5)).mean())
    rep = {
        "n": int(len(y)), "positives": int(y.sum()), "topk": TOPK,
        "auc_train": round(auc(y[tr], ptr), 4), "auc_test": round(auc(y[te], pte), 4),
        "acc_train": round(acc_tr, 4), "acc_test": round(acc_te, 4),
        "brier_test": round(float(((pte - y[te]) ** 2).mean()), 4),
        "weights": [round(float(w), 3) for w in m.model.w],
        "feats": RERANK_FEATS + ["bias"],
        "elapsed_s": round(time.time() - t0, 1),
        "llm_calls": client.calls,
    }
    m.save(os.path.join(RES, "rerank.npz"))
    with open(os.path.join(RES, "rerank_report.json"), "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=2)
    print(json.dumps(rep, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
