# -*- coding: utf-8 -*-
"""Recompute calibrator hold-out metrics exactly as experiments/fit_models.py does,
and dump both the reliability margins and a small json for the paper."""
import json
import os
import random
import sys

import numpy as np

ROOT = r"C:\Users\LCL\Doubao\chats\2026-12-26\new-chat\KGHyR"
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from engine.embed import TransE
from engine.kg import Graph, load_qa
from engine.llm import LLMClient
from engine.models import Calibrator, GoldOracle, ece
from experiments.fit_models import collect_edge_samples

DATA = os.path.join(ROOT, "data", "metaqa")
RES = os.path.join(ROOT, "results")
BUILD = r"C:\Users\LCL\Doubao\chats\2026-12-26\new-chat\build"

g = Graph.load(os.path.join(DATA, "kb.txt"))
oracle = GoldOracle(g)
emb = TransE.load(os.path.join(RES, "transe.npz"))
client = LLMClient(cache_path=os.path.join(RES, "llm_cache.jsonl"))
rng = random.Random(2026)
dev = {h: load_qa(os.path.join(DATA, f"qa_dev_{h}hop.txt")) for h in (1, 2, 3)}
calib_items = rng.sample(dev[1], 20) + rng.sample(dev[2], 20) + rng.sample(dev[3], 20)
calib_items = calib_items[:50]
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
te = idx[cut:]
calib = Calibrator.load(os.path.join(RES, "calib.npz"))
p_cal = calib.model.predict(X[te])
p_raw = np.array([Calibrator.raw_prior(x) for x in X[te]])
lab = y[te]

acc_raw = float(((p_raw > 0.5) == (lab > 0.5)).mean())
acc_cal = float(((p_cal > 0.5) == (lab > 0.5)).mean())
info = {
    "questions": len(calib_items), "edges": int(len(X)), "holdout": int(len(te)),
    "positive_rate": round(float(y.mean()), 4),
    "ece_raw": round(float(ece(p_raw, lab)), 4),
    "ece_cal": round(float(ece(p_cal, lab)), 4),
    "acc_raw": round(100 * acc_raw, 1), "acc_cal": round(100 * acc_cal, 1),
    "raw_values": sorted({round(float(v), 3) for v in p_raw}),
}
for v in info["raw_values"]:
    m = np.isclose(np.round(p_raw, 3), v)
    info[f"freq@{v}"] = round(float(lab[m].mean()), 3)
print(json.dumps(info, ensure_ascii=False, indent=2))
np.savez(os.path.join(BUILD, "calib_margins.npz"), raw=p_raw, cal=p_cal, lab=lab)
with open(os.path.join(BUILD, "calib_fig.json"), "w", encoding="utf-8") as f:
    json.dump(info, f, ensure_ascii=False, indent=2)
print("saved")
