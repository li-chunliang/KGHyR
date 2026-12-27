"""TransE trained with numpy SGD on the local KB (no deep-learning framework required)."""
from __future__ import annotations

import json
import os

import numpy as np

from .kg import Graph


class TransE:
    def __init__(self, dim: int = 64, margin: float = 1.0, lr: float = 0.02, seed: int = 2026):
        self.dim, self.margin, self.lr = dim, margin, lr
        self.rng = np.random.default_rng(seed)
        self.ent2id: dict[str, int] = {}
        self.E: np.ndarray | None = None
        self.R: np.ndarray | None = None

    # ---------- io ----------
    def save(self, path: str, rels: list[str]):
        np.savez(path, E=self.E.astype(np.float32), R=self.R.astype(np.float32),
                 ents=np.array(list(self.ent2id.keys())), rels=np.array(rels))

    @classmethod
    def load(cls, path: str) -> "TransE":
        d = np.load(path, allow_pickle=False)
        obj = cls(dim=d["E"].shape[1])
        obj.E, obj.R = d["E"].astype(np.float64), d["R"].astype(np.float64)
        obj.ent2id = {str(e): i for i, e in enumerate(d["ents"])}
        obj.rels = [str(r) for r in d["rels"]]
        return obj

    # ---------- training ----------
    def fit(self, g: Graph, epochs: int = 6, batch: int = 2048, log_every: int = 1) -> "TransE":
        ents = sorted(set(g.out_edges) | set(g.in_edges))
        self.ent2id = {e: i for i, e in enumerate(ents)}
        rel2id = {r: i for i, r in enumerate(g.rels)}
        self.rels = g.rels
        self.E = self.rng.uniform(-6 / np.sqrt(self.dim), 6 / np.sqrt(self.dim), (len(ents), self.dim))
        self.R = self.rng.uniform(-6 / np.sqrt(self.dim), 6 / np.sqrt(self.dim), (len(g.rels), self.dim))

        H, Tt, Rr = [], [], []
        for s, lst in g.out_edges.items():
            for r, o in lst:
                H.append(self.ent2id[s]); Tt.append(self.ent2id[o]); Rr.append(rel2id[r])
        H, Tt, Rr = np.array(H), np.array(Tt), np.array(Rr)
        n = len(H)
        for ep in range(epochs):
            self.E /= np.clip(np.linalg.norm(self.E, axis=1, keepdims=True), 1e-9, None)
            perm = self.rng.permutation(n)
            total = 0.0
            for i in range(0, n, batch):
                idx = perm[i : i + batch]
                h, t, r = H[idx], Tt[idx], Rr[idx]
                corrupt_tail = self.rng.random(len(idx)) < 0.5
                h2 = np.where(corrupt_tail, h, self.rng.integers(0, len(ents), len(idx)))
                t2 = np.where(corrupt_tail, self.rng.integers(0, len(ents), len(idx)), t)
                dh = self.E[h] + self.R[r] - self.E[t]
                dpos = np.linalg.norm(dh, axis=1)
                dh2 = self.E[h2] + self.R[r] - self.E[t2]
                dneg = np.linalg.norm(dh2, axis=1)
                loss = self.margin + dpos - dneg
                mask = loss > 0
                if mask.any():
                    idxm = np.where(mask)[0]
                    hh, tt, rr = h[idxm], t[idxm], r[idxm]
                    hh2, tt2 = h2[idxm], t2[idxm]
                    grad_pos = dh[idxm] / np.clip(dpos[idxm, None], 1e-9, None)
                    grad_neg = dh2[idxm] / np.clip(dneg[idxm, None], 1e-9, None)
                    np.add.at(self.R, rr, -self.lr * (grad_pos - grad_neg))
                    np.add.at(self.E, hh, -self.lr * grad_pos)
                    np.add.at(self.E, tt, self.lr * grad_pos)
                    np.add.at(self.E, hh2, self.lr * grad_neg)
                    np.add.at(self.E, tt2, -self.lr * grad_neg)
                    total += float(loss[mask].sum())
            if (ep + 1) % log_every == 0:
                print(f"[transe] epoch {ep + 1}/{epochs} loss={total / max(1, n):.4f}", flush=True)
        self.E /= np.clip(np.linalg.norm(self.E, axis=1, keepdims=True), 1e-9, None)
        return self

    # ---------- scoring ----------
    def has(self, ent: str) -> bool:
        return ent in self.ent2id

    def score(self, h: str, r: str, t: str, scale: float = 0.5) -> float:
        """Returns a bounded similarity in [0, 1]; 0 when any symbol is unknown."""
        ih, it = self.ent2id.get(h), self.ent2id.get(t)
        ir = self.rels.index(r) if hasattr(self, "rels") and r in self.rels else None
        if ih is None or it is None or ir is None:
            return 0.0
        d = np.linalg.norm(self.E[ih] + self.R[ir] - self.E[it])
        return float(np.exp(-scale * d))

    def rank_objects(self, h: str, r: str, cands: list[str]) -> list[tuple[str, float]]:
        scored = [(c, self.score(h, r, c)) for c in cands]
        return sorted(scored, key=lambda x: -x[1])


if __name__ == "__main__":
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    kb = os.path.join(root, "data", "metaqa", "kb.txt")
    g = Graph.load(kb)
    t = TransE().fit(g, epochs=20)
    out = os.path.join(root, "results", "transe.npz")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    t.save(out, g.rels)
    print("saved", out, json.dumps({"ents": len(t.ent2id), "dim": t.dim}))
