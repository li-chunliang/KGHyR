"""Prior / calibration / value model / gold labelling for KGHyR.

Everything here is trained from scratch on the local MetaQA KB:
  * `gold_distance`  : backward BFS distance from gold answers (for labels only)
  * `FeatureExtractor`: edge features (LLM plan score, lexical match, rarity, selectivity, embedding)
  * `Calibrator`     : logistic regression over those features (the "小样本特征校准" module)
  * `ValueModel`     : logistic regression predicting whether a state can still reach an answer
"""
from __future__ import annotations

import math
import random
from collections import defaultdict, deque

import numpy as np

from .kg import Graph

# --------------------------------------------------------------------------------------
# lexical templates: cheap, transparent knowledge about what each relation means
# --------------------------------------------------------------------------------------
REL_KEYWORDS = {
    "directed_by": ["direct", "director", "directed", "filmmaker"],
    "written_by": ["write", "writer", "written", "screenplay", "script", "author"],
    "starred_actors": ["star", "actor", "actress", "cast", "starring", "act", "play", "appear"],
    "has_genre": ["genre", "kind", "type", "category"],
    "in_language": ["language", "spoken", "linguistic"],
    "release_year": ["year", "when", "release", "released", "date", "time"],
    "has_tags": ["tag", "about", "topic", "theme", "plot", "keyword", "describe"],
    "has_imdb_rating": ["rating", "rated", "score", "imdb"],
    "has_imdb_votes": ["vote", "votes", "popular", "popularity"],
}

STOP = set("a an the of in on at to for with and or is are was were be been do does did what which who whom "
           "whose when where how many much that this these those it its their his her by from as".split())


def tokenize(text: str) -> list[str]:
    out, cur = [], []
    for ch in text.lower():
        if ch.isalnum():
            cur.append(ch)
        else:
            if cur:
                out.append("".join(cur))
                cur = []
    if cur:
        out.append("".join(cur))
    return [w for w in out if w not in STOP]


def lexical_scores(question: str, rels: list[str]) -> dict[str, float]:
    """Soft keyword match between the question and each relation name."""
    toks = set(tokenize(question))
    stems = set()
    for w in toks:
        stems.add(w)
        for suf in ("ing", "ed", "es", "s", "er", "ors", "ors"):
            if len(w) > 4 and w.endswith(suf):
                stems.add(w[: -len(suf)])
    scores = {}
    for r in rels:
        kws = REL_KEYWORDS.get(r, [r])
        hit = sum(1 for k in kws if any(k == s or (len(k) > 3 and (k in s or s in k)) for s in stems))
        scores[r] = hit / (len(kws) ** 0.5 + 1.0)
    mx = max(scores.values()) if scores else 0.0
    if mx <= 0:
        return {r: 0.0 for r in rels}
    return {r: v / mx for r, v in scores.items()}


# --------------------------------------------------------------------------------------
# gold distance
# --------------------------------------------------------------------------------------
class GoldOracle:
    """Backward BFS from answer entities: dist_ans[e] = hops from e to the closest answer."""

    def __init__(self, g: Graph):
        self.g = g
        self._cache: dict[tuple, dict[str, int]] = {}

    def distances(self, answers: list[str], max_hops: int) -> dict[str, int]:
        key = (tuple(sorted(answers)), max_hops)
        if key in self._cache:
            return self._cache[key]
        dist: dict[str, int] = {a: 0 for a in answers}
        frontier = list(answers)
        for d in range(1, max_hops + 1):
            nxt = []
            for e in frontier:
                for _dir, _r, nb in self.g.neighbours(e):
                    if nb not in dist:
                        dist[nb] = d
                        nxt.append(nb)
            frontier = nxt
            if not frontier:
                break
        self._cache[key] = dist
        return dist


# --------------------------------------------------------------------------------------
# features + calibrator
# --------------------------------------------------------------------------------------
class FeatureExtractor:
    """Turns (state, edge) into a small interpretable feature vector.

    x = [pos_match, plan_member, p_lex, rarity, sel_neg, inv, emb]
      pos_match   : 1 if the edge relation equals the plan relation for THIS hop (order alignment)
      plan_member : 1 if the LLM plan contains this relation type at all
      p_lex       : keyword match between question words and the relation name
      rarity      : -log P(relation), rare relations are more informative
      sel_neg     : -log(1+degree(target)), hubs are rarely the answer
      inv         : 1 for reverse (incoming) edges
      emb         : TransE plausibility of the triple in [0, 1]
    """

    def __init__(self, g: Graph, plan_scores: dict[str, float] | None = None, lex: dict[str, float] | None = None,
                 emb: "object | None" = None, max_deg: float | None = None,
                 plan_members: set[str] | None = None, plan_list: list[str] | None = None):
        self.g = g
        self.plan = plan_scores or {}
        self.lex = lex or {}
        self.emb = emb
        self.max_deg = max_deg or max(1.0, math.log(1 + max(g.ent_degree.values())))
        self.rel_total = max(1, g.triples)
        self.members = plan_members if plan_members is not None else set(self.plan)
        self.plan_list = list(plan_list) if plan_list is not None else list(self.plan)

    def features(self, cur: str, direction: str, rel: str, nxt: str, depth: int = 0) -> np.ndarray:
        pos = 1.0 if depth < len(self.plan_list) and rel == self.plan_list[depth] else 0.0
        member = 1.0 if rel in self.members else 0.0
        p_lex = self.lex.get(rel, 0.0)
        rarity = -math.log(max(self.g.rel_count.get(rel, 1), 1) / self.rel_total)
        sel = math.log(1 + self.g.degree(nxt)) / self.max_deg
        direc = 1.0 if direction == "inv" else 0.0
        s_emb = self.emb.score(cur, rel, nxt) if self.emb is not None else 0.0
        return np.array([pos, member, p_lex, rarity, -sel, direc, s_emb], dtype=np.float64)

    def features_batch(self, cur: str, edges: list[tuple[str, str, str]], depth: int = 0) -> np.ndarray:
        """Vectorised version of `features` for all edges of one node (one numpy build, one matmul)."""
        n = len(edges)
        want = self.plan_list[depth] if depth < len(self.plan_list) else None
        X = np.empty((n, 7), dtype=np.float64)
        for i, (direction, rel, nxt) in enumerate(edges):
            X[i, 0] = 1.0 if (want is not None and rel == want) else 0.0
            X[i, 1] = 1.0 if rel in self.members else 0.0
            X[i, 2] = self.lex.get(rel, 0.0)
            X[i, 3] = -math.log(max(self.g.rel_count.get(rel, 1), 1) / self.rel_total)
            X[i, 4] = -math.log(1 + self.g.degree(nxt)) / self.max_deg
            X[i, 5] = 1.0 if direction == "inv" else 0.0
            X[i, 6] = self.emb.score(cur, rel, nxt) if self.emb is not None else 0.0
        return X


FEAT_NAMES = ["pos_match", "plan_member", "p_lex", "rarity", "sel_neg", "inv", "emb"]


class LogisticModel:
    """Plain L2-regularised logistic regression fitted with Newton / IRLS on numpy."""

    def __init__(self):
        self.w: np.ndarray | None = None
        self.mu: np.ndarray | None = None
        self.sd: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray, l2: float = 1e-2, iters: int = 25) -> "LogisticModel":
        self.mu = X.mean(0)
        self.sd = X.std(0) + 1e-6
        Xs = np.hstack([(X - self.mu) / self.sd, np.ones((len(X), 1))])
        w = np.zeros(Xs.shape[1])
        for _ in range(iters):
            z = Xs @ w
            p = 1.0 / (1.0 + np.exp(-z))
            W = np.clip(p * (1 - p), 1e-6, None)
            g = Xs.T @ (p - y) + l2 * np.r_[w[:-1], 0.0]
            H = (Xs * W[:, None]).T @ Xs + l2 * np.eye(Xs.shape[1])
            H[-1, -1] -= l2
            step = np.linalg.solve(H + 1e-8 * np.eye(H.shape[0]), g)
            w -= step
            if np.abs(step).max() < 1e-6:
                break
        self.w = w
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        Xs = np.hstack([(X - self.mu) / self.sd, np.ones((len(X), 1))])
        return 1.0 / (1.0 + np.exp(-(Xs @ self.w)))


class Calibrator:
    """Small-sample feature calibration (the interface between LLM prior and search)."""

    def __init__(self, model: LogisticModel | None = None):
        self.model = model

    def fit(self, X: np.ndarray, y: np.ndarray) -> "Calibrator":
        self.model = LogisticModel().fit(X, y)
        return self

    def __call__(self, x: np.ndarray) -> float:
        return float(self.model.predict(x[None, :])[0])

    def save(self, path: str) -> None:
        np.savez(path, w=self.model.w, mu=self.model.mu, sd=self.model.sd)

    @staticmethod
    def load(path: str) -> "Calibrator":
        d = np.load(path)
        m = LogisticModel()
        m.w, m.mu, m.sd = d["w"], d["mu"], d["sd"]
        return Calibrator(m)

    # ------- uncalibrated reference (for ECE comparison) -------
    @staticmethod
    def raw_prior(x: np.ndarray) -> float:
        """Uncalibrated mapping of the LLM plan score: no fitted features, only the raw score."""
        return 0.85 if (x[0] > 0.5 or x[1] > 0.5) else 0.05


def ece(pred: np.ndarray, label: np.ndarray, bins: int = 10) -> float:
    """Expected calibration error of a set of confidence scores."""
    pred = np.asarray(pred, dtype=np.float64)
    label = np.asarray(label, dtype=np.float64)
    if len(pred) == 0:
        return 0.0
    edges = np.linspace(0.0, 1.0, bins + 1)
    tot = 0.0
    for i in range(bins):
        m = (pred > edges[i]) & (pred <= edges[i + 1]) if i else (pred >= edges[i]) & (pred <= edges[i + 1])
        if m.sum() == 0:
            continue
        tot += m.mean() * abs(pred[m].mean() - label[m].mean())
    return float(tot)


# --------------------------------------------------------------------------------------
# value model
# --------------------------------------------------------------------------------------
STATE_FEATS = ["depth", "prior_mean", "prior_max", "deg_neg", "rare_mean", "frontier_ratio"]


class ValueModel:
    def __init__(self, model: LogisticModel | None = None):
        self.model = model

    def features(self, depth: int, hop_budget: int, prior_mean: float, prior_max: float,
                 deg: int, rare_mean: float, frontier: int, max_deg: float) -> np.ndarray:
        return np.array([
            depth / max(1, hop_budget),
            prior_mean,
            prior_max,
            -math.log(1 + deg) / max_deg,
            rare_mean,
            min(1.0, frontier / 200.0),
        ])

    def fit(self, X, y):
        self.model = LogisticModel().fit(X, y)
        return self

    def __call__(self, x) -> float:
        return float(self.model.predict(x[None, :])[0])

    def save(self, path):
        np.savez(path, w=self.model.w, mu=self.model.mu, sd=self.model.sd)

    @staticmethod
    def load(path):
        d = np.load(path)
        m = LogisticModel()
        m.w, m.mu, m.sd = d["w"], d["mu"], d["sd"]
        return ValueModel(m)


# --------------------------------------------------------------------------------------
# answer-level reranker (replaces the score-threshold heuristic)
# --------------------------------------------------------------------------------------
RERANK_FEATS = ["align", "gap", "prior_z", "pmax_z", "deg_neg", "plan_match", "last_rel_match", "support_z"]


class AnswerReranker:
    """Logistic model over candidate answers, fitted on the dev split.

    Candidate scores are z-normalised **within one question's candidate set**, so engines with
    different score scales (a raw step prior, a calibrated probability, a beam sum) become
    comparable and one reranker can be shared by every method.
    """

    def __init__(self, model: LogisticModel | None = None):
        self.model = model

    @staticmethod
    def matrix(cands: dict, g: Graph, plan_list: list[str], max_deg: float, plan_hops: int = 0,
               limit: int = 25) -> tuple[list[str], np.ndarray]:
        """Build the (normalised) feature matrix of one question's candidate answers."""
        ents = sorted(cands, key=lambda e: -cands[e][2])[:limit]
        if not ents:
            return [], np.zeros((0, len(RERANK_FEATS)))
        means = np.array([cands[e][2] for e in ents], dtype=np.float64)
        pmax = np.array([cands[e][3] for e in ents], dtype=np.float64)
        sup = np.array([cands[e][4] for e in ents], dtype=np.float64)
        mz = means                      # absolute log-probability, comparable across engines
        pz = pmax
        sz = np.log1p(sup)
        ph = plan_hops if plan_hops else len(plan_list)
        members = set(plan_list)
        X = np.zeros((len(ents), len(RERANK_FEATS)))
        for i, e in enumerate(ents):
            steps, depth = cands[e][0], cands[e][1]
            rels = [s[1] for s in steps]
            X[i, 0] = 1.0 if (ph and depth == ph) else 0.0
            X[i, 1] = max(-1.0, min(1.0, (depth - ph) / 3.0)) if ph else 0.0
            X[i, 2] = mz[i]
            X[i, 3] = pz[i]
            X[i, 4] = -math.log(1 + g.degree(e)) / max_deg
            X[i, 5] = sum(1 for r in rels if r in members) / max(1, len(rels))
            X[i, 6] = 1.0 if (plan_list and rels and rels[-1] == plan_list[-1]) else 0.0
            X[i, 7] = sz[i]
        return ents, X

    def fit(self, X, y):
        self.model = LogisticModel().fit(X, y)
        return self

    def predict(self, X):
        return self.model.predict(X)

    def save(self, path):
        np.savez(path, w=self.model.w, mu=self.model.mu, sd=self.model.sd)

    @staticmethod
    def load(path):
        d = np.load(path)
        m = LogisticModel()
        m.w, m.mu, m.sd = d["w"], d["mu"], d["sd"]
        return AnswerReranker(m)


def _z(a: np.ndarray) -> np.ndarray:
    if len(a) == 0:
        return a
    return (a - a.mean()) / (a.std() + 1e-6)

    def fit(self, X, y):
        self.model = LogisticModel().fit(X, y)
        return self

    def predict(self, X):
        return self.model.predict(X)

    def save(self, path):
        np.savez(path, w=self.model.w, mu=self.model.mu, sd=self.model.sd)

    @staticmethod
    def load(path):
        d = np.load(path)
        m = LogisticModel()
        m.w, m.mu, m.sd = d["w"], d["mu"], d["sd"]
        return AnswerReranker(m)


# --------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------
def plan_scores_from_relations(relations: list[str], weight_decay: float = 0.5, floor: float = 0.02) -> dict[str, float]:
    """Turn an ordered relation list returned by the LLM into a normalised score map."""
    scores: dict[str, float] = defaultdict(float)
    for i, r in enumerate(relations):
        scores[r] = max(scores[r], weight_decay ** i)
    if not scores:
        return {}
    s = sum(scores.values())
    return {r: max(floor, v / s) for r, v in scores.items()}


def sample_negatives(rng: random.Random, g: Graph, n: int) -> list[str]:
    ents = list(g.ent_degree)[: 20000]
    return [rng.choice(ents) for _ in range(n)]

