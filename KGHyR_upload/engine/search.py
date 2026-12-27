"""Path search engines: A*, MCTS/PUCT, the dual engine with shared memory, and GA-Path.

A *state* is a partial path (list of (direction, relation, entity) steps) starting at the topic
entity.  An *expansion* is the evaluation of one candidate edge (entity, relation, next entity),
which is what the budget B counts, so numbers are comparable across engines.
"""
from __future__ import annotations

import hashlib
import heapq
import math
import random
from dataclasses import dataclass, field

import numpy as np

from .kg import Graph
from .models import Calibrator, FeatureExtractor, ValueModel


@dataclass
class Params:
    lam: float = 1.1          # weight of the value-model heuristic in A*
    c_puct: float = 1.4       # exploration constant of MCTS
    prior_mix: float = 0.85   # weight of the (calibrated) prior vs uniform when expanding
    prune: float = 0.05       # edges below this prior are pruned
    budget: int = 200         # total expansions
    hop: int = 2              # hop budget (dataset specific)
    split: float = 0.5        # share of the budget given to A* in the dual engine
    use_calib: bool = True
    use_memory: bool = True
    use_value: bool = True
    max_edges: int = 150     # candidate cap per node (hub entities)
    use_plan: bool = True    # restrict each hop to the planned relation types
    slack: float = 0.45      # prior multiplier for off-plan edges (soft constraint, 1.0 = hard)
    beam_w: int = 6          # width of the plan-following beam (third engine, 0 = off)


@dataclass
class Node:
    steps: tuple            # ((dir, rel, ent), ...)
    ent: str
    depth: int
    cost: float             # sum of -log prior
    prior_mean: float
    prior_max: float
    rare_mean: float
    parent: "Node | None" = None
    children: list = field(default_factory=list)
    N: int = 0
    W: float = 0.0
    expanded: bool = False

    @property
    def Q(self) -> float:
        return self.W / self.N if self.N else 0.0


class Engine:
    """Common plumbing: prior evaluation, expansion counting, memory, answer collection."""

    def __init__(self, g: Graph, fx: FeatureExtractor, calib: Calibrator | None, value: ValueModel | None,
                 params: Params, answers: list[str] | None = None, use_plan_only: bool = False):
        self.g = g
        self.fx = fx
        self.calib = calib
        self.value = value
        self.p = params
        self.answers = set(answers or [])
        self.expansions = 0
        self.prior_cache: dict[tuple[str, str, str], float] = {}
        self.dead_ends: set[tuple[str, int]] = set()
        self.best: dict[str, float] = {}
        self.best_path: dict[str, tuple] = {}
        self.support: dict[str, int] = {}
        self.node_info: dict[str, tuple] = {}   # entity -> (depth, cost, prior_max)
        self.on_priorp = use_plan_only
        self.max_deg = max(1.0, math.log(1 + max(g.ent_degree.values())))

    # ---------- prior ----------
    def edge_prior(self, cur: str, direction: str, rel: str, nxt: str) -> float:
        key = (cur, rel, nxt)
        if self.p.use_memory and key in self.prior_cache:
            return self.prior_cache[key]
        x = self.fx.features(cur, direction, rel, nxt, depth)
        p = self._predict(x[None, :])[0]
        if self.p.use_memory:
            self.prior_cache[key] = p
        return p

    def _predict(self, X) -> np.ndarray:
        if self.p.use_calib and self.calib is not None:
            p = self.calib.model.predict(X)
        else:
            p = np.array([Calibrator.raw_prior(x) for x in X])
        return np.clip(p, 1e-4, 1 - 1e-4)

    def allowed_rels(self) -> set[str]:
        """Relations the plan permits when the exact hop relation is unavailable.

        = relations named by the LLM plan  ∪  relations that match question keywords.
        """
        allow = set(self.fx.members)
        for r, v in getattr(self.fx, "lex", {}).items():
            if v > 0:
                allow.add(r)
        return allow

    def plan_weight(self, rel: str, depth: int) -> float:
        """Soft weight of an edge under the LLM plan (1.0 = exactly the planned relation for this hop)."""
        if not (self.p.use_plan and self.fx.plan_list):
            return 1.0
        want = self.fx.plan_list[depth] if depth < len(self.fx.plan_list) else None
        if want and rel == want:
            return 1.0
        if rel in self.fx.members:
            return self.p.slack + (1.0 - self.p.slack) * 0.6
        if self.fx.lex.get(rel, 0.0) > 0.0:
            return self.p.slack + (1.0 - self.p.slack) * 0.4
        return self.p.slack

    def candidate_edges(self, ent: str, depth: int = 0) -> list[tuple[str, str, str]]:
        """Edges of `ent`, planned/lexical ones first; hub entities are capped in a stable order."""
        edges = [(d, r, n) for d, r, n in self.g.neighbours(ent) if n != ent]
        cap = self.p.max_edges
        if len(edges) <= cap:
            return edges
        hot = [e for e in edges if e[1] in self.fx.members or self.fx.lex.get(e[1], 0) > 0]
        hot_set = set(hot)
        rest = [e for e in edges if e not in hot_set]
        rest.sort(key=lambda e: hashlib.md5(e[2].encode("utf-8")).hexdigest())
        return (hot + rest)[:cap]

    def expand_edges(self, node: Node) -> list[tuple[float, tuple, str]]:
        """Score every candidate edge of `node`; returns (prior, step, next_entity) sorted desc.

        The plan acts as a soft weight on the calibrated prior (see `plan_weight`), never as a hard
        filter: a wrong relation plan re-orders the frontier instead of making the gold path
        unreachable.
        """
        cand = self.candidate_edges(node.ent, node.depth)
        if not cand:
            return []
        X = self.fx.features_batch(node.ent, cand, node.depth)
        ps = self._predict(X)
        if self.p.use_plan and self.fx.plan_list:
            w = np.array([self.plan_weight(c[1], node.depth) for c in cand])
            ps = np.clip(ps * w, 1e-4, 1 - 1e-4)
        self.expansions += 1   # budget counts expanded nodes, not scored edges
        out = []
        for (direction, rel, nxt), p in zip(cand, ps):
            p = float(p)
            if self.p.use_memory:
                self.prior_cache[(node.ent, rel, nxt)] = p
            out.append((p, (direction, rel, nxt), nxt))
        out.sort(key=lambda x: -x[0])
        return out

    def value_of(self, node: Node) -> float:
        if not self.p.use_value or self.value is None:
            return 0.0
        x = self.value.features(node.depth, self.p.hop, node.prior_mean, node.prior_max,
                                self.g.degree(node.ent), node.rare_mean, 0, self.max_deg)
        return self.value(x)

    # ---------- answers ----------
    def offer(self, node: Node) -> None:
        """Register a reached entity as a candidate answer (any depth >= 1)."""
        if node.depth == 0 or node.ent in self.answers:
            return
        score = -node.cost / node.depth
        prev = self.node_info.get(node.ent)
        self.support[node.ent] = self.support.get(node.ent, 0) + 1
        if prev is None or score > prev[1]:
            self.node_info[node.ent] = (node.depth, score, max(node.prior_max, 0.0))
        if node.ent not in self.best or score > self.best[node.ent]:
            self.best[node.ent] = score
            self.best_path[node.ent] = node.steps

    def inject_frontier(self, frontier: list[tuple[str, float, tuple]]) -> list[Node]:
        """frontier migration: rebuild nodes seeded by another engine."""
        seeds = []
        for ent, cost, steps in frontier:
            seeds.append(Node(steps=steps, ent=ent, depth=len(steps), cost=cost,
                              prior_mean=-cost / max(1, len(steps)), prior_max=0.0, rare_mean=0.0))
        return seeds


class AStar(Engine):
    def run(self, topic: str, budget: int, seeds: list[Node] | None = None) -> dict:
        start = Node(steps=(), ent=topic, depth=0, cost=0.0, prior_mean=0.0, prior_max=0.0, rare_mean=0.0)
        heap = [(0.0, id(start), start)]
        best_cost: dict[tuple, float] = {}
        spent = 0
        while heap and spent < budget:
            f, _, node = heapq.heappop(heap)
            self.offer(node)          # any reached entity is a candidate answer, at any depth
            if node.depth >= self.p.hop:
                continue
            key = (node.ent, node.depth)
            if key in self.dead_ends and self.p.use_memory:
                continue
            edges = self.expand_edges(node)
            spent = self.expansions
            pruned = [(p, st, ne) for p, st, ne in edges if p >= self.p.prune or st == edges[0][1]]
            if not pruned:
                self.dead_ends.add(key)
                continue
            any_added = False
            for p, st, nxt in pruned:
                cost = node.cost - math.log(p)
                depth = node.depth + 1
                child = Node(steps=node.steps + (st,), ent=nxt, depth=depth, cost=cost,
                             prior_mean=-cost / depth, prior_max=max(node.prior_max, p),
                             rare_mean=(node.rare_mean * node.depth + p) / depth, parent=node)
                h = self.p.lam * (1.0 - self.value_of(child)) * max(1, self.p.hop - depth + 1)
                f_child = cost + h
                self.offer(child)
                if depth < self.p.hop:
                    if best_cost.get((nxt, depth), 1e18) <= cost:
                        continue
                    best_cost[(nxt, depth)] = cost
                    heapq.heappush(heap, (f_child, id(child), child))
                any_added = True
            if not any_added and self.p.use_memory:
                self.dead_ends.add(key)
        return {"answers": self.best, "expansions": self.expansions}


class MCTS(Engine):
    def run(self, topic: str, budget: int, seeds: list[Node] | None = None) -> dict:
        root = Node(steps=(), ent=topic, depth=0, cost=0.0, prior_mean=0.0, prior_max=0.0, rare_mean=0.0)
        self._children: dict[int, list] = {}
        self._edges: dict[int, dict] = {}
        self._fallback_prior = 1.0 / max(1, len(self.g.rels) * 2)
        while self.expansions < budget:
            # --- selection ---
            node, path = root, []
            while True:
                if node.depth >= self.p.hop:
                    break
                kids = self._children.get(id(node))
                if kids is None:
                    scored = self.expand_edges(node)
                    if not scored:
                        break
                    p_list = [p for p, _, _ in scored]
                    tot = sum(p_list) or 1.0
                    kids = []
                    for p, st, nxt in scored[: max(3, min(8, len(scored)))]:
                        if p < self.p.prune and len(kids) > 0:
                            continue
                        child = Node(steps=node.steps + (st,), ent=nxt, depth=node.depth + 1,
                                     cost=node.cost - math.log(p), prior_mean=0.0, prior_max=0.0, rare_mean=0.0,
                                     parent=node)
                        child.prior_mean = -child.cost / child.depth
                        child.prior_max = max(node.prior_max, p)
                        kids.append((p / tot, child))
                        self.offer(child)
                    self._children[id(node)] = kids
                    if not kids:
                        break
                # PUCT
                tot_n = sum(c[1].N for c in kids) + 1
                best, best_u = None, -1e9
                for p, child in kids:
                    mix = self.p.prior_mix * p + (1 - self.p.prior_mix) * self._fallback_prior
                    q = child.Q if child.N else self.value_of(child)
                    u = q + self.p.c_puct * mix * math.sqrt(tot_n) / (1 + child.N)
                    if u > best_u:
                        best, best_u = (p, child), u
                if best is None:
                    break
                node = best[1]
                path.append(node)
                if self.expansions >= budget:
                    break
            # --- value / rollout ---
            before = self.expansions
            v = self.rollout_value(node)
            if self.expansions == before:      # a simulation on cached nodes still costs one unit
                self.expansions += 1
            for nd in path + [node]:
                nd.N += 1
                nd.W += v
        return {"answers": self.best, "expansions": self.expansions}

    def rollout_value(self, node: Node, max_steps: int = 6) -> float:
        """Greedy prior walk; terminal reward 1 when an answer is reached, else the value model."""
        cur, depth, cost = node, node.depth, node.cost
        while depth < self.p.hop:
            scored = self.expand_edges(cur)
            if not scored:
                break
            p, st, nxt = scored[0]
            cost -= math.log(p)
            depth += 1
            nxt_node = Node(steps=cur.steps + (st,), ent=nxt, depth=depth, cost=cost,
                            prior_mean=-cost / depth, prior_max=max(cur.prior_max, p), rare_mean=0.0)
            cur = nxt_node
            if depth == self.p.hop:
                self.offer(cur)
                if nxt in self.answers:
                    return 1.0
        base = self.value_of(node)
        return max(base, 0.5 if node.ent in self.answers else base)


class DualEngine(Engine):
    """A*, MCTS and a plan-following beam over one shared memory.

    A* owns the primary answer set, the plan beam supplies cheap wide coverage on the planned relation
    order, MCTS backfills when the answer set stays small; all three share dead ends and prior caches.
    """

    def _plan_beam(self, topic: str, width: int, depth_max: int) -> int:
        """Greedy beam following the planned relation order; returns the number of expanded nodes."""
        start = self.expansions
        beams = [((), topic, 0.0)]
        for depth in range(1, depth_max + 1):
            nxt = []
            for steps, ent, cost in beams:
                for p, st, nb in self.expand_edges(Node(steps=steps, ent=ent, depth=depth - 1,
                                                         cost=cost, prior_mean=-cost / max(1, depth - 1),
                                                         prior_max=0.0, rare_mean=0.0)):
                    c = cost - math.log(p)
                    child = Node(steps=steps + (st,), ent=nb, depth=depth, cost=c, prior_mean=-c / depth,
                                 prior_max=max(0.0, p), rare_mean=0.0)
                    nxt.append((child, c))
            if not nxt:
                break
            nxt.sort(key=lambda x: -x[1] * -1)      # lower cost first
            beams = [(nd.steps, nd.ent, c) for nd, c in nxt[:width]]
            for nd, _c in nxt[: width * 2]:
                self.offer(nd)
        return self.expansions - start

    def run(self, topic: str) -> dict:
        total = self.p.budget
        beam_cost = 0
        if self.p.use_plan and self.p.beam_w > 0:
            beam_cost = self._plan_beam(topic, self.p.beam_w, min(self.p.hop, 3))
        a_share = int((total - beam_cost) * self.p.split)
        m_share = max(30, total - beam_cost - a_share)
        a = AStar(self.g, self.fx, self.calib, self.value, self.p, self.answers)
        m = MCTS(self.g, self.fx, self.calib, self.value, self.p, self.answers)
        # share the memory objects so all engines see dead ends, cached priors and candidate answers
        a.prior_cache = m.prior_cache = self.prior_cache
        a.dead_ends = m.dead_ends = self.dead_ends
        a.support = m.support = self.support
        a.node_info = m.node_info = self.node_info
        # answers are kept separate: A* is the primary source, MCTS a complement
        a.best, a.best_path = {}, {}
        m.best, m.best_path = {}, {}
        a.expansions = 0
        r1 = a.run(topic, a_share)
        for e, s in a.best.items():
            self.best[e] = s
            self.best_path[e] = a.best_path.get(e, ())
        frontiers = [(e, -s * 1.0, a.best_path.get(e, ())) for e, s in sorted(a.best.items(), key=lambda x: -x[1])[:8]]
        seeds = m.inject_frontier(frontiers) if self.p.use_memory else None
        m.run(topic, m_share, seeds=seeds)
        # fusion: A* terminals keep their score, MCTS terminals join the same pool with a small discount
        # (scores share the same calibrated scale), and the answer reranker decides.
        for e, s in sorted(m.best.items(), key=lambda x: -x[1])[:10]:
            if e in self.best:
                continue
            self.best[e] = s - 0.05
            self.best_path[e] = m.best_path.get(e, ())
        # frontier migration: MCTS nodes give A* a second pass when budget remains
        leftover = total - (beam_cost + a.expansions + m.expansions)
        if leftover > 20:
            extra = AStar(self.g, self.fx, self.calib, self.value, self.p, self.answers)
            extra.prior_cache, extra.dead_ends = self.prior_cache, self.dead_ends
            extra.support, extra.node_info = self.support, self.node_info
            extra.best, extra.best_path = {}, {}
            extra.expansions = 0
            extra.run(topic, leftover)
            for e, s in extra.best.items():
                if e not in self.best or s > self.best[e]:
                    self.best[e] = s
                    self.best_path[e] = extra.best_path.get(e, ())
            self.expansions = beam_cost + a.expansions + m.expansions + extra.expansions
        else:
            self.expansions = beam_cost + a.expansions + m.expansions
        return {"answers": self.best, "expansions": self.expansions}


# --------------------------------------------------------------------------------------
# GA-Path: online recombination of candidate answer paths
# --------------------------------------------------------------------------------------
def ga_path(cands: list[tuple[str, tuple]], scores: dict[str, float], rng: random.Random,
            gens: int = 6, pop: int = 12) -> dict[str, float]:
    """Recombine/crossover paths of top answers to re-score them (used for multi-answer F1)."""
    if len(cands) < 2:
        return dict(scores)

    def fitness(steps: tuple) -> float:
        if not steps:
            return 0.0
        return sum(scores.get(s[2], 0.0) for s in steps) / len(steps)

    population = [list(steps) for _, steps in cands[:pop]]
    while len(population) < pop:
        population.append(list(rng.choice(cands)[1]))
    out = dict(scores)
    for _ in range(gens):
        scored = sorted(population, key=lambda p: -fitness(tuple(p)))
        elite = scored[: max(2, pop // 3)]
        children = []
        while len(children) < pop - len(elite):
            a, b = rng.sample(elite, 2) if len(elite) >= 2 else (elite[0], elite[0])
            # crossover at a shared entity
            shared = [i for i, s in enumerate(a) if any(t[2] == s[2] for t in b)]
            if shared:
                i = rng.choice(shared)
                j = next(k for k, t in enumerate(b) if t[2] == a[i][2])
                child = a[: i + 1] + b[j + 1 :]
            else:
                child = list(a)
            if rng.random() < 0.3 and child:  # mutation: drop one step
                child.pop(rng.randrange(len(child)))
            if child:
                children.append(child)
        population = [list(p) for p in elite] + children
        for p in population:
            last = p[-1][2]
            out.setdefault(last, fitness(tuple(p)))
    return out






