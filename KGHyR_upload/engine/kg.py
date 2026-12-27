"""Knowledge graph container for KGHyR experiments (MetaQA movie KB)."""
from __future__ import annotations

import os
from collections import defaultdict
from dataclasses import dataclass, field


@dataclass
class Graph:
    rels: list[str] = field(default_factory=list)
    out_edges: dict[str, list[tuple[str, str]]] = field(default_factory=lambda: defaultdict(list))
    in_edges: dict[str, list[tuple[str, str]]] = field(default_factory=lambda: defaultdict(list))
    rel_count: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    ent_degree: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    triples: int = 0

    # ---------- construction ----------
    @classmethod
    def load(cls, kb_path: str) -> "Graph":
        g = cls()
        rels = set()
        with open(kb_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.rstrip("\n")
                if not line or line.count("|") != 2:
                    continue
                s, r, o = line.split("|")
                g.out_edges[s].append((r, o))
                g.in_edges[o].append((r, s))
                g.rel_count[r] += 1
                g.ent_degree[s] += 1
                g.ent_degree[o] += 1
                rels.add(r)
                g.triples += 1
        g.rels = sorted(rels)
        return g

    # ---------- queries ----------
    def neighbours(self, ent: str) -> list[tuple[str, str, str]]:
        """Return (direction, relation, next_entity) triples; direction in {fwd, inv}."""
        res = [(("fwd", r, o)) for r, o in self.out_edges.get(ent, ())]
        res += [(("inv", r, s)) for r, s in self.in_edges.get(ent, ())]
        return res

    def degree(self, ent: str) -> int:
        return self.ent_degree.get(ent, 0)

    def stats(self) -> dict:
        ents = set(self.out_edges) | set(self.in_edges)
        return {
            "triples": self.triples,
            "entities": len(ents),
            "relations": len(self.rels),
            "avg_degree": round(self.triples * 2 / max(1, len(ents)), 2),
            "relation_list": self.rels,
        }


def load_qa(path: str, limit: int | None = None, seed: int = 2026) -> list[dict]:
    """Read MetaQA vanilla qa file: '<question with [topic]>\t<ans1|ans2>'."""
    import random

    items = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line or "\t" not in line:
                continue
            q, ans = line.split("\t", 1)
            if "[" not in q or "]" not in q:
                continue
            topic = q[q.index("[") + 1 : q.index("]")]
            answers = [a for a in ans.split("|") if a]
            items.append({"question": q, "topic": topic, "answers": answers})
    if limit is not None and limit < len(items):
        rng = random.Random(seed)
        items = rng.sample(items, limit)
    return items


if __name__ == "__main__":
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    g = Graph.load(os.path.join(root, "data", "metaqa", "kb.txt"))
    print(g.stats())
