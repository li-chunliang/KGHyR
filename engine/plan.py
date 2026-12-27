"""Question -> reasoning plan (hop count + ordered relation types) using the local LLM.

The plan is the only place where the LLM is called during inference, which keeps the per-question
cost at one call; the calibrated prior and the search engines only reuse the cached distribution.
"""
from __future__ import annotations

import json
import random
import re

from .llm import LLMClient, stable_key

REL_DOC = {
    "directed_by": "film -> its director",
    "written_by": "film -> its writer",
    "starred_actors": "film -> an actor in it / actor -> a film they are in",
    "has_genre": "film -> genre",
    "in_language": "film -> language",
    "release_year": "film -> release year",
    "has_tags": "film -> plot tag",
    "has_imdb_rating": "film -> IMDb rating",
    "has_imdb_votes": "film -> IMDb vote count",
}

SYSTEM = ("You are a planner for multi-hop question answering over a movie knowledge graph. "
          "You reply with one compact JSON object and nothing else.")

# in-context examples: cover several 1-hop relation types plus 2-hop and a repeated-relation 3-hop,
# so the small model does not collapse onto a single favourite relation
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

TEMPLATE = """{shots}Question: {q}
Topic entity: {topic}

Relation types you may use:
{rels}

Reply with one JSON object only, like {{"hops": 2, "relations": ["starred_actors", "directed_by"]}}.
Relations must be listed in the order they are traversed, and repeated if a hop uses the same relation twice."""


def build_prompt(question: str, topic: str, rels: list[str], shots: bool = True) -> str:
    rel_txt = "\n".join(f"- {r}: {REL_DOC.get(r, r)}" for r in rels)
    return TEMPLATE.format(shots=SHOTS if shots else "", q=question.replace("[", "").replace("]", ""),
                           topic=topic, rels=rel_txt)


# v5: the small model tends to copy the last example, so the shots are re-ordered per call and the
# instruction states that the number of listed relations must equal "hops".
SHOTS_V5 = [
    """Question: what does [Grégoire Colin] appear in
Topic entity: Grégoire Colin
Answer: {"hops": 1, "relations": ["starred_actors"]}""",
    """Question: who directed the movies starred by [John Krasinski]
Topic entity: John Krasinski
Answer: {"hops": 2, "relations": ["starred_actors", "directed_by"]}""",
    """Question: the films that share directors with the film [Catch Me If You Can] were in which languages
Topic entity: Catch Me If You Can
Answer: {"hops": 3, "relations": ["directed_by", "directed_by", "in_language"]}""",
    """Question: what genres are the films written by the writer of [Heat] in
Topic entity: Heat
Answer: {"hops": 3, "relations": ["written_by", "written_by", "has_genre"]}""",
]

TEMPLATE_V5 = """Count the relation steps needed, then name one relation type per step.

{shots}
Question: {q}
Topic entity: {topic}

Relation types:
{rels}

Rules:
1. "hops" is the number of relation steps between the topic entity and the answer.
2. "relations" must contain exactly "hops" items, in traversal order; repeat an item when one hop uses the same relation twice.
3. Do not copy an example; read this question only.
Reply with one JSON object only."""


def build_prompt_v5(question: str, topic: str, rels: list[str], n_shots: int = 3, seed: int = 0) -> str:
    rel_txt = "\n".join(f"- {r}: {REL_DOC.get(r, r)}" for r in rels)
    pool = SHOTS_V5[:]
    rnd = random.Random(seed)
    rnd.shuffle(pool)
    shots = "Examples:\n\n" + "\n\n".join(pool[:n_shots]) + "\n"
    return TEMPLATE_V5.format(shots=shots, q=question.replace("[", "").replace("]", ""),
                              topic=topic, rels=rel_txt)


def parse_plan(text: str, rels: list[str], max_hop: int = 3) -> dict:
    m = re.search(r"\{.*?\}", text, re.S)
    plan = {"hops": None, "relations": [], "raw": text}
    if m:
        try:
            obj = json.loads(m.group(0))
            hops = obj.get("hops")
            if isinstance(hops, (int, float)) and 1 <= int(hops) <= max_hop:
                plan["hops"] = int(hops)
            rs = obj.get("relations") or []
            if isinstance(rs, str):
                rs = [rs]
            plan["relations"] = [r for r in rs if isinstance(r, str) and r in rels]
        except json.JSONDecodeError:
            pass
    if not plan["relations"]:
        found = [(text.find(r), r) for r in rels if r in text]
        plan["relations"] = [r for _, r in sorted(found)]
    return plan


def get_plan(client: LLMClient | None, question: str, topic: str, rels: list[str],
             max_hop: int = 3, version: str = "v5") -> dict:
    if client is None:
        return {"hops": None, "relations": [], "raw": "", "llm": False}
    key = f"plan{version}:" + stable_key(question, topic, ",".join(rels))
    if version == "v5":
        text = client.chat(SYSTEM, build_prompt_v5(question, topic, rels, n_shots=3, seed=len(question)),
                           key=key)
    else:
        text = client.chat(SYSTEM, build_prompt(question, topic, rels, shots=(version in ("v2", "v3", "v4"))),
                           key=key)
    plan = parse_plan(text, rels, max_hop)
    plan["llm"] = True
    # the plan is only usable if hops and the relation list agree
    if plan["relations"] and plan["hops"] != len(plan["relations"]):
        plan["hops"] = len(plan["relations"])
    plan["version"] = version
    return plan

