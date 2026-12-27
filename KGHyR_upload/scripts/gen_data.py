"""生成可复现的演示知识图谱与问答集（KV-Mem/MetaQA 风格的小型电影域 KG）。

产出（全部落在 data/ 下）：
  kg.tsv          头实体 \t 关系 \t 尾实体
  passages.jsonl  每个实体一段自然语言描述，供检索增强与接地校验使用
  questions.jsonl 带标准答案的问题，split 字段区分 dev / test
  lexicon.json    实体类型、关系清单、幻觉候选名（用于模拟 LLM 直接生成的错误答案）

用法： python scripts/gen_data.py
"""
from __future__ import annotations

import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

SEED = 20260110

FILMS = [
    "雾港", "白塔之上", "长夜书", "山南水北", "春潮", "铁西往事", "海雾", "青瓦",
    "第七个夏天", "信号", "锦江旧事", "风声里", "冬日漫游", "灯塔看守人", "落雪有声",
    "南风过境", "空白磁带", "少年与海", "灰烬之年", "大雾之外", "河岸", "无声焰火",
    "一日三秋", "晚来天欲雪",
]
PEOPLE = [
    "陈知远", "林清和", "苏牧", "何砚", "江晓白", "陆迟", "温言", "沈砚秋", "顾南亭",
    "白露", "许清舟", "秦朗", "叶青禾", "宋亦然", "崔明", "唐礼", "罗雪", "邵钧",
]
UNIVERSITIES = [
    "北京电影学院", "中央戏剧学院", "上海戏剧学院", "中国传媒大学",
    "华南农业大学", "中山大学", "广州美术学院", "暨南大学",
]
CITIES = ["广州", "深圳", "北京", "上海", "杭州", "成都", "西安", "厦门"]
GENRES = ["剧情", "悬疑", "科幻", "喜剧", "爱情"]
COMPANIES = ["星野影业", "长河影业", "南岭传媒", "白塔影业"]
YEARS = list(range(2006, 2024))

# 模拟"大模型直接生成"时容易冒出的、图谱中并不存在的名字（用于演示幻觉定位）
HALLUCINATION_POOL = ["周怀安", "郑澜", "冯知夏", "祁云生", "温子昂", "商砚", "程一鸣", "黎未晚"]


def build(rng: random.Random):
    triples: list[tuple[str, str, str]] = []
    film_attr: dict[str, dict] = {}
    directors = PEOPLE[:8]
    actors = PEOPLE[6:]

    for i, film in enumerate(FILMS):
        director = directors[i % len(directors)]
        cast = rng.sample(actors, rng.choice([1, 2, 3]))
        genre = GENRES[i % len(GENRES)]
        year = YEARS[i % len(YEARS)]
        company = COMPANIES[i % len(COMPANIES)]
        writer = PEOPLE[(i + 3) % len(PEOPLE)]
        film_attr[film] = dict(director=director, cast=cast, genre=genre, year=year,
                               company=company, writer=writer)
        triples.append((film, "导演", director))
        for a in cast:
            triples.append((film, "主演", a))
        triples.append((film, "类型", genre))
        triples.append((film, "上映年份", str(year)))
        triples.append((film, "出品公司", company))
        triples.append((film, "编剧", writer))

    person_attr: dict[str, dict] = {}
    for i, p in enumerate(PEOPLE):
        uni = UNIVERSITIES[i % len(UNIVERSITIES)]
        city = CITIES[(i * 3) % len(CITIES)]
        person_attr[p] = dict(university=uni, city=city)
        triples.append((p, "毕业院校", uni))
        triples.append((p, "出生地", city))

    # 配偶关系：在同城人物之间两两配对，保证 3 跳问题有解
    by_city: dict[str, list[str]] = {}
    for p, a in person_attr.items():
        by_city.setdefault(a["city"], []).append(p)
    paired = set()
    for city, group in by_city.items():
        for j in range(0, len(group) - 1, 2):
            x, y = group[j], group[j + 1]
            triples.append((x, "配偶", y))
            triples.append((y, "配偶", x))
            paired.update([x, y])

    return triples, film_attr, person_attr, paired


def make_passages(film_attr, person_attr, paired):
    rows = []
    for film, a in film_attr.items():
        rows.append({
            "id": f"film:{film}",
            "text": (f"《{film}》是一部{a['genre']}电影，{a['year']}年上映，由{a['company']}出品，"
                     f"{a['director']}执导，{'、'.join(a['cast'])}主演，编剧为{a['writer']}。"),
        })
    for p, a in person_attr.items():
        extra = ""
        rows.append({
            "id": f"person:{p}",
            "text": (f"{p}，电影从业者，毕业于{a['university']}，出生于{a['city']}。{extra}"),
        })
    return rows


def make_questions(rng, film_attr, person_attr, paired):
    qs = []

    def add(q, answers, hops, qtype, split):
        answers = sorted(set(answers))
        if not answers:
            return
        qs.append({"qid": f"q{len(qs) + 1:03d}", "question": q, "answers": answers,
                   "hops": hops, "type": qtype, "split": split})

    films = list(film_attr)
    # 1 跳：电影 -> 导演 / 类型
    for i, f in enumerate(films):
        split = "dev" if i % 4 == 0 else "test"
        add(f"《{f}》的导演是谁？", [film_attr[f]["director"]], 1, "单实体多跳", split)
        add(f"《{f}》属于什么类型？", [film_attr[f]["genre"]], 1, "单实体多跳", split)
    # 1 跳：人物 -> 毕业院校
    for i, p in enumerate(PEOPLE):
        split = "dev" if i % 4 == 1 else "test"
        add(f"{p}毕业于哪所大学？", [person_attr[p]["university"]], 1, "单实体多跳", split)
    # 2 跳：电影 -> 主演 -> 毕业院校，电影 -> 导演 -> 出生地
    for i, f in enumerate(films):
        split = "dev" if i % 5 == 0 else "test"
        add(f"《{f}》的主演毕业于哪所大学？",
            [person_attr[a]["university"] for a in film_attr[f]["cast"]], 2, "单实体多跳", split)
        add(f"《{f}》的导演出生在哪里？", [person_attr[film_attr[f]["director"]]["city"]],
            2, "单实体多跳", split)
    # 3 跳：电影 -> 导演 -> 配偶 -> 出生地
    tri_films = [f for f in films if film_attr[f]["director"] in paired]
    for i, f in enumerate(tri_films):
        d = film_attr[f]["director"]
        sp = [t for h, r, t in TRIPLES if h == d and r == "配偶"]
        if not sp:
            continue
        split = "dev" if i % 4 == 0 else "test"
        add(f"《{f}》的导演的配偶出生在哪里？", [person_attr[sp[0]]["city"]], 3, "带类型/时间约束", split)
    # 带约束：导演 + 年份 -> 片名
    for i, f in enumerate(films[:12]):
        d, y = film_attr[f]["director"], film_attr[f]["year"]
        split = "dev" if i % 3 == 0 else "test"
        add(f"由{d}执导、{y}年上映的电影是哪一部？", [f], 2, "带类型/时间约束", split)
    # 比较与极值
    for i in range(0, len(films) - 1, 3):
        f1, f2 = films[i], films[i + 1]
        y1, y2 = film_attr[f1]["year"], film_attr[f2]["year"]
        if y1 == y2:
            continue
        earlier = f1 if y1 < y2 else f2
        split = "dev" if i % 6 == 0 else "test"
        add(f"《{f1}》和《{f2}》哪一部上映更早？", [earlier], 3, "比较与极值", split)
    # 多实体交集：同时主演两部片的演员
    cast_index: dict[str, list[str]] = {}
    for f, a in film_attr.items():
        for c in a["cast"]:
            cast_index.setdefault(c, []).append(f)
    for actor, fs in cast_index.items():
        if len(fs) >= 2:
            split = "dev" if len(qs) % 7 == 0 else "test"
            add(f"既主演《{fs[0]}》又主演《{fs[1]}》的演员是谁？", [actor], 3, "多实体交集", split)
    return qs


if __name__ == "__main__":
    rng = random.Random(SEED)
    TRIPLES, film_attr, person_attr, paired = build(rng)
    DATA.mkdir(parents=True, exist_ok=True)

    with open(DATA / "kg.tsv", "w", encoding="utf-8", newline="\n") as f:
        for h, r, t in TRIPLES:
            f.write(f"{h}\t{r}\t{t}\n")

    passages = make_passages(film_attr, person_attr, paired)
    with open(DATA / "passages.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for row in passages:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    questions = make_questions(rng, film_attr, person_attr, paired)
    with open(DATA / "questions.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for q in questions:
            f.write(json.dumps(q, ensure_ascii=False) + "\n")

    lexicon = {
        "relations": sorted({r for _, r, _ in TRIPLES}),
        "types": {
            "film": FILMS,
            "person": PEOPLE,
            "university": UNIVERSITIES,
            "city": CITIES,
            "genre": GENRES,
            "company": COMPANIES,
            "year": [str(y) for y in YEARS],
        },
        "hallucination_pool": HALLUCINATION_POOL,
    }
    with open(DATA / "lexicon.json", "w", encoding="utf-8", newline="\n") as f:
        json.dump(lexicon, f, ensure_ascii=False, indent=2)

    dev = sum(1 for q in questions if q["split"] == "dev")
    print(f"三元组 {len(TRIPLES)} 条 | 段落 {len(passages)} 段 | 问题 {len(questions)} 条 "
          f"(dev {dev} / test {len(questions) - dev})")
