import io

p = "experiments/run_eval.py"
s = io.open(p, encoding="utf-8").read()

s = s.replace('''                pred, top = select_by_rerank(reranker, cands, g, plan["relations"], max_deg, plan["hops"] or 0)''',
              '''                pool_hit = 1.0 if (gold_set & set(cands)) else 0.0
                pool_n = len(cands)
                pred, top = select_by_rerank(reranker, cands, g, plan["relations"], max_deg, plan["hops"] or 0)''')

s = s.replace('''                    "abstain": abstain, "gold_len": len(gold), "conform": round(conform_rate, 3),''',
              '''                    "abstain": abstain, "gold_len": len(gold), "conform": round(conform_rate, 3),
                    "pool_hit": pool_hit, "pool_n": pool_n,''')

s = s.replace('''                "conform": round(100 * statistics.mean(r["conform"] for r in rs), 2),''',
              '''                "conform": round(100 * statistics.mean(r["conform"] for r in rs), 2),
                "pool_hit": round(100 * statistics.mean(r.get("pool_hit", 0) for r in rs), 2),
                "pool_n": round(statistics.mean(r.get("pool_n", 0) for r in rs), 1),''')

io.open(p, "w", encoding="utf-8").write(s)
print("ok", s.count("pool_hit"))
