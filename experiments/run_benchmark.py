# -*- coding: utf-8 -*-
"""LitPath 第一阶段基线评测：BFS / A*(手写) / A*(GA) / MCTS / Hybrid。"""
import json
import random
import sys
import time
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE / "backend"))

from kg import KnowledgeGraph
from intent import parse_plan
from search import (DEFAULT_WEIGHTS, Heuristic, HeuristicStats, PathValueClassifier,
                     RuleEngine, SemanticGuide, astar, bfs, collect_training, hybrid, mcts, run_ga)

DATA = BASE / "data"
OUT = BASE / "results"
OUT.mkdir(exist_ok=True)

BUDGET = 25


def load(name):
    return json.loads((DATA / name).read_text(encoding="utf-8"))


def eval_method(kg, questions, fn, name):
    rows = []
    t0 = time.perf_counter()
    for q in questions:
        r = fn(q, parse_plan(q["question"]))
        rows.append({
            "qid": q["qid"], "hops": q["hops"], "template": q["template"],
            "gold": q["gold"], "pred": r.answer, "correct": r.answer == q["gold"],
            "expanded": r.expanded, "steps": r.steps, "ms": r.elapsed_ms,
        })
    elapsed = time.perf_counter() - t0
    n = len(rows)
    out = {
        "method": name, "n": n,
        "acc": sum(r["correct"] for r in rows) / n,
        "avg_expanded": sum(r["expanded"] for r in rows) / n,
        "avg_steps": sum(r["steps"] for r in rows) / n,
        "avg_ms": sum(r["ms"] for r in rows) / n,
        "total_s": elapsed,
    }
    for hop in (2, 3, 4):
        sub = [r for r in rows if r["hops"] == hop]
        out[f"acc_{hop}hop"] = (sum(r["correct"] for r in sub) / len(sub)) if sub else None
    return out, rows


def main():
    print("=" * 72)
    print("LitPath 第一阶段基线评测")
    print("=" * 72)
    kg = KnowledgeGraph()
    dev, test = load("qa_dev.json"), load("qa_test.json")
    print(f"KG: {kg.stats()}")
    print(f"dev {len(dev)} / test {len(test)}，预算 {BUDGET}")

    # 1) 实体识别
    ok = 0
    for q in test:
        start, atype = kg.resolve_question(q["question"])
        ok += (start == q["start"] and atype == q["answer_type"])
    print(f"实体识别准确率：{ok}/{len(test)} = {ok/len(test):.1%}")
    plan_ok = sum(parse_plan(q["question"]) == [r for r, _ in q["gold_path"]] for q in test)
    print(f"关系链解析准确率：{plan_ok}/{len(test)} = {plan_ok/len(test):.1%}")

    stats = HeuristicStats(kg, dev)
    h_hand = Heuristic(kg, stats, DEFAULT_WEIGHTS)
    print("\n[GA] 正在验证集上优化启发函数 ...")
    ga = run_ga(kg, dev, stats, pop_size=12, generations=8)
    print("  best weights:", ga["best_weights"])
    h_ga = Heuristic(kg, stats, ga["best_weights"])

    print("[ML] 训练路径价值分类器 ...")
    X, y = collect_training(kg, dev, stats, budget=BUDGET)
    clf = PathValueClassifier().fit(X, y)
    print(f"  样本 {len(y)} 条，正例 {int(y.sum())} 条")
    guide = SemanticGuide(kg)

    methods = [
        ("BFS", lambda q, plan: bfs(kg, q, budget=BUDGET, plan=plan)),
        ("A*(手写h)", lambda q, plan: astar(kg, q, h_hand, budget=BUDGET, plan=plan)),
        ("A*(GA h)", lambda q, plan: astar(kg, q, h_ga, budget=BUDGET, plan=plan)),
        ("MCTS", lambda q, plan: mcts(kg, q, budget=BUDGET, rng=random.Random(0), plan=plan)),
        ("Hybrid", lambda q, plan: hybrid(kg, q, h_ga, clf, guide, budget=BUDGET, plan=plan)),
    ]

    summary = []
    all_rows = {}
    for name, fn in methods:
        res, rows = eval_method(kg, test, fn, name)
        summary.append(res)
        all_rows[name] = rows
        print(f"  {name:<12} acc={res['acc']:.1%}  exp={res['avg_expanded']:.1f}  "
              f"steps={res['avg_steps']:.2f}  ms={res['avg_ms']:.2f}  "
              f"by-hop={res['acc_2hop']:.0%}/{res['acc_3hop']:.0%}/{res['acc_4hop']:.0%}")

    print("\n" + "=" * 72)
    print(f"{'方法':<12}{'准确率':>8}{'平均扩展':>10}{'平均步数':>10}{'平均耗时ms':>12}")
    for r in summary:
        print(f"{r['method']:<12}{r['acc']:>8.1%}{r['avg_expanded']:>10.1f}"
              f"{r['avg_steps']:>10.2f}{r['avg_ms']:>12.2f}")

    # 失败样例（Hybrid）
    fails = [r for r in all_rows["Hybrid"] if not r["correct"]][:8]
    print("\nHybrid 失败样例：")
    qmap = {q["qid"]: q for q in test}
    for f in fails:
        q = qmap[f["qid"]]
        print(f"  {f['qid']} [{f['hops']}跳/{f['template']}] 金标={kg.name_of.get(f['gold'])} "
              f"预测={kg.name_of.get(f['pred']) if f['pred'] else '未找到'} | {q['question'][:70]}")

    result = {
        "kg": kg.stats(), "budget": BUDGET, "dev": len(dev), "test": len(test),
        "ga": ga, "methods": summary,
        "failures": [{"qid": f["qid"], "hops": f["hops"], "template": f["template"],
                      "gold": kg.name_of.get(f["gold"]),
                      "pred": kg.name_of.get(f["pred"]) if f["pred"] else None,
                      "question": qmap[f["qid"]]["question"]} for f in fails],
        "per_question": all_rows,
    }
    (OUT / "benchmark_phase1.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n结果已保存：{OUT / 'benchmark_phase1.json'}")


if __name__ == "__main__":
    main()
