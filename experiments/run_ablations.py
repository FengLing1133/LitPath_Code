# -*- coding: utf-8 -*-
"""第三阶段：搜索 / 解析 / 校准的消融实验。"""
import json
import sys
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE / "backend"))

from calibration import ConfidenceCalibrator, brier, ece, extract_features
from intent import parse_plan, plan_for
from kg import KnowledgeGraph
from search import (Heuristic, HeuristicStats, PathValueClassifier, SemanticGuide,
                    astar, bfs, collect_training, hybrid, mcts)

DATA = BASE / "data"
OUT = BASE / "results"
BUDGETS = (2, 4, 8, 25)
GA = [0.6, 1.2, 1.4, 0.18, 0.3, 2.0]
HAND = [0.0, 1.0, 0.0, 0.0, 0.0, 0.0]


def load(name):
    return json.loads((DATA / name).read_text(encoding="utf-8"))


def summarize(rows):
    if not rows:
        return {}
    return {
        "n": len(rows),
        "accuracy": float(np.mean([1 if r["correct"] else 0 for r in rows])),
        "found_rate": float(np.mean([1 if r["found"] else 0 for r in rows])),
        "avg_expanded": float(np.mean([r["expanded"] for r in rows])),
        "avg_ms": float(np.mean([r["ms"] for r in rows])),
    }


def main():
    print("=" * 80)
    print("LitPath 第三阶段：消融实验")
    print("=" * 80)
    kg = KnowledgeGraph()
    dev, test, para = load("qa_dev.json"), load("qa_test.json"), load("qa_para_test.json")
    stats = HeuristicStats(kg, dev)
    h_hand = Heuristic(kg, stats, HAND)
    h_ga = Heuristic(kg, stats, GA)
    X, y = collect_training(kg, dev, stats)
    clf = PathValueClassifier().fit(X, y)
    guide = SemanticGuide(kg)

    # ---------------- 1) 搜索消融 ----------------
    def run_hybrid(q, plan, **kw):
        plan2 = [] if kw.pop("no_plan", False) else plan
        return hybrid(kg, q, kw.pop("heuristic", h_ga), kw.pop("clf", clf),
                      kw.pop("guide", guide), budget=25, plan=plan2, **kw)

    configs = {
        "BFS": lambda q, p: bfs(kg, q, budget=25, plan=p),
        "A*（手写启发）": lambda q, p: astar(kg, q, h_hand, budget=25, plan=p),
        "A*（GA 启发）": lambda q, p: astar(kg, q, h_ga, budget=25, plan=p),
        "MCTS": lambda q, p: mcts(kg, q, budget=25, plan=p),
        "Hybrid（完整）": lambda q, p: hybrid(kg, q, h_ga, clf, guide, budget=25, plan=p),
        "Hybrid 无 plan": lambda q, p: hybrid(kg, q, h_ga, clf, guide, budget=25, plan=[]),
        "Hybrid 无规则剪枝": lambda q, p: hybrid(kg, q, h_ga, clf, guide, budget=25, plan=p, use_rules=False),
        "Hybrid 无路径分类器": lambda q, p: hybrid(kg, q, h_ga, clf, guide, budget=25, plan=p, use_ml=False),
        "Hybrid 无语义引导": lambda q, p: hybrid(kg, q, h_ga, clf, guide, budget=25, plan=p, use_semantic=False),
        "Hybrid 手写启发": lambda q, p: hybrid(kg, q, h_hand, clf, guide, budget=25, plan=p),
    }

    out = {"search": {}, "parser": {}, "calibration": {}}
    for set_name, qs in (("template", test), ("paraphrase", para)):
        out["search"][set_name] = {}
        print(f"\n[{set_name}] 搜索消融（270 题，预算 25）")
        print(f"{'方法':<22}{'准确率':>8}{'找到率':>8}{'平均扩展':>10}{'平均耗时':>10}")
        for label, fn in configs.items():
            rows = []
            for q in qs:
                plan = plan_for(kg, q)
                r = fn(q, plan)
                rows.append({"correct": r.answer == q["gold"], "found": r.answer is not None,
                             "expanded": r.expanded, "ms": r.elapsed_ms})
            s = summarize(rows)
            out["search"][set_name][label] = s
            print(f"{label:<22}{s['accuracy']:>7.1%}{s['found_rate']:>8.1%}"
                  f"{s['avg_expanded']:>10.2f}{s['avg_ms']:>10.2f}")

    # ---------------- 2) 解析消融 ----------------
    print("\n[解析消融] 同义改写集上的精确匹配")
    for set_name, qs in (("template", test), ("paraphrase", para)):
        raw_ok = full_ok = start_ok = atype_ok = 0
        for q in qs:
            start, atype = kg.resolve_question(q["question"])
            gold = [r for r, _ in q["gold_path"]]
            start_ok += (start == q["start"])
            atype_ok += (atype == q["answer_type"])
            raw_ok += (start == q["start"] and atype == q["answer_type"]
                       and parse_plan(q["question"]) == gold)
            full_ok += (start == q["start"] and atype == q["answer_type"]
                        and plan_for(kg, q) == gold)
        out["parser"][set_name] = {
            "n": len(qs), "start_accuracy": start_ok / len(qs),
            "answer_type_accuracy": atype_ok / len(qs),
            "raw_plan_accuracy": raw_ok / len(qs), "completed_plan_accuracy": full_ok / len(qs),
        }
        print(f"{set_name}: 实体 {start_ok/len(qs):.1%}，答案类型 {atype_ok/len(qs):.1%}，"
              f"原始关系链 {raw_ok/len(qs):.1%}，补全后 {full_ok/len(qs):.1%}")

    # ---------------- 3) 校准消融 ----------------
    print("\n[校准消融] 原始启发式置信 vs 校准置信（跨预算）")
    calib = ConfidenceCalibrator()
    Xc, yc = [], []
    for budget in BUDGETS:
        for q in dev:
            plan = plan_for(kg, q)
            r = hybrid(kg, q, h_ga, clf, guide, budget=budget, plan=plan)
            Xc.append(extract_features(kg, stats, clf, guide, q, plan, r, budget))
            yc.append(1 if r.answer == q["gold"] else 0)
    calib.fit(Xc, yc)

    def raw_conf(r, plan, budget):
        if r.answer is None:
            return 0.0
        match = [a for a, _ in r.path] == list(plan)
        return max(0.0, min(1.0, 0.55 + 0.4 * (1.0 if match else 0.0)
                           + 0.05 * (1.0 - r.expanded / budget)))

    for set_name, qs in (("template", test), ("paraphrase", para)):
        out["calibration"][set_name] = {}
        for budget in BUDGETS:
            ys, ps, raws = [], [], []
            for q in qs:
                plan = plan_for(kg, q)
                r = hybrid(kg, q, h_ga, clf, guide, budget=budget, plan=plan)
                feat = extract_features(kg, stats, clf, guide, q, plan, r, budget)
                ys.append(1 if r.answer == q["gold"] else 0)
                ps.append(calib.predict(feat))
                raws.append(raw_conf(r, plan, budget))
            out["calibration"][set_name][str(budget)] = {
                "accuracy": float(np.mean(ys)),
                "raw_ece": ece(ys, raws), "raw_brier": brier(ys, raws),
                "cal_ece": ece(ys, ps), "cal_brier": brier(ys, ps),
            }
        print(f"\n{set_name}")
        for budget in BUDGETS:
            m = out["calibration"][set_name][str(budget)]
            print(f"  budget={budget:>2}: acc={m['accuracy']:.1%}  "
                  f"原始 ECE={m['raw_ece']:.3f}/Brier={m['raw_brier']:.3f}  "
                  f"校准 ECE={m['cal_ece']:.3f}/Brier={m['cal_brier']:.3f}")

    (OUT / "ablations.json").write_text(json.dumps(out, ensure_ascii=False, indent=1),
                                        encoding="utf-8")
    print(f"\n结果已保存：{OUT / 'ablations.json'}")


if __name__ == "__main__":
    main()