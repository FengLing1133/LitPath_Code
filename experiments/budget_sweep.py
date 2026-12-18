# -*- coding: utf-8 -*-
"""搜索方法/组件在不同预算下的表现（用于说明消融与预算-准确率关系）。"""
import json
import sys
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE / "backend"))

from intent import plan_for
from kg import KnowledgeGraph
from search import (Heuristic, HeuristicStats, PathValueClassifier, SemanticGuide,
                    astar, bfs, collect_training, hybrid)

DATA = BASE / "data"
OUT = BASE / "results"
GA = [0.6, 1.2, 1.4, 0.18, 0.3, 2.0]


def main():
    kg = KnowledgeGraph()
    dev = json.loads((DATA / "qa_dev.json").read_text(encoding="utf-8"))
    sets = {
        "template": json.loads((DATA / "qa_test.json").read_text(encoding="utf-8")),
        "paraphrase": json.loads((DATA / "qa_para_test.json").read_text(encoding="utf-8")),
    }
    stats = HeuristicStats(kg, dev)
    h = Heuristic(kg, stats, GA)
    X, y = collect_training(kg, dev, stats)
    clf = PathValueClassifier().fit(X, y)
    guide = SemanticGuide(kg)

    configs = {
        "BFS": lambda q, p, b: bfs(kg, q, budget=b, plan=p),
        "A*（GA）": lambda q, p, b: astar(kg, q, h, budget=b, plan=p),
        "Hybrid": lambda q, p, b: hybrid(kg, q, h, clf, guide, budget=b, plan=p),
        "Hybrid 无规则": lambda q, p, b: hybrid(kg, q, h, clf, guide, budget=b, plan=p, use_rules=False),
        "Hybrid 无ML": lambda q, p, b: hybrid(kg, q, h, clf, guide, budget=b, plan=p, use_ml=False),
        "Hybrid 无语义": lambda q, p, b: hybrid(kg, q, h, clf, guide, budget=b, plan=p, use_semantic=False),
        "Hybrid 无plan": lambda q, p, b: hybrid(kg, q, h, clf, guide, budget=b, plan=[]),
    }
    out = {}
    for set_name, qs in sets.items():
        out[set_name] = {}
        print(f"\n[{set_name}]")
        print(f"{'方法':<16}" + "".join(f"B={b:<14}" for b in (2, 4, 8, 25)))
        for label, fn in configs.items():
            out[set_name][label] = {}
            line = f"{label:<16}"
            for b in (2, 4, 8, 25):
                accs, exps = [], []
                for q in qs:
                    plan = plan_for(kg, q)
                    r = fn(q, plan, b)
                    accs.append(1 if r.answer == q["gold"] else 0)
                    exps.append(r.expanded)
                out[set_name][label][str(b)] = {
                    "accuracy": float(np.mean(accs)),
                    "avg_expanded": float(np.mean(exps)),
                }
                line += f"{np.mean(accs):>6.1%}/{np.mean(exps):<5.1f}"
            print(line)
    (OUT / "budget_sweep.json").write_text(json.dumps(out, ensure_ascii=False, indent=1),
                                           encoding="utf-8")
    print(f"\n保存：{OUT / 'budget_sweep.json'}")


if __name__ == "__main__":
    main()