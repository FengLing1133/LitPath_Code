# -*- coding: utf-8 -*-
"""第二阶段评测：置信校准 + 证据校验 + 拒答策略。"""
import json
import random
import sys
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE / "backend"))

from calibration import (ConfidenceCalibrator, abstention_threshold, brier, ece,
                         extract_features, risk_coverage)
from intent import plan_for
from kg import KnowledgeGraph
from search import (Heuristic, HeuristicStats, PathValueClassifier, SearchResult,
                    SemanticGuide, collect_training, hybrid)
from verification import EvidenceVerifier

DATA = BASE / "data"
OUT = BASE / "results"
OUT.mkdir(exist_ok=True)
BUDGETS = (2, 4, 8, 25)
GA_WEIGHTS = [0.6, 1.2, 1.4, 0.18, 0.3, 2.0]


def load(name):
    return json.loads((DATA / name).read_text(encoding="utf-8"))


def main():
    print("=" * 74)
    print("LitPath 第二阶段评测：校准 + 证据校验")
    print("=" * 74)
    kg = KnowledgeGraph()
    dev, test, para = load("qa_dev.json"), load("qa_test.json"), load("qa_para_test.json")
    stats = HeuristicStats(kg, dev)
    h = Heuristic(kg, stats, GA_WEIGHTS)
    X, y = collect_training(kg, dev, stats)
    clf = PathValueClassifier().fit(X, y)
    guide = SemanticGuide(kg)
    verifier = EvidenceVerifier(kg)
    verifier._train_reranker(dev)

    # 1) 校准器：dev 上跨预算拟合
    def run(q, budget):
        plan = plan_for(kg, q)
        return plan, hybrid(kg, q, h, clf, guide, budget=budget, plan=plan)

    calib = ConfidenceCalibrator()
    Xc, yc = [], []
    for budget in BUDGETS:
        for q in dev:
            plan, r = run(q, budget)
            Xc.append(extract_features(kg, stats, clf, guide, q, plan, r, budget))
            yc.append(1 if r.answer == q["gold"] else 0)
    calib.fit(Xc, yc)

    # 2) dev 阈值（跨预算，覆盖“搜不到/答错”的情况）
    dev_probs, dev_labels = [], []
    for budget in BUDGETS:
        for q in dev:
            plan, r = run(q, budget)
            dev_probs.append(calib.predict(extract_features(kg, stats, clf, guide, q, plan, r, budget)))
            dev_labels.append(1 if r.answer == q["gold"] else 0)
    tau_conf, _ = abstention_threshold(dev_labels, dev_probs, target_precision=0.95)
    dev_support = []
    for q in dev:
        plan, r = run(q, 25)
        if r.answer is not None:
            dev_support.append(verifier.verify(q["start"], plan, r)["support"])
    tau_sup = float(np.quantile(dev_support, 0.15)) if dev_support else 0.5
    tau_sup = max(0.35, min(0.7, tau_sup))
    print(f"dev 阈值：tau_conf={tau_conf:.3f}，tau_sup={tau_sup:.3f}")

    # 3) 测试集评测（模板 + 同义改写）
    all_out = {"tau_conf": tau_conf, "tau_sup": tau_sup, "sets": {}}
    for name, qs in (("template", test), ("paraphrase", para)):
        rows = []
        for budget in BUDGETS:
            for q in qs:
                plan, r = run(q, budget)
                feat = extract_features(kg, stats, clf, guide, q, plan, r, budget)
                p = calib.predict(feat)
                support = verifier.verify(q["start"], plan, r)["support"] if r.answer else 0.0
                decision = "answer" if (r.answer and p >= tau_conf and support >= tau_sup) else "abstain"
                rows.append({
                    "qid": q["qid"], "hops": q["hops"], "template": q["template"],
                    "budget": budget, "correct": r.answer == q["gold"],
                    "confidence": p, "support": support, "decision": decision,
                })
        y_true = [1 if r["correct"] else 0 for r in rows]
        probs = [r["confidence"] for r in rows]
        answered = [r for r in rows if r["decision"] == "answer"]
        summary = {
            "n": len(rows),
            "accuracy": float(np.mean(y_true)),
            "avg_confidence": float(np.mean(probs)),
            "ece": ece(y_true, probs),
            "brier": brier(y_true, probs),
            "risk_coverage": risk_coverage(y_true, probs),
            "coverage": len(answered) / len(rows),
            "selective_accuracy": (sum(1 for r in answered if r["correct"]) / len(answered))
                                  if answered else None,
            "by_budget": {},
        }
        for budget in BUDGETS:
            sub = [r for r in rows if r["budget"] == budget]
            summary["by_budget"][str(budget)] = {
                "accuracy": float(np.mean([1 if r["correct"] else 0 for r in sub])),
                "ece": ece([1 if r["correct"] else 0 for r in sub], [r["confidence"] for r in sub]),
                "coverage": float(np.mean([r["decision"] == "answer" for r in sub])),
            }
        all_out["sets"][name] = {"summary": summary, "rows": rows}
        print(f"\n[{name}] n={summary['n']} acc={summary['accuracy']:.1%} "
              f"ECE={summary['ece']:.3f} Brier={summary['brier']:.3f} "
              f"coverage={summary['coverage']:.1%} selective_acc={summary['selective_accuracy']:.1%}")
        for budget in BUDGETS:
            b = summary["by_budget"][str(budget)]
            print(f"  budget={budget:>2}: acc={b['accuracy']:.1%} ECE={b['ece']:.3f} "
                  f"coverage={b['coverage']:.1%}")

    # 4) 证据校验：正确路径 vs 人工错误答案
    rng = random.Random(0)
    by_type = {}
    for eid, ent in kg.entities.items():
        by_type.setdefault(ent["type"], []).append(eid)
    detect = []
    for q in test[:150]:
        plan, r = run(q, 25)
        if r.answer is None:
            continue
        good = verifier.verify(q["start"], plan, r)
        wrong = [e for e in by_type.get(q["answer_type"], []) if e != q["gold"]]
        bad = rng.choice(wrong)
        fake = SearchResult(answer=bad, path=r.path, expanded=r.expanded,
                            steps=r.steps, alg="fake")
        bad_v = verifier.verify(q["start"], plan, fake)
        detect.append({
            "qid": q["qid"],
            "good_support": good["support"],
            "bad_support": bad_v["support"],
            "bad_flagged": bool(bad_v["support"] < tau_sup or not bad_v["answer_present"]),
            "good_flagged": bool(good["support"] < tau_sup),
        })
    all_out["verification"] = {
        "n": len(detect),
        "avg_good_support": float(np.mean([d["good_support"] for d in detect])) if detect else None,
        "avg_bad_support": float(np.mean([d["bad_support"] for d in detect])) if detect else None,
        "bad_detection_rate": float(np.mean([d["bad_flagged"] for d in detect])) if detect else None,
        "good_false_flag_rate": float(np.mean([d["good_flagged"] for d in detect])) if detect else None,
        "examples": detect[:5],
    }
    print("\n[证据校验] 正确答案平均支持度=", round(all_out["verification"]["avg_good_support"], 3),
          " 错误答案平均支持度=", round(all_out["verification"]["avg_bad_support"], 3),
          " 错误检出率=", round(all_out["verification"]["bad_detection_rate"], 3),
          " 正确误报率=", round(all_out["verification"]["good_false_flag_rate"], 3))

    (OUT / "phase2_eval.json").write_text(json.dumps(all_out, ensure_ascii=False, indent=1),
                                          encoding="utf-8")
    print(f"\n结果已保存：{OUT / 'phase2_eval.json'}")


if __name__ == "__main__":
    main()
