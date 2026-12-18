# -*- coding: utf-8 -*-
"""第三阶段（预演）：DeepSeek LLM 辅助核验/解释的小规模评测。"""
import json
import random
import sys
import time
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE / "backend"))

from pipeline import LitPathSystem

OUT = BASE / "results"
N_Q = 12
N_WRONG = 8


def main():
    print("=" * 74)
    print("DeepSeek LLM 辅助核验/解释评测（小规模）")
    print("=" * 74)
    system = LitPathSystem()
    if not system.llm.enabled:
        print("LLM 未启用（缺少 DEEPSEEK_API_KEY）")
        return
    test = json.loads((BASE / "data" / "qa_test.json").read_text(encoding="utf-8"))
    rng = random.Random(7)
    qs = rng.sample(test, N_Q)
    rows = []
    for i, q in enumerate(qs, 1):
        t0 = time.perf_counter()
        out = system.ask(q["question"], gold=q["gold"], budget=25, use_llm=True)
        elapsed = (time.perf_counter() - t0) * 1000
        llm = out.get("llm") or {}
        v = (llm.get("verify") or {})
        rows.append({
            "qid": q["qid"], "template": q["template"],
            "answer_correct": bool(out.get("correct")),
            "decision": out.get("decision"),
            "llm_supported": v.get("supported"),
            "llm_score": v.get("score"),
            "llm_reason": v.get("reason"),
            "latency_ms": round(elapsed, 1),
            "llm_latency_ms": llm.get("latency_ms"),
            "usage": llm.get("usage"),
        })
        print(f"[{i}/{N_Q}] {q['qid']} correct={rows[-1]['answer_correct']} "
              f"llm_supported={rows[-1]['llm_supported']} score={rows[-1]['llm_score']} "
              f"llm_ms={rows[-1]['llm_latency_ms']}")

    # 错误答案核验：把正确答案替换为同类型其他实体
    by_type = {}
    for eid, ent in system.kg.entities.items():
        by_type.setdefault(ent["type"], []).append(eid)
    wrong_rows = []
    for q in qs[:N_WRONG]:
        plan = __import__("intent").plan_for(system.kg, q)
        r = __import__("search").hybrid(system.kg, q, system.h_ga, system.clf,
                                        system.guide, budget=25, plan=plan)
        if r.answer is None:
            continue
        wrong = rng.choice([e for e in by_type.get(q["answer_type"], []) if e != q["gold"]])
        triples = []
        head = q["start"]
        for rel, ent in r.path:
            triples.append((system.kg.name_of.get(head, ""), rel, system.kg.name_of.get(ent, "")))
            head = ent
        v = system.llm.verify_path(q["question"], triples, system.kg.name_of.get(wrong, ""))
        wrong_rows.append({"qid": q["qid"], "llm_supported": v.get("supported"),
                           "llm_score": v.get("score"), "reason": v.get("reason")})
        print(f"[wrong {len(wrong_rows)}/{N_WRONG}] {q['qid']} supported={v.get('supported')} score={v.get('score')}")

    usage = system.llm.stats()
    correct_supported = [r for r in rows if r["llm_supported"]]
    wrong_detected = [r for r in wrong_rows if r["llm_supported"] is False]
    summary = {
        "n_questions": len(rows),
        "answer_accuracy": sum(r["answer_correct"] for r in rows) / max(1, len(rows)),
        "llm_support_rate_on_correct": len(correct_supported) / max(1, len(rows)),
        "avg_llm_score": sum((r["llm_score"] or 0) for r in rows) / max(1, len(rows)),
        "avg_total_latency_ms": sum(r["latency_ms"] for r in rows) / max(1, len(rows)),
        "avg_llm_latency_ms": sum((r["llm_latency_ms"] or 0) for r in rows) / max(1, len(rows)),
        "wrong_tested": len(wrong_rows),
        "wrong_unsupported_rate": len(wrong_detected) / max(1, len(wrong_rows)),
        "token_usage": usage,
        "tokens_per_question": usage["total_tokens"] / max(1, len(rows)),
        "rows": rows,
        "wrong_rows": wrong_rows,
    }
    (OUT / "llm_eval.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1),
                                       encoding="utf-8")
    print("\n" + "=" * 74)
    print(f"回答准确率 {summary['answer_accuracy']:.1%}；LLM 对正确答案支持率 "
          f"{summary['llm_support_rate_on_correct']:.1%}；错误答案不支持率 "
          f"{summary['wrong_unsupported_rate']:.1%}")
    print(f"平均总耗时 {summary['avg_total_latency_ms']:.0f} ms（LLM "
          f"{summary['avg_llm_latency_ms']:.0f} ms）；总 token {usage['total_tokens']}，"
          f"平均 {summary['tokens_per_question']:.0f}/题")
    print(f"结果：{OUT / 'llm_eval.json'}")


if __name__ == "__main__":
    main()