# -*- coding: utf-8 -*-
"""LitPath 系统流水线：问题解析 → 混合搜索 → 结果组装（第一阶段：搜索层）。"""
import json
import sys
import time
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE / "backend"))

from intent import plan_for
from kg import KnowledgeGraph
from calibration import ConfidenceCalibrator, abstention_threshold, extract_features
from llm import DeepSeek
from search import (DEFAULT_WEIGHTS, Heuristic, HeuristicStats, PathValueClassifier,
                    SemanticGuide, astar, bfs, collect_training, hybrid, mcts)
from verification import EvidenceVerifier

DATA = BASE / "data"
RESULTS = BASE / "results"
BUDGET = 25

# 第一阶段固定的 GA 权重（由 experiments/run_benchmark.py 在 dev 上优化得到）
GA_WEIGHTS = [0.6, 1.2, 1.4, 0.18, 0.3, 2.0]


def _load(name):
    return json.loads((DATA / name).read_text(encoding="utf-8"))


class LitPathSystem:
    def __init__(self):
        t0 = time.perf_counter()
        self.kg = KnowledgeGraph()
        self.dev = _load("qa_dev.json")
        self.test = _load("qa_test.json")
        self.stats = HeuristicStats(self.kg, self.dev)
        self.h_ga = Heuristic(self.kg, self.stats, GA_WEIGHTS)
        self.h_hand = Heuristic(self.kg, self.stats, DEFAULT_WEIGHTS)
        X, y = collect_training(self.kg, self.dev, self.stats, budget=BUDGET)
        self.clf = PathValueClassifier().fit(X, y)
        self.guide = SemanticGuide(self.kg)
        self.verifier = EvidenceVerifier(self.kg)
        self.verifier._train_reranker(self.dev)
        self.llm = DeepSeek()
        self.calibrator = ConfidenceCalibrator()
        self.tau_conf, self.tau_sup = self._fit_calibration()
        self.examples = self._build_examples()
        self.kg_stats = self.kg.stats()
        self.init_ms = (time.perf_counter() - t0) * 1000
        print(f"[LitPath] 初始化完成：{self.kg_stats['entities']} 实体 / "
              f"{self.kg_stats['triples']} 三元组 / {len(self.examples)} 道示例 / "
              f"{self.init_ms:.0f} ms", flush=True)

    def _hybrid_for(self, q, plan, budget):
        return hybrid(self.kg, q, self.h_ga, self.clf, self.guide, budget=budget, plan=plan)

    def _fit_calibration(self):
        """在 dev 集上拟合置信校准器，并选拒答阈值。"""
        X, y, probs_all, labels_all = [], [], [], []
        for budget in (2, 4, 8, 25):
            for q in self.dev:
                plan = plan_for(self.kg, q)
                r = self._hybrid_for(q, plan, budget)
                feat = extract_features(self.kg, self.stats, self.clf, self.guide,
                                        q, plan, r, budget)
                X.append(feat)
                y.append(1 if r.answer == q["gold"] else 0)
                probs_all.append(feat)
                labels_all.append(1 if r.answer == q["gold"] else 0)
        self.calibrator.fit(X, y)
        probs = [self.calibrator.predict(f) for f in probs_all]
        tau_conf, _ = abstention_threshold(labels_all, probs, target_precision=0.95)
        # 证据支持度阈值：dev 上正确回答的支持度下分位
        supports = []
        for q in self.dev:
            plan = plan_for(self.kg, q)
            r = self._hybrid_for(q, plan, 25)
            if r.answer is not None:
                supports.append(self.verifier.verify(q["start"], plan, r)["support"])
        tau_sup = 0.5
        if supports:
            tau_sup = max(0.35, min(0.7, float(sorted(supports)[len(supports) // 10])))
        print(f"[LitPath] 校准完成：dev 样本 {len(y)}，tau_conf={tau_conf:.3f}，"
              f"tau_sup={tau_sup:.3f}", flush=True)
        return tau_conf, tau_sup

    def _build_examples(self):
        """挑 12 道覆盖 2/3/4 跳与不同题型的示例题。"""
        picked, seen_tpl = [], set()
        for q in self.test:
            key = (q["hops"], q["template"])
            if key in seen_tpl:
                continue
            seen_tpl.add(key)
            picked.append(q)
        for q in self.test:
            if len(picked) >= 12:
                break
            if q not in picked:
                picked.append(q)
        return picked[:12]

    # ---------------------------------------------------------------- 单题推理
    def ask(self, question, gold=None, budget=BUDGET, use_llm=False):
        t0 = time.perf_counter()
        start, answer_type = self.kg.resolve_question(question)
        if not start or not answer_type:
            return {
                "ok": False,
                "error": "没能从问题中识别出论文/作者实体或答案类型。"
                         "请使用示例题的句式（例如“论文《…》的通讯作者所在机构位于哪个国家？”）。",
            }
        plan = plan_for(self.kg, {"start": start, "answer_type": answer_type, "question": question})
        q = {
            "start": start, "answer_type": answer_type, "question": question,
            "hops": len(plan) if plan else self.kg.type_distance(
                self.kg.type_of[start], answer_type),
        }
        rb = bfs(self.kg, q, budget=budget, plan=plan)
        rh = astar(self.kg, q, self.h_hand, budget=budget, plan=plan)
        rg = astar(self.kg, q, self.h_ga, budget=budget, plan=plan)
        rm = mcts(self.kg, q, budget=budget, rng=__import__("random").Random(0), plan=plan)
        rx = hybrid(self.kg, q, self.h_ga, self.clf, self.guide, budget=budget, plan=plan)

        def pack(name, r):
            return {
                "method": name,
                "answer": self.kg.name_of.get(r.answer) if r.answer else "未找到",
                "correct": (None if gold is None else bool(r.answer == gold)),
                "expanded": r.expanded,
                "steps": r.steps,
                "ms": round(r.elapsed_ms, 2),
            }

        methods = [
            pack("BFS（盲目搜索）", rb),
            pack("A*（手写启发）", rh),
            pack("A*（GA 优化启发）", rg),
            pack("MCTS", rm),
            pack("Hybrid（本系统）", rx),
        ]

        answer_id = rx.answer
        answer_name = self.kg.name_of.get(answer_id) if answer_id else None
        path = []
        head = start
        for rel, ent in rx.path:
            path.append({
                "head": self.kg.name_of.get(head, head),
                "head_id": head,
                "relation": rel,
                "tail": self.kg.name_of.get(ent, ent),
                "tail_id": ent,
                "tail_type": self.kg.type_of.get(ent),
            })
            head = ent

        plan_match = bool(plan) and [r for r, _ in rx.path] == list(plan)
        feat = extract_features(self.kg, self.stats, self.clf, self.guide,
                                q, plan, rx, budget)
        confidence = self.calibrator.predict(feat)
        verification = self.verifier.verify(start, plan, rx)

        if answer_id is None:
            decision = "abstain"
            abstain_reason = "预算内没有找到答案"
        elif confidence < self.tau_conf:
            decision = "abstain"
            abstain_reason = f"校准置信度 {confidence:.2f} 低于阈值 {self.tau_conf:.2f}"
        elif verification["support"] < self.tau_sup:
            decision = "abstain"
            abstain_reason = f"证据支持度 {verification['support']:.2f} 低于阈值 {self.tau_sup:.2f}"
        else:
            decision = "answer"
            abstain_reason = ""

        rule_explanation = self._explain(start, rx.path, answer_name)
        explanation = rule_explanation
        llm_result = {"enabled": bool(self.llm.enabled), "requested": bool(use_llm)}
        if use_llm and self.llm.enabled and rx.answer is not None:
            triples = [(step["head"], step["relation"], step["tail"]) for step in path]
            t_llm = time.perf_counter()
            try:
                v = self.llm.verify_path(question, triples, answer_name)
                e = self.llm.explain(question, triples, answer_name)
            except Exception as exc:
                v, e = None, None
                llm_result["error"] = str(exc)[:160]
            llm_result.update({
                "verify": v,
                "explanation": e,
                "latency_ms": round((time.perf_counter() - t_llm) * 1000, 1),
                "usage": self.llm.stats(),
            })
            if e:
                explanation = e
        elif use_llm and not self.llm.enabled:
            llm_result["error"] = "未配置 DEEPSEEK_API_KEY，LLM 未启用"
        elif not use_llm:
            llm_result["skipped"] = "未勾选 LLM 辅助"
        elapsed = (time.perf_counter() - t0) * 1000
        return {
            "ok": True,
            "question": question,
            "start": self.kg.name_of.get(start, start),
            "start_type": self.kg.type_of.get(start),
            "answer": answer_name,
            "answer_type": answer_type,
            "gold": self.kg.name_of.get(gold) if gold else None,
            "correct": (None if gold is None else bool(answer_id == gold)),
            "confidence": round(confidence, 3),
            "confidence_note": "第二阶段：dev 集校准后的置信 + 证据支持度",
            "plan": plan,
            "plan_match": plan_match,
            "hops": len(rx.path),
            "budget": budget,
            "expanded": rx.expanded,
            "elapsed_ms": round(elapsed, 1),
            "methods": methods,
            "path": path,
            "explanation": explanation,
            "rule_explanation": rule_explanation,
            "llm": llm_result,
            "evidence": path,   # 第一阶段证据 = 知识图谱路径三元组
            "support": verification["support"],
            "evidence_flag": verification["flagged"],
            "evidence_reason": verification["reason"],
            "evidence_docs": verification["evidence"],
            "decision": decision,
            "abstain_reason": abstain_reason,
            "tau_conf": round(self.tau_conf, 3),
            "tau_sup": round(self.tau_sup, 3),
            "kg_stats": self.kg_stats,
        }

    def _explain(self, start, path, answer_name):
        if not answer_name:
            return "混合搜索在预算内没有找到答案，系统选择拒答。"
        parts = [f"从「{self.kg.name_of.get(start, start)}」出发"]
        for rel, ent in path:
            parts.append(f"沿「{rel}」到「{self.kg.name_of.get(ent, ent)}」")
        return "，".join(parts) + f"，因此答案是「{answer_name}」。"


if __name__ == "__main__":
    sysm = LitPathSystem()
    q = sysm.examples[0]
    print("\n示例问题：", q["question"])
    out = sysm.ask(q["question"], gold=q["gold"])
    print(json.dumps({k: out[k] for k in ("answer", "confidence", "plan", "path", "methods")},
                     ensure_ascii=False, indent=1))
