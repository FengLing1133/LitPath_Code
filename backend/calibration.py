# -*- coding: utf-8 -*-
"""第二阶段：置信校准（confidence calibration）。

输入搜索结果的若干特征，输出“答案正确的校准概率”，并给出 ECE / Brier / risk-coverage。
"""
import pickle
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression


def extract_features(kg, stats, clf, guide, q, plan, result, budget, node_cls=None):
    """从一次搜索的 (题目, 计划, 结果) 抽取校准特征。"""
    from search import Node, node_features, _max_depth

    found = 1.0 if result.answer else 0.0
    rels = [r for r, _ in result.path]
    plan_match = 1.0 if plan and rels == list(plan) else 0.0
    expanded_ratio = result.expanded / max(1, budget)
    path_ratio = len(result.path) / max(1, len(plan) if plan else 1)

    ml_probs, sems, rel_priors = [], [], []
    for i, (rel, ent) in enumerate(result.path):
        node = Node(entity=ent, depth=i + 1, path=tuple(result.path[:i + 1]), last_rel=rel)
        try:
            ml_probs.append(clf.prob(node_features(kg, stats, node, q, budget, plan)))
        except Exception:
            ml_probs.append(0.5)
        sems.append(guide.action_score(q["question"], rel, ent))
        rel_priors.append(stats.rel_score(rel))
    avg_ml = float(np.mean(ml_probs)) if ml_probs else 0.0
    avg_sem = float(np.mean(sems)) if sems else 0.0
    avg_rel = float(np.mean(rel_priors)) if rel_priors else 0.0
    return [found, plan_match, expanded_ratio, path_ratio, avg_ml, avg_sem, avg_rel,
            min(1.0, result.steps / 6.0)]


class ConfidenceCalibrator:
    FEATURE_NAMES = ["found", "plan_match", "expanded_ratio", "path_ratio",
                     "avg_ml", "avg_sem", "avg_rel", "step_ratio"]

    def __init__(self):
        self.model = None

    def fit(self, X, y):
        self.model = LogisticRegression(max_iter=500, random_state=0)
        self.model.fit(np.asarray(X, dtype=float), np.asarray(y, dtype=int))
        return self

    def predict(self, features):
        if self.model is None:
            return 0.5
        return float(self.model.predict_proba([features])[0][1])

    def save(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self.model, f)

    def load(self, path):
        with open(path, "rb") as f:
            self.model = pickle.load(f)
        return self


def ece(y_true, probs, n_bins=10):
    y_true = np.asarray(y_true, dtype=float)
    probs = np.asarray(probs, dtype=float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    total = len(y_true)
    e = 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (probs >= lo) & (probs < hi) if i < n_bins - 1 else (probs >= lo) & (probs <= hi)
        if not mask.any():
            continue
        acc = y_true[mask].mean()
        conf = probs[mask].mean()
        e += mask.sum() / total * abs(acc - conf)
    return float(e)


def brier(y_true, probs):
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(probs, dtype=float)
    return float(np.mean((p - y) ** 2))


def risk_coverage(y_true, probs, coverages=(0.2, 0.4, 0.6, 0.8, 1.0)):
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(probs, dtype=float)
    order = np.argsort(-p)
    out = []
    n = len(y)
    for c in coverages:
        k = max(1, int(round(n * c)))
        idx = order[:k]
        out.append({"coverage": c, "accuracy": float(y[idx].mean()),
                    "avg_confidence": float(p[idx].mean())})
    return out


def abstention_threshold(y_true, probs, target_precision=0.95):
    """在 dev 上选一个阈值：被回答的样本精度 >= target_precision，且覆盖率尽量高。"""
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(probs, dtype=float)
    order = np.argsort(-p)
    best_t, best_cov = 1.0, 0.0
    for k in range(1, len(p) + 1):
        idx = order[:k]
        if y[idx].mean() >= target_precision:
            best_t = float(p[idx].min())
            best_cov = k / len(p)
        else:
            break
    return best_t, best_cov