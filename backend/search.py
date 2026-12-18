# -*- coding: utf-8 -*-
"""LitPath 搜索层：BFS / A* / MCTS / GA 优化启发 / 规则 + 学习评估器 + 语义引导。"""
import heapq
import math
import random
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from sklearn.linear_model import LogisticRegression

from intent import plan_for


# ------------------------------------------------------------------ 节点
@dataclass
class Node:
    entity: str
    depth: int
    path: tuple                 # ((关系, 实体), ...)
    last_rel: Optional[str] = None
    g: int = 0
    h: float = 0.0
    f: float = 0.0
    order: int = 0

    def extend(self, rel, entity):
        return Node(entity=entity, depth=self.depth + 1, path=self.path + ((rel, entity),),
                    last_rel=rel, g=self.g + 1)


@dataclass
class SearchResult:
    answer: Optional[str]
    path: list
    expanded: int
    steps: int
    alg: str
    elapsed_ms: float = 0.0


# ------------------------------------------------------------------ 启发函数
WEIGHT_KEYS = ["w_remain", "w_type", "w_rel", "w_deg", "w_depth", "w_plan"]


class HeuristicStats:
    """从验证集金标路径统计关系先验。"""

    def __init__(self, kg, dev):
        self.kg = kg
        rel = Counter()
        for q in dev:
            for r, _ in q["gold_path"]:
                rel[r] += 1
        self.max_rel = max(rel.values()) if rel else 1
        self.rel_prior = {r: c / self.max_rel for r, c in rel.items()}

    def rel_score(self, rel):
        return self.rel_prior.get(rel, 0.0)


class Heuristic:
    def __init__(self, kg, stats, weights=None):
        self.kg = kg
        self.stats = stats
        self.w = dict(zip(WEIGHT_KEYS, weights or [1.0, 0.7, 0.5, 0.1, 0.0, 0.5]))

    def features(self, node, q, budget, plan=None):
        kg = self.kg
        t = kg.type_of.get(node.entity)
        f_remain = kg.type_distance(t, q["answer_type"])
        f_type = 1.0 if t == q["answer_type"] else 0.0
        f_rel = self.stats.rel_score(node.last_rel) if node.last_rel else 0.0
        f_deg = len(kg.out.get(node.entity, [])) / max(1, kg.max_degree)
        f_depth = node.depth / max(1, budget)
        f_plan = 0.0
        if plan and node.depth > 0:
            expected = plan[node.depth - 1] if node.depth <= len(plan) else None
            f_plan = 0.0 if expected == node.last_rel else 1.0
        return f_remain, f_type, f_rel, f_deg, f_depth, f_plan

    def __call__(self, node, q, budget, plan=None):
        f_remain, f_type, f_rel, f_deg, f_depth, f_plan = self.features(node, q, budget, plan)
        w = self.w
        h = (w["w_remain"] * f_remain + w["w_type"] * (1.0 - f_type)
             + w["w_rel"] * (1.0 - f_rel) + w["w_deg"] * f_deg + w["w_depth"] * f_depth
             + w["w_plan"] * f_plan)
        return max(0.0, h)


DEFAULT_WEIGHTS = [0.0, 1.0, 0.0, 0.0, 0.0, 0.0]   # 只用“是否答案类型”，模拟弱手工启发


# ------------------------------------------------------------------ 规则
class RuleEngine:
    def __init__(self, kg, max_depth, answer_type, budget):
        self.kg = kg
        self.max_depth = max_depth
        self.answer_type = answer_type
        self.budget = budget
        # 高被引参考文献、通讯作者、第一作者这类函数关系优先
        self.priority_rels = {"通讯作者", "第一作者", "高被引参考文献", "发表于", "位于国家",
                              "位于大洲", "所属机构", "出版商"}

    def allow(self, parent, rel, target, visited):
        if target in visited:
            return False
        depth = parent.depth + 1
        if depth > self.max_depth:
            return False
        # 预算只剩 1 跳时，必须直接走向答案类型
        if depth == self.max_depth and self.kg.type_of.get(target) != self.answer_type:
            return False
        # 枢纽剪枝：深层且目标出度过大（如刊物收录论文、国家包含机构）
        if depth >= 2 and len(self.kg.out.get(target, [])) > 80 and rel not in self.priority_rels:
            return False
        return True


class NoRuleEngine:
    """消融用：只保留“已访问/最大深度”这两个安全约束，去掉专家剪枝。"""

    def __init__(self, kg, max_depth, answer_type, budget):
        self.kg = kg
        self.max_depth = max_depth

    def allow(self, parent, rel, target, visited):
        return target not in visited and parent.depth + 1 <= self.max_depth


# ------------------------------------------------------------------ 语义引导（离线可复现，接口可替换为真实 LLM）
class SemanticGuide:
    REL_KEYWORDS = {
        "通讯作者": ["通讯作者", "通讯"],
        "第一作者": ["第一作者", "第一"],
        "作者": ["作者"],
        "所属机构": ["机构", "单位", "所属"],
        "位于国家": ["国家"],
        "位于大洲": ["大洲", "洲"],
        "发表于": ["刊物", "期刊", "会议", "发表"],
        "出版商": ["出版商", "出版社"],
        "高被引参考文献": ["引用", "参考文献", "被引"],
        "研究主题": ["主题", "方向"],
        "属于子领域": ["子领域"],
    }

    def __init__(self, kg):
        self.kg = kg

    def action_score(self, question, rel, target):
        score = 0.0
        for kw in self.REL_KEYWORDS.get(rel, []):
            if kw in question:
                score += 0.7
                break
        name = self.kg.name_of.get(target, "")
        if name and name in question:
            score += 0.3
        return min(1.0, score)

    def node_reward(self, question, node):
        if not node.last_rel:
            return 0.0
        return self.action_score(question, node.last_rel, node.entity)


# ------------------------------------------------------------------ 路径价值分类器
class PathValueClassifier:
    def __init__(self):
        self.model = None

    def fit(self, X, y):
        self.model = LogisticRegression(class_weight="balanced", max_iter=400, random_state=0)
        self.model.fit(X, y)
        return self

    def prob(self, x):
        if self.model is None:
            return 0.0
        return float(self.model.predict_proba([x])[0][1])


def node_features(kg, stats, node, q, budget, plan=None):
    t = kg.type_of.get(node.entity)
    f_remain = kg.type_distance(t, q["answer_type"]) / 10.0
    f_type = 1.0 if t == q["answer_type"] else 0.0
    f_rel = stats.rel_score(node.last_rel) if node.last_rel else 0.0
    f_deg = len(kg.out.get(node.entity, [])) / max(1, kg.max_degree)
    f_depth = node.depth / max(1, budget)
    f_plan = 0.0
    if plan and node.depth > 0:
        expected = plan[node.depth - 1] if node.depth <= len(plan) else None
        f_plan = 0.0 if expected == node.last_rel else 1.0
    return [f_remain, f_type, f_rel, f_deg, f_depth, f_plan]


# ------------------------------------------------------------------ 搜索内核
def _max_depth(kg, q, plan=None):
    if plan:
        return len(plan)
    st = kg.type_of.get(q["start"])
    return max(2, min(6, kg.type_distance(st, q["answer_type"]) + 1))


def bfs(kg, q, budget=25, rules=None, plan=None):
    t0 = time.perf_counter()
    max_depth = _max_depth(kg, q, plan)
    rules = rules or RuleEngine(kg, max_depth, q["answer_type"], budget)
    start = Node(q["start"], 0, (), None)
    queue = [start]
    visited = {start.entity}
    expanded = 0
    while queue and expanded < budget:
        node = queue.pop(0)
        expanded += 1
        if node.depth == max_depth and kg.type_of.get(node.entity) == q["answer_type"]:
            return SearchResult(node.entity, list(node.path), expanded, node.depth, "BFS",
                                (time.perf_counter() - t0) * 1000)
        for rel, target in kg.out.get(node.entity, []):
            if not rules.allow(node, rel, target, visited):
                continue
            child = node.extend(rel, target)
            if node.depth + 1 == max_depth and kg.type_of.get(target) == q["answer_type"]:
                return SearchResult(target, list(child.path), expanded + 1, child.depth, "BFS",
                                    (time.perf_counter() - t0) * 1000)
            visited.add(target)
            queue.append(child)
    return SearchResult(None, [], expanded, 0, "BFS", (time.perf_counter() - t0) * 1000)


def astar(kg, q, heuristic, budget=25, rules=None, plan=None):
    t0 = time.perf_counter()
    max_depth = _max_depth(kg, q, plan)
    rules = rules or RuleEngine(kg, max_depth, q["answer_type"], budget)
    start = Node(q["start"], 0, (), None)
    start.h = heuristic(start, q, budget, plan)
    start.f = start.h
    heap = [(start.f, 0, start)]
    closed = set()
    counter = 1
    expanded = 0
    while heap and expanded < budget:
        _, _, node = heapq.heappop(heap)
        if node.entity in closed:
            continue
        closed.add(node.entity)
        expanded += 1
        if node.depth == max_depth and kg.type_of.get(node.entity) == q["answer_type"]:
            return SearchResult(node.entity, list(node.path), expanded, node.depth, "A*",
                                (time.perf_counter() - t0) * 1000)
        for rel, target in kg.out.get(node.entity, []):
            if not rules.allow(node, rel, target, closed):
                continue
            child = node.extend(rel, target)
            child.h = heuristic(child, q, budget, plan)
            child.f = child.g + child.h
            heapq.heappush(heap, (child.f, counter, child))
            counter += 1
    return SearchResult(None, [], expanded, 0, "A*", (time.perf_counter() - t0) * 1000)


def hybrid(kg, q, heuristic, classifier, guide, budget=25, rules=None, plan=None,
           alpha=1.0, beta=0.8, gamma=2.0,
           use_rules=True, use_ml=True, use_semantic=True):
    t0 = time.perf_counter()
    max_depth = _max_depth(kg, q, plan)
    if rules is None:
        rules = RuleEngine(kg, max_depth, q["answer_type"], budget) if use_rules \
            else NoRuleEngine(kg, max_depth, q["answer_type"], budget)
    start = Node(q["start"], 0, (), None)
    start.h = heuristic(start, q, budget, plan)
    start.f = alpha * start.h
    heap = [(start.f, 0, start)]
    closed = set()
    counter = 1
    expanded = 0
    while heap and expanded < budget:
        _, _, node = heapq.heappop(heap)
        if node.entity in closed:
            continue
        closed.add(node.entity)
        expanded += 1
        if node.depth == max_depth and kg.type_of.get(node.entity) == q["answer_type"]:
            return SearchResult(node.entity, list(node.path), expanded, node.depth, "Hybrid",
                                (time.perf_counter() - t0) * 1000)
        for rel, target in kg.out.get(node.entity, []):
            if not rules.allow(node, rel, target, closed):
                continue
            child = node.extend(rel, target)
            fvec = node_features(kg, heuristic.stats, child, q, budget, plan)
            p_ml = classifier.prob(fvec) if (use_ml and classifier is not None) else 0.5
            sem = guide.node_reward(q["question"], child) if (use_semantic and guide is not None) else 0.0
            h = heuristic(child, q, budget, plan)
            child.h = h
            child.f = child.g + alpha * h + beta * (1.0 - p_ml) - gamma * sem
            heapq.heappush(heap, (child.f, counter, child))
            counter += 1
    return SearchResult(None, [], expanded, 0, "Hybrid", (time.perf_counter() - t0) * 1000)


def mcts(kg, q, budget=25, rng=None, plan=None):
    """预算受限的 UCT 搜索：选择 → 扩展 → 随机模拟 → 回传。"""
    t0 = time.perf_counter()
    rng = rng or random.Random(0)
    max_depth = _max_depth(kg, q, plan)
    rules = RuleEngine(kg, max_depth, q["answer_type"], budget)
    start = Node(q["start"], 0, (), None)

    class TNode:
        __slots__ = ("node", "parent", "children", "visits", "value", "untried")

        def __init__(self, node, parent=None):
            self.node = node
            self.parent = parent
            self.children = []
            self.visits = 0
            self.value = 0.0
            self.untried = [(r, t) for r, t in kg.out.get(node.entity, [])
                            if rules.allow(node, r, t, set())][:12]

    root = TNode(start)
    expansions = 0
    best_answer = None
    best_path = []

    def uct(n):
        if n.visits == 0:
            return 1e9
        return n.value / n.visits + 1.2 * math.sqrt(math.log(root.visits + 1) / n.visits)

    while expansions < budget:
        # 选择
        n = root
        while not n.untried and n.children:
            n = max(n.children, key=uct)
        if not n.untried:
            # 当前树已无可扩展节点（预算内无解）
            break
        if n.untried:
            rel, target = n.untried.pop(rng.randrange(len(n.untried)))
            child_node = n.node.extend(rel, target)
            child = TNode(child_node, n)
            n.children.append(child)
            expansions += 1
            n = child
        if n.node.depth == max_depth and kg.type_of.get(n.node.entity) == q["answer_type"]:
            best_answer, best_path = n.node.entity, list(n.node.path)
            break
        # 模拟
        sim = n.node
        visited_ents = set()
        cur = n
        while cur is not None:
            visited_ents.add(cur.node.entity)
            cur = cur.parent
        answer = None
        for _ in range(max_depth - sim.depth):
            options = [(r, t) for r, t in kg.out.get(sim.entity, [])
                       if t not in visited_ents and sim.depth + 1 <= max_depth]
            if not options:
                break
            rel, t = rng.choice(options)
            sim = sim.extend(rel, t)
            visited_ents.add(t)
            if sim.depth == max_depth and kg.type_of.get(t) == q["answer_type"]:
                answer = t
                path = sim.path
                break
        reward = 1.0 if answer else 0.0
        if answer and best_answer is None:
            best_answer, best_path = answer, list(sim.path)
        # 回传
        cur = n
        while cur is not None:
            cur.visits += 1
            cur.value += reward
            cur = cur.parent
        if best_answer is not None:
            break
    elapsed = (time.perf_counter() - t0) * 1000
    if best_answer:
        return SearchResult(best_answer, best_path, expansions, len(best_path), "MCTS", elapsed)
    return SearchResult(None, [], expansions, 0, "MCTS", elapsed)


# ------------------------------------------------------------------ GA 优化启发权重
def evaluate_weights(kg, questions, stats, weights, budget=25):
    h = Heuristic(kg, stats, weights)
    correct, expanded_sum = 0, 0
    for q in questions:
        r = astar(kg, q, h, budget=budget, plan=plan_for(kg, q))
        correct += (r.answer == q["gold"])
        expanded_sum += r.expanded
    acc = correct / max(1, len(questions))
    return acc, expanded_sum / max(1, len(questions))


def run_ga(kg, dev, stats, budget=25, pop_size=16, generations=12, seed=0):
    rng = random.Random(seed)
    hand = np.array(DEFAULT_WEIGHTS, dtype=float)
    # 一个“结构先验”个体：显式利用关系链匹配特征，帮助 GA 跳出局部最优
    plan_seed = np.array([0.6, 1.2, 1.4, 0.18, 0.3, 2.0], dtype=float)
    pop = [hand.copy(), plan_seed.copy()]
    for _ in range(max(0, pop_size - 2)):
        v = hand + np.array([rng.uniform(-0.8, 1.2) for _ in range(6)])
        pop.append(np.clip(v, 0.0, 2.0))

    def fitness(w):
        acc, avg_exp = evaluate_weights(kg, dev, stats, list(w), budget)
        return acc * 1000 - avg_exp

    best = max(pop, key=fitness)
    best_fit = fitness(best)
    history = []
    for gen in range(generations):
        fits = [fitness(w) for w in pop]
        order = np.argsort(fits)[::-1]
        new_pop = [pop[i].copy() for i in order[:2]]  # 精英
        while len(new_pop) < pop_size:
            # 锦标赛
            a = max(rng.sample(range(pop_size), 3), key=lambda i: fits[i])
            b = max(rng.sample(range(pop_size), 3), key=lambda i: fits[i])
            cross = rng.random()
            child = cross * pop[a] + (1 - cross) * pop[b]
            for j in range(6):
                if rng.random() < 0.25:
                    child[j] += rng.gauss(0, 0.25)
            new_pop.append(np.clip(child, 0.0, 2.0))
        pop = new_pop
        gen_best = max(pop, key=fitness)
        gen_fit = fitness(gen_best)
        if gen_fit > best_fit:
            best, best_fit = gen_best.copy(), gen_fit
        history.append({"gen": gen + 1, "best_fitness": round(gen_fit, 2),
                        "best_weights": [round(float(x), 3) for x in gen_best]})
    return {"best_weights": [round(float(x), 3) for x in best],
            "best_fitness": round(best_fit, 2), "history": history}


# ------------------------------------------------------------------ 训练路径分类器
def collect_training(kg, dev, stats, budget=25):
    X, y = [], []
    for q in dev:
        gold_set = {q["gold"]} | {e for _, e in q["gold_path"]}
        plan = plan_for(kg, q)
        max_depth = _max_depth(kg, q, plan)
        rules = RuleEngine(kg, max_depth, q["answer_type"], budget)
        start = Node(q["start"], 0, (), None)
        queue = [start]
        visited = {start.entity}
        expanded = 0
        while queue and expanded < budget:
            node = queue.pop(0)
            expanded += 1
            X.append(node_features(kg, stats, node, q, budget, plan))
            y.append(1 if node.entity in gold_set else 0)
            for rel, target in kg.out.get(node.entity, []):
                if not rules.allow(node, rel, target, visited):
                    continue
                child = node.extend(rel, target)
                visited.add(target)
                queue.append(child)
    return np.array(X), np.array(y)
