# -*- coding: utf-8 -*-
"""LitPath 知识图谱加载与索引。"""
import json
from collections import defaultdict
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"


class KnowledgeGraph:
    def __init__(self, kg_path=None):
        kg_path = kg_path or (DATA / "kg.json")
        with open(kg_path, encoding="utf-8") as f:
            kg = json.load(f)
        self.entities = kg["entities"]
        self.triples = [tuple(t) for t in kg["triples"]]
        self.out = defaultdict(list)      # entity -> [(relation, target)]
        self.inc = defaultdict(list)      # entity -> [(relation, source)]
        self.rel_count = defaultdict(int)
        for h, r, t in self.triples:
            self.out[h].append((r, t))
            self.inc[t].append((r, h))
            self.rel_count[r] += 1
        self.type_of = {eid: v["type"] for eid, v in self.entities.items()}
        self.name_of = {eid: v["name"] for eid, v in self.entities.items()}
        self.max_degree = max((len(v) for v in self.out.values()), default=1)
        self.type_dist = self._build_type_distance()

    def _build_type_distance(self):
        """类型级有向图：type(h) --relation--> type(t)，用于估计“还差几跳”。"""
        type_edges = defaultdict(set)
        for h, r, t in self.triples:
            th, tt = self.type_of.get(h), self.type_of.get(t)
            if th and tt:
                type_edges[th].add(tt)
        # 每个答案类型的 BFS 距离在查询时惰性计算
        return type_edges

    def type_distance(self, from_type, answer_type):
        if from_type == answer_type:
            return 0
        if not hasattr(self, "_dist_cache"):
            self._dist_cache = {}
        key = answer_type
        if key not in self._dist_cache:
            # 反向 BFS：从答案类型出发，沿类型图的反向边求到各类型的距离
            rev = defaultdict(set)
            for u, vs in self.type_dist.items():
                for v in vs:
                    rev[v].add(u)
            dist = {answer_type: 0}
            frontier = [answer_type]
            d = 0
            while frontier:
                d += 1
                nxt = []
                for u in frontier:
                    for v in rev[u]:
                        if v not in dist:
                            dist[v] = d
                            nxt.append(v)
                frontier = nxt
            self._dist_cache[key] = dist
        return self._dist_cache[key].get(from_type, 99)

    def stats(self):
        types = defaultdict(int)
        for t in self.type_of.values():
            types[t] += 1
        return {
            "entities": len(self.entities),
            "triples": len(self.triples),
            "relations": len(self.rel_count),
            "types": dict(types),
            "max_degree": self.max_degree,
        }

    # ---------- 实体识别：从中文问题中匹配论文标题 / 作者名 ----------
    def resolve_question(self, question):
        """返回 (start_entity, answer_type) 或 (None, None)。

        问题里通常包含完整论文标题（《...》）或作者名；优先匹配最长标题。
        """
        candidates = []
        for eid, ent in self.entities.items():
            name = ent["name"]
            if not name:
                continue
            # 论文标题可能很长，作者名较短；只匹配问题中真实出现的
            if name in question:
                candidates.append((len(name), eid, ent["type"]))
        if not candidates:
            return None, None
        candidates.sort(reverse=True)
        _, start, _ = candidates[0]
        answer_type = self._answer_type_from_question(question)
        return start, answer_type

    @staticmethod
    def _answer_type_from_question(q):
        if "哪个大洲" in q or "哪个洲" in q or "什么洲" in q:
            return "大洲"
        if "哪个国家" in q:
            return "国家"
        if any(k in q for k in ("哪个机构", "什么机构", "哪家单位", "哪个单位", "什么单位")):
            return "机构"
        if any(k in q for k in ("哪个刊物", "什么刊物", "哪本期刊", "哪个会议",
                                "发表在哪里", "发表在什么地方", "发表在")):
            return "刊物"
        if "出版商" in q or "出版社" in q or "出版方" in q:
            return "出版商"
        return None
