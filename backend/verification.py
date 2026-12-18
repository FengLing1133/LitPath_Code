# -*- coding: utf-8 -*-
"""第二阶段：证据校验（检索 + 对比式重排 + 结构化事实核验）。"""
import json
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics.pairwise import cosine_similarity

DATA = Path(__file__).resolve().parent.parent / "data"


class EvidenceVerifier:
    def __init__(self, kg, evidence_path=None, top_k=5):
        self.kg = kg
        self.top_k = top_k
        self.papers = json.loads((Path(evidence_path) if evidence_path
                                  else DATA / "papers_evidence.json").read_text(encoding="utf-8"))
        self.institution_country = json.loads(
            (DATA / "institution_country.json").read_text(encoding="utf-8"))
        self.country_continent = {}
        for cid, ent in kg.entities.items():
            if ent["type"] != "国家":
                continue
            conts = [t for r, t in kg.out.get(cid, []) if r == "位于大洲"]
            if len(conts) == 1:
                self.country_continent[ent["name"]] = kg.name_of.get(conts[0], "")
        self.author_to_ids = {}
        for pid, p in self.papers.items():
            for name in p.get("authors", []):
                self.author_to_ids.setdefault(name, []).append(pid)
        self.ids = list(self.papers.keys())
        self.docs = [self._doc_text(self.papers[pid]) for pid in self.ids]
        self.name_to_ids = {}
        for pid, p in self.papers.items():
            self.name_to_ids.setdefault(p["title"], []).append(pid)
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english",
                                          min_df=1, sublinear_tf=True)
        self.matrix = self.vectorizer.fit_transform(self.docs)
        self.reranker = None

    @staticmethod
    def _doc_text(p):
        aff = " ".join(f"{a.get('author','')} {a.get('institution','')} {a.get('country','')}"
                       for a in p.get("affiliations", []))
        return " ".join(str(x) for x in [
            p.get("title", ""), p.get("abstract", ""), p.get("venue", ""),
            p.get("publisher", ""), p.get("topic", ""),
            " ".join(p.get("authors", [])), aff, " ".join(p.get("countries", [])),
        ] if x)

    # ---------------------------------------------------------------- 检索
    def _candidates(self, query, k=20):
        qv = self.vectorizer.transform([query])
        sims = cosine_similarity(qv, self.matrix).ravel()
        idx = np.argsort(-sims)[:k]
        return idx, sims

    @staticmethod
    def _pair_features(body_names, start_name, doc, cos):
        coverage = sum(1 for n in body_names if n and n in doc) / max(1, len(body_names))
        title_hit = 1.0 if start_name and start_name in doc else 0.0
        return [float(cos), coverage, title_hit]

    def _train_reranker(self, dev):
        X, y = [], []
        for q in dev:
            titles = [self.kg.name_of.get(q["start"], "")] + [
                self.kg.name_of.get(e, "") for _, e in q["gold_path"]]
            body = titles[:-1]
            gold_name = self.kg.name_of.get(q["gold"], "")
            idx, sims = self._candidates(" ".join(titles), k=20)
            for i in idx:
                doc = self.docs[i]
                positive = (gold_name and gold_name in doc) and \
                           (sum(1 for n in body if n and n in doc) / max(1, len(body)) >= 0.5)
                X.append(self._pair_features(body, titles[0], doc, sims[i]))
                y.append(1 if positive else 0)
        y = np.array(y)
        if y.sum() >= 5 and (len(y) - y.sum()) >= 5:
            self.reranker = LogisticRegression(class_weight="balanced", max_iter=400, random_state=0)
            self.reranker.fit(np.array(X), y)
            print(f"[Verifier] 对比式重排器训练完成：{len(y)} pair，正例 {int(y.sum())}")

    # ---------------------------------------------------------------- 事实核验
    def _match(self, p, head_name, rel, tail_name):
        if rel == "作者":
            return p["title"] == head_name and tail_name in p["authors"]
        if rel == "通讯作者":
            return p["title"] == head_name and tail_name == p.get("corresponding_author")
        if rel == "第一作者":
            return p["title"] == head_name and tail_name == p.get("first_author")
        if rel == "所属机构":
            aff = p.get("author_affiliations", {}).get(head_name)
            return bool(aff) and aff.get("institution") == tail_name
        if rel == "位于国家":
            if self.institution_country.get(head_name) == tail_name:
                return True
            return any(a.get("institution") == head_name and a.get("country") == tail_name
                       for a in p.get("affiliations", []))
        if rel == "位于大洲":
            return self.country_continent.get(head_name) == tail_name
        if rel == "发表于":
            return p["title"] == head_name and p.get("venue") == tail_name
        if rel == "出版商":
            return p.get("venue") == head_name and p.get("publisher") == tail_name
        if rel == "高被引参考文献":
            return p["title"] == head_name and (p.get("cited_paper_title") == tail_name
                                                or p.get("cited_paper_id") == tail_name)
        if rel == "引用":
            return p["title"] == head_name and (tail_name in p.get("reference_titles", [])
                                                or tail_name in p.get("reference_ids", []))
        if rel == "研究主题":
            return p["title"] == head_name and p.get("topic") == tail_name
        return False

    def verify(self, start_entity, plan, result):
        if result.answer is None:
            return {"support": 0.0, "answer_present": False, "entity_coverage": 0.0,
                    "evidence": [], "flagged": True, "reason": "搜索未找到答案"}
        start_name = self.kg.name_of.get(start_entity, "")
        path = result.path
        names = [self.kg.name_of.get(e, "") for _, e in path]
        answer_name = self.kg.name_of.get(result.answer, "")
        if not names or answer_name != names[-1]:
            return {"support": 0.0, "answer_present": False, "entity_coverage": 0.0,
                    "evidence": [], "flagged": True,
                    "reason": "答案与推理路径终点不一致，判定为不可信"}
        body = names[:-1] if names else []
        query = " ".join([start_name] + names + [answer_name])
        idx, sims = self._candidates(query, k=20)
        scored = []
        for i in idx:
            feats = self._pair_features(body, start_name, self.docs[i], sims[i])
            score = (float(self.reranker.predict_proba([feats])[0][1])
                     if self.reranker is not None
                     else 0.5 * feats[0] + 0.5 * feats[1])
            scored.append((score, i))
        scored.sort(key=lambda x: -x[0])
        top = scored[: self.top_k]

        # 实体链接：已知的起点论文 / 路径中出现的论文 / 起点作者论文，直接加入证据集
        known_ids = []
        start_type = self.kg.type_of.get(start_entity)
        if start_type == "论文" and start_entity in self.papers:
            known_ids.append(start_entity)
        elif start_type == "作者":
            known_ids.extend(self.author_to_ids.get(start_name, [])[:3])
        for _, ent in path:
            if self.kg.type_of.get(ent) == "论文" and ent in self.papers:
                known_ids.append(ent)
        top_papers = []
        seen = set()
        for pid in known_ids:
            if pid in seen:
                continue
            seen.add(pid)
            top_papers.append(self.papers[pid])
        for _, i in top:
            pid = self.ids[i]
            if pid in seen:
                continue
            seen.add(pid)
            top_papers.append(self.papers[pid])
        top_papers = top_papers[: max(self.top_k, 4)]

        matched_steps = 0
        head = start_name
        for rel, tail_id in path:
            tail = self.kg.name_of.get(tail_id, "")
            if any(self._match(p, head, rel, tail) for p in top_papers):
                matched_steps += 1
            head = tail
        support = matched_steps / max(1, len(path))
        answer_present = bool(answer_name and any(answer_name in self.docs[i] for _, i in top))
        evidence = []
        for _, i in top[:3]:
            p = self.papers[self.ids[i]]
            matched = []
            head = start_name
            for rel, tail_id in path:
                tail = self.kg.name_of.get(tail_id, "")
                if self._match(p, head, rel, tail):
                    matched.append(f"{head} -{rel}→ {tail}")
                head = tail
            abstract = p.get("abstract", "")
            evidence.append({
                "paper_id": self.ids[i],
                "title": p.get("title", ""),
                "year": p.get("year"),
                "venue": p.get("venue", ""),
                "snippet": (abstract[:220] + "…") if len(abstract) > 220 else abstract,
                "matched_entities": matched[:6],
            })
        return {
            "support": round(float(support), 3),
            "answer_present": answer_present,
            "entity_coverage": round(float(matched_steps / max(1, len(path))), 3),
            "evidence": evidence,
            "flagged": support < 0.6,
            "reason": "证据支持充分" if support >= 0.6 else "证据支持不足，建议拒答/补证",
        }
