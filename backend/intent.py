# -*- coding: utf-8 -*-
"""LitPath 问题解析：关系线索抽取 + 关系链补全（支持同义改写）。"""
from collections import defaultdict, deque


class QuestionParser:
    # 关键词 -> 关系名；同一关系只保留最早出现的位置
    CUES = [
        ("通讯作者", "通讯作者"),
        ("第一作者", "第一作者"),
        ("引用最多", "高被引参考文献"),
        ("引用次数最高", "高被引参考文献"),
        ("引用的论文", "高被引参考文献"),
        ("被引次数最高", "高被引参考文献"),
        ("参考文献", "高被引参考文献"),
        ("研究主题", "研究主题"),
        ("所属机构", "所属机构"),
        ("所在机构", "所属机构"),
        ("哪家单位", "所属机构"),
        ("哪个单位", "所属机构"),
        ("什么单位", "所属机构"),
        ("什么机构", "所属机构"),
        ("哪个机构", "所属机构"),
        ("单位", "所属机构"),
        ("发表于", "发表于"),
        ("发表在哪里", "发表于"),
        ("发表在什么地方", "发表于"),
        ("发表刊物", "发表于"),
        ("发表在", "发表于"),
        ("哪个刊物", "发表于"),
        ("什么刊物", "发表于"),
        ("刊物", "发表于"),
        ("期刊", "发表于"),
        ("会议", "发表于"),
        ("出版方", "出版商"),
        ("出版商", "出版商"),
        ("出版社", "出版商"),
        ("位于哪个大洲", "位于大洲"),
        ("哪个大洲", "位于大洲"),
        ("哪个洲", "位于大洲"),
        ("什么洲", "位于大洲"),
        ("大洲", "位于大洲"),
        ("位于哪个国家", "位于国家"),
        ("哪个国家", "位于国家"),
        ("国家", "位于国家"),
    ]

    def parse(self, question):
        found = []
        for cue, rel in self.CUES:
            pos = question.find(cue)
            if pos >= 0:
                found.append((pos, rel))
        best = {}
        for pos, rel in found:
            if rel not in best or pos < best[rel]:
                best[rel] = pos
        ordered = sorted(best.items(), key=lambda kv: kv[1])
        seq = []
        for rel, _ in ordered:
            if not seq or seq[-1] != rel:
                seq.append(rel)
        return seq


PARSER = QuestionParser()


def parse_plan(question):
    return PARSER.parse(question)


def complete_plan(kg, start_type, answer_type, plan):
    """把问句中抽到的部分关系链补全为可执行的关系序列。

    在“类型图”上做 BFS：状态 = (当前实体类型, 已匹配到的关系线索下标)，
    只有关系与下一个线索一致时才推进下标；允许插入线索之外的连接关系。
    """
    if not plan:
        return []
    # 类型图：type -> [(relation, type)]
    edges = defaultdict(list)
    seen = set()
    for h, r, t in kg.triples:
        th, tt = kg.type_of.get(h), kg.type_of.get(t)
        if not th or not tt or (th, r, tt) in seen:
            continue
        seen.add((th, r, tt))
        edges[th].append((r, tt))

    start = (start_type, 0)
    parent = {start: None}
    used = {}
    queue = deque([start])
    goal = (answer_type, len(plan))
    while queue:
        cur = queue.popleft()
        if cur == goal:
            seq = []
            node = cur
            while parent[node] is not None:
                seq.append(used[node])
                node = parent[node]
            return list(reversed(seq))
        ctype, idx = cur
        for rel, ntype in edges.get(ctype, []):
            nidx = idx + 1 if idx < len(plan) and rel == plan[idx] else idx
            nxt = (ntype, nidx)
            if nxt in parent:
                continue
            parent[nxt] = cur
            used[nxt] = rel
            queue.append(nxt)
    return plan  # 补全失败时退回解析结果


def plan_for(kg, q):
    """对一道题生成可执行的关系链：解析线索 → 类型图补全。"""
    start_type = kg.type_of.get(q["start"])
    return complete_plan(kg, start_type, q["answer_type"], parse_plan(q["question"]))
