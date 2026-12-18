# -*- coding: utf-8 -*-
"""LitPath 数据集构建：从 OpenAlex 抓取 AI 领域论文元数据，构建学术知识图谱与多跳问答集。

运行（Anaconda Python）：
    python data/build_dataset.py

输出：
    data/kg.json      实体 / 关系 / 三元组
    data/papers.json  论文元数据（标题、摘要、作者、机构、刊物等，供证据检索）
    data/qa_all.json  全部问答
    data/qa_dev.json  验证集
    data/qa_test.json 测试集
    data/stats.json   统计信息
"""
import json
import random
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

import requests

BASE = Path(__file__).resolve().parent
DATA = BASE

API = "https://api.openalex.org/works"
MAILTO = "litpath.student@example.com"   # OpenAlex polite pool

# 只取 AI 子领域（OpenAlex subfield 1702 = Artificial Intelligence）
FILTER = "primary_topic.subfield.id:1702,has_abstract:true,publication_year:2018-2024"
SELECT = ("id,doi,title,publication_year,cited_by_count,authorships,primary_topic,"
          "primary_location,referenced_works,abstract_inverted_index")

COUNTRY_NAME = {
    "US": "美国", "CN": "中国", "GB": "英国", "DE": "德国", "FR": "法国", "CA": "加拿大",
    "JP": "日本", "KR": "韩国", "IN": "印度", "SG": "新加坡", "AU": "澳大利亚",
    "NL": "荷兰", "CH": "瑞士", "IT": "意大利", "ES": "西班牙", "SE": "瑞典",
    "IL": "以色列", "BR": "巴西", "AT": "奥地利", "BE": "比利时", "DK": "丹麦",
    "FI": "芬兰", "NO": "挪威", "PL": "波兰", "PT": "葡萄牙", "RU": "俄罗斯",
    "TW": "中国台湾", "HK": "中国香港", "IE": "爱尔兰", "NZ": "新西兰",
    "MX": "墨西哥", "ZA": "南非", "TR": "土耳其", "IR": "伊朗", "PK": "巴基斯坦",
    "MY": "马来西亚", "TH": "泰国", "VN": "越南", "ID": "印度尼西亚", "PH": "菲律宾",
}
CONTINENT = {
    "北美洲": ["US", "CA", "MX"],
    "亚洲": ["CN", "JP", "KR", "IN", "SG", "IL", "TR", "IR", "PK", "MY", "TH", "VN", "ID", "PH", "TW", "HK"],
    "欧洲": ["GB", "DE", "FR", "NL", "CH", "IT", "ES", "SE", "AT", "BE", "DK", "FI", "NO", "PL", "PT", "RU", "IE"],
    "大洋洲": ["AU", "NZ"],
    "南美洲": ["BR"],
    "非洲": ["ZA"],
}
CODE2CONT = {c: cont for cont, cs in CONTINENT.items() for c in cs}


def slog(msg):
    print(msg, flush=True)


def fetch_works(pages=2, per_page=200):
    works = []
    for page in range(1, pages + 1):
        params = {"filter": FILTER, "sort": "cited_by_count:desc", "per-page": per_page,
                  "page": page, "select": SELECT, "mailto": MAILTO}
        for attempt in range(3):
            try:
                r = requests.get(API, params=params, timeout=40)
                r.raise_for_status()
                js = r.json()
                works.extend(js.get("results", []))
                slog(f"  page {page}: {len(js.get('results', []))} works (total {js['meta']['count']:,})")
                break
            except Exception as e:
                slog(f"  page {page} 失败（{e}），重试 {attempt+1}/3")
                time.sleep(2)
        time.sleep(0.3)
    return works


def abstract_of(inv):
    if not inv:
        return ""
    pos = {}
    for word, idxs in inv.items():
        for i in idxs:
            pos[int(i)] = word
    return " ".join(pos[i] for i in sorted(pos))


def etype(eid):
    return eid.split(":", 1)[0]


def build(works):
    entities = {}
    triples = set()
    papers_meta = {}
    author_inst_counter = defaultdict(Counter)

    # 第一遍：论文 / 作者 / 机构 / 刊物 / 主题
    paper_rows = []
    for w in works:
        title = (w.get("title") or "").strip()
        if not title or not w.get("authorships") or not w.get("primary_location"):
            continue
        src = (w.get("primary_location") or {}).get("source") or {}
        if not src.get("id") or not src.get("display_name"):
            continue
        topic = w.get("primary_topic") or {}
        if not (topic.get("id") and topic.get("display_name") and topic.get("subfield") and topic.get("field")):
            continue
        authors = []
        for au in w["authorships"]:
            a = au.get("author") or {}
            if not a.get("id") or not a.get("display_name"):
                continue
            insts = [i for i in (au.get("institutions") or []) if i.get("id") and i.get("display_name")]
            if not insts:
                continue
            authors.append({
                "id": "A:" + a["id"].split("/")[-1],
                "name": a["display_name"],
                "is_corresponding": bool(au.get("is_corresponding")),
                "institutions": [{"id": "I:" + i["id"].split("/")[-1], "name": i["display_name"],
                                  "country": i.get("country_code")} for i in insts],
            })
        if not authors:
            continue
        corr = next((a for a in authors if a["is_corresponding"]), authors[0])
        paper_rows.append({
            "id": "P:" + w["id"].split("/")[-1],
            "title": title,
            "year": w.get("publication_year"),
            "cites": w.get("cited_by_count") or 0,
            "abstract": abstract_of(w.get("abstract_inverted_index")),
            "venue": {"id": "V:" + src["id"].split("/")[-1], "name": src["display_name"],
                      "publisher": (src.get("publisher") or "").strip()},
            "topic": {"id": "T:" + topic["id"].split("/")[-1], "name": topic["display_name"],
                      "subfield": {"id": "Sub:" + topic["subfield"]["id"].split("/")[-1],
                                   "name": topic["subfield"]["display_name"],
                                   "field": {"id": "F:" + topic["field"]["id"].split("/")[-1],
                                             "name": topic["field"]["display_name"]}}},
            "authors": authors,
            "corresponding": corr["id"],
            "first_author": authors[0]["id"],
            "references": ["P:" + x.split("/")[-1] for x in (w.get("referenced_works") or [])],
        })

    # 论文字段去重标题（避免问题歧义）
    title_count = Counter(p["title"].lower() for p in paper_rows)
    paper_rows = [p for p in paper_rows if title_count[p["title"].lower()] == 1]

    # 作者主机构 = 语料内出现次数最多的机构
    for p in paper_rows:
        for a in p["authors"]:
            for inst in a["institutions"]:
                author_inst_counter[a["id"]][inst["id"]] += 1
    author_primary_inst = {aid: c.most_common(1)[0][0] for aid, c in author_inst_counter.items()}
    inst_name = {}
    for p in paper_rows:
        for a in p["authors"]:
            for inst in a["institutions"]:
                inst_name[inst["id"]] = inst
    author_name = {}
    for p in paper_rows:
        for a in p["authors"]:
            author_name[a["id"]] = a["name"]

    # 实体与三元组
    def add_entity(eid, etype_name, name, **kw):
        if eid not in entities:
            entities[eid] = {"id": eid, "type": etype_name, "name": name, **kw}

    def add_triple(h, r, t):
        triples.add((h, r, t))

    for p in paper_rows:
        pid = p["id"]
        add_entity(pid, "论文", p["title"], year=p["year"], cites=p["cites"])
        vid = p["venue"]["id"]
        add_entity(vid, "刊物", p["venue"]["name"])
        add_triple(pid, "发表于", vid)
        add_triple(vid, "收录论文", pid)
        pub = p["venue"]["publisher"]
        if pub:
            pubid = "Pub:" + pub
            add_entity(pubid, "出版商", pub)
            add_triple(vid, "出版商", pubid)
            add_triple(pubid, "出版刊物", vid)
        t = p["topic"]
        tid, sid, fid = t["id"], t["subfield"]["id"], t["subfield"]["field"]["id"]
        add_entity(tid, "主题", t["name"])
        add_entity(sid, "子领域", t["subfield"]["name"])
        add_entity(fid, "领域", t["subfield"]["field"]["name"])
        add_triple(pid, "研究主题", tid)
        add_triple(tid, "主题论文", pid)
        add_triple(tid, "属于子领域", sid)
        add_triple(sid, "包含主题", tid)
        add_triple(sid, "属于领域", fid)
        add_triple(fid, "包含子领域", sid)
        for a in p["authors"]:
            aid = a["id"]
            add_entity(aid, "作者", a["name"])
            add_triple(pid, "作者", aid)
            add_triple(aid, "撰写", pid)
            if aid == p["corresponding"]:
                add_triple(pid, "通讯作者", aid)
                add_triple(aid, "通讯论文", pid)
            if aid == p["first_author"]:
                add_triple(pid, "第一作者", aid)
                add_triple(aid, "第一作者论文", pid)
        # 作者主机构
        for aid in {a["id"] for a in p["authors"]}:
            inst = inst_name.get(author_primary_inst[aid])
            if not inst:
                continue
            iid = inst["id"]
            add_entity(iid, "机构", inst["name"])
            add_triple(aid, "所属机构", iid)
            add_triple(iid, "成员", aid)
            cc = (inst.get("country") or "").upper()
            if cc in COUNTRY_NAME:
                cid = "C:" + cc
                add_entity(cid, "国家", COUNTRY_NAME[cc])
                add_triple(iid, "位于国家", cid)
                add_triple(cid, "包含机构", iid)
                cont = CODE2CONT.get(cc)
                if cont:
                    contid = "Cont:" + cont
                    add_entity(contid, "大洲", cont)
                    add_triple(cid, "位于大洲", contid)
                    add_triple(contid, "包含国家", cid)

    # 引用（仅保留语料内引用，双向）
    paper_ids = {p["id"] for p in paper_rows}
    for p in paper_rows:
        for ref in p["references"]:
            if ref in paper_ids and ref != p["id"]:
                add_triple(p["id"], "引用", ref)
                add_triple(ref, "被引用", p["id"])

    # 高被引参考文献：每篇论文指向其语料内被引次数最高的一篇参考文献（函数关系）
    paper_by_id = {p["id"]: p for p in paper_rows}
    for p in paper_rows:
        refs = [r for r in p["references"] if r in paper_ids and r != p["id"]]
        if not refs:
            continue
        best = max(refs, key=lambda r: paper_by_id[r]["cites"])
        add_triple(p["id"], "高被引参考文献", best)
        add_triple(best, "高被引引用论文", p["id"])

    # papers.json（证据检索用）
    for p in paper_rows:
        papers_meta[p["id"]] = {
            "id": p["id"], "title": p["title"], "year": p["year"], "cites": p["cites"],
            "abstract": p["abstract"], "venue": p["venue"]["name"],
            "publisher": p["venue"]["publisher"], "topic": p["topic"]["name"],
            "authors": [{"id": a["id"], "name": a["name"]} for a in p["authors"]],
            "corresponding": p["corresponding"],
        }
    return entities, triples, papers_meta


def build_qa(entities, triples, rng):
    out = defaultdict(list)  # relation -> {entity: [targets]}
    for h, r, t in triples:
        out[(h, r)].append(t)

    def one(e, r):
        ts = out.get((e, r), [])
        return ts[0] if len(ts) == 1 else None

    def path_exists_unique(start, steps):
        """沿关系链行走，要求每一步唯一；返回 [(关系, 实体), ...] 或 None"""
        cur = start
        path = []
        for r in steps:
            nxt = one(cur, r)
            if nxt is None:
                return None
            path.append((r, nxt))
            cur = nxt
        return path

    papers = [e for e, v in entities.items() if v["type"] == "论文"]
    authors = [e for e, v in entities.items() if v["type"] == "作者"]
    author_name_count = Counter(entities[a]["name"] for a in authors)
    unique_authors = [a for a in authors if author_name_count[entities[a]["name"]] == 1]

    templates = []

    def add(qid_prefix, start, start_type, answer_type, steps, question, template):
        path = path_exists_unique(start, steps)
        if not path:
            return
        gold = path[-1][1]
        if not gold or gold == start:
            return
        if entities.get(gold, {}).get("type") != answer_type:
            return
        templates.append({
            "qid": "", "question": question, "start": start, "start_type": start_type,
            "answer_type": answer_type, "hops": len(steps), "gold": gold,
            "gold_path": [[r, e] for r, e in path], "template": template,
        })

    # 论文类模板
    for pid in papers:
        title = entities[pid]["name"]
        if len(title) > 90:
            continue
        add("T1", pid, "论文", "机构", ["通讯作者", "所属机构"],
            f"论文《{title}》的通讯作者属于哪个机构？", "论文-通讯作者-机构")
        add("T2", pid, "论文", "国家", ["通讯作者", "所属机构", "位于国家"],
            f"论文《{title}》的通讯作者所在机构位于哪个国家？", "论文-通讯作者-机构-国家")
        add("T3", pid, "论文", "大洲", ["通讯作者", "所属机构", "位于国家", "位于大洲"],
            f"论文《{title}》的通讯作者所在机构所在国家位于哪个大洲？", "论文-通讯作者-机构-国家-大洲")
        add("T6", pid, "论文", "出版商", ["发表于", "出版商"],
            f"论文《{title}》发表刊物的出版商是谁？", "论文-刊物-出版商")
        add("T9", pid, "论文", "国家", ["第一作者", "所属机构", "位于国家"],
            f"论文《{title}》的第一作者所在机构位于哪个国家？", "论文-第一作者-机构-国家")
        add("T10", pid, "论文", "大洲", ["第一作者", "所属机构", "位于国家", "位于大洲"],
            f"论文《{title}》的第一作者所在机构所在国家位于哪个大洲？", "论文-第一作者-机构-国家-大洲")
        add("T11", pid, "论文", "刊物", ["高被引参考文献", "发表于"],
            f"论文《{title}》引用的论文中被引次数最高的一篇发表在哪个刊物？",
            "论文-高被引参考文献-刊物")
        add("T12", pid, "论文", "国家", ["高被引参考文献", "通讯作者", "所属机构", "位于国家"],
            f"论文《{title}》引用的论文中被引次数最高的一篇，其通讯作者所在机构位于哪个国家？",
            "论文-高被引参考文献-论文-通讯作者-机构-国家")

    # 作者类模板
    for aid in unique_authors:
        name = entities[aid]["name"]
        add("T7", aid, "作者", "大洲", ["所属机构", "位于国家", "位于大洲"],
            f"作者{name}所在机构所在国家位于哪个大洲？", "作者-机构-国家-大洲")
        add("T8", aid, "作者", "国家", ["所属机构", "位于国家"],
            f"作者{name}所在机构位于哪个国家？", "作者-机构-国家")

    # 去重、按模板与跳数分层抽样
    seen = set()
    uniq = []
    for q in templates:
        key = (q["question"], q["gold"])
        if key in seen:
            continue
        seen.add(key)
        uniq.append(q)
    by_tpl = defaultdict(list)
    for q in uniq:
        by_tpl[q["template"]].append(q)
    sampled = []
    for tpl, qs in by_tpl.items():
        rng.shuffle(qs)
        take = min(len(qs), 40)
        sampled.extend(qs[:take])
    rng.shuffle(sampled)
    for i, q in enumerate(sampled):
        q["qid"] = f"Q{i+1:03d}"
    dev_n = max(1, int(len(sampled) * 0.25))
    dev = sampled[:dev_n]
    test = sampled[dev_n:]
    return sampled, dev, test


def main():
    slog("=" * 70)
    slog("LitPath 数据集构建：OpenAlex AI 论文 → 学术知识图谱 → 多跳问答")
    slog("=" * 70)
    works = fetch_works(pages=2, per_page=200)
    slog(f"[1] 抓取论文 {len(works)} 篇")
    entities, triples, papers_meta = build(works)
    slog(f"[2] 知识图谱：{len(entities)} 个实体，{len(triples)} 条三元组")
    type_count = Counter(v["type"] for v in entities.values())
    slog("    实体分布：" + json.dumps(dict(type_count), ensure_ascii=False))
    rel_count = Counter(r for _, r, _ in triples)
    slog("    关系分布：" + json.dumps(dict(rel_count), ensure_ascii=False))

    rng = random.Random(20261218)
    allq, dev, test = build_qa(entities, triples, rng)
    slog(f"[3] 问答集：{len(allq)} 题（dev {len(dev)} / test {len(test)}）")
    hop_count = Counter(q["hops"] for q in allq)
    tpl_count = Counter(q["template"] for q in allq)
    slog("    跳数分布：" + json.dumps(dict(sorted(hop_count.items())), ensure_ascii=False))
    slog("    模板分布：" + json.dumps(dict(tpl_count), ensure_ascii=False))

    DATA.mkdir(parents=True, exist_ok=True)
    kg = {"entities": entities, "triples": [list(t) for t in sorted(triples)]}
    (DATA / "kg.json").write_text(json.dumps(kg, ensure_ascii=False, indent=1), encoding="utf-8")
    (DATA / "papers.json").write_text(json.dumps(papers_meta, ensure_ascii=False, indent=1), encoding="utf-8")
    (DATA / "qa_all.json").write_text(json.dumps(allq, ensure_ascii=False, indent=1), encoding="utf-8")
    (DATA / "qa_dev.json").write_text(json.dumps(dev, ensure_ascii=False, indent=1), encoding="utf-8")
    (DATA / "qa_test.json").write_text(json.dumps(test, ensure_ascii=False, indent=1), encoding="utf-8")
    stats = {
        "papers": type_count.get("论文", 0),
        "entities": len(entities),
        "triples": len(triples),
        "entity_types": dict(type_count),
        "relation_types": dict(rel_count),
        "qa_total": len(allq),
        "qa_dev": len(dev),
        "qa_test": len(test),
        "qa_hops": dict(sorted(hop_count.items())),
        "qa_templates": dict(tpl_count),
    }
    (DATA / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=1), encoding="utf-8")
    slog("[4] 已写入 data/*.json")
    slog(json.dumps(stats, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
