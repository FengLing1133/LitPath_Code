# -*- coding: utf-8 -*-
"""从知识图谱补充论文证据数据（结构化事实，用于证据校验）。"""
import json
from collections import defaultdict
from pathlib import Path

BASE = Path(__file__).resolve().parent
DATA = BASE


def main():
    kg = json.loads((DATA / "kg.json").read_text(encoding="utf-8"))
    papers = json.loads((DATA / "papers.json").read_text(encoding="utf-8"))
    ents = kg["entities"]
    triples = [tuple(t) for t in kg["triples"]]
    out = defaultdict(list)
    for h, r, t in triples:
        out[(h, r)].append(t)

    def one(e, r):
        ts = out.get((e, r), [])
        return ts[0] if len(ts) == 1 else None

    # 全局机构 -> 国家
    institution_country = {}
    for iid, e in ents.items():
        if e["type"] != "机构":
            continue
        cid = one(iid, "位于国家")
        if cid:
            institution_country[e["name"]] = ents.get(cid, {}).get("name", "")

    evidence = {}
    for pid, meta in papers.items():
        authors = out.get((pid, "作者"), [])
        author_affiliations = {}
        affiliations, countries = [], []
        for aid in authors:
            iid = one(aid, "所属机构")
            aname = ents.get(aid, {}).get("name", "")
            if not iid:
                continue
            cid = one(iid, "位于国家")
            inst_name = ents.get(iid, {}).get("name", "")
            country_name = ents.get(cid, {}).get("name", "") if cid else ""
            author_affiliations[aname] = {"institution": inst_name, "country": country_name}
            affiliations.append({"author": aname, "institution": inst_name, "country": country_name})
            if country_name and country_name not in countries:
                countries.append(country_name)
        corr = one(pid, "通讯作者")
        first = one(pid, "第一作者")
        cited = one(pid, "高被引参考文献")
        refs = out.get((pid, "引用"), [])
        evidence[pid] = {
            "id": pid,
            "title": meta.get("title", ""),
            "year": meta.get("year"),
            "cites": meta.get("cites"),
            "abstract": meta.get("abstract", ""),
            "venue": meta.get("venue", ""),
            "publisher": meta.get("publisher", ""),
            "topic": meta.get("topic", ""),
            "authors": [ents.get(a, {}).get("name", "") for a in authors],
            "corresponding_author": ents.get(corr, {}).get("name", "") if corr else "",
            "first_author": ents.get(first, {}).get("name", "") if first else "",
            "author_affiliations": author_affiliations,
            "affiliations": affiliations,
            "countries": countries,
            "cited_paper_id": cited,
            "cited_paper_title": ents.get(cited, {}).get("name", "") if cited else "",
            "reference_ids": refs,
            "reference_titles": [ents.get(x, {}).get("name", "") for x in refs],
        }
    (DATA / "papers_evidence.json").write_text(
        json.dumps(evidence, ensure_ascii=False, indent=1), encoding="utf-8")
    (DATA / "institution_country.json").write_text(
        json.dumps(institution_country, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"写入 {len(evidence)} 篇证据；{len(institution_country)} 个机构-国家映射")


if __name__ == "__main__":
    main()