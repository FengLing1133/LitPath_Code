# -*- coding: utf-8 -*-
"""基于模板测试集生成“同义改写”测试集，并校验解析+补全的准确率。"""
import json
import random
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE.parent / "backend"))

from intent import complete_plan, parse_plan
from kg import KnowledgeGraph

DATA = BASE

TEMPLATES = {
    "论文-通讯作者-机构":
        "《{title}》的通讯作者来自哪家单位？",
    "论文-通讯作者-机构-国家":
        "《{title}》的通讯作者来自哪个国家？",
    "论文-通讯作者-机构-国家-大洲":
        "《{title}》的通讯作者所在国家在哪个洲？",
    "论文-第一作者-机构-国家":
        "《{title}》的第一作者来自哪个国家？",
    "论文-第一作者-机构-国家-大洲":
        "《{title}》的第一作者所在国家在哪个洲？",
    "论文-高被引参考文献-刊物":
        "《{title}》引用最多的工作发表在哪里？",
    "论文-高被引参考文献-论文-通讯作者-机构-国家":
        "《{title}》引用最多的工作，其通讯作者来自哪个国家？",
    "作者-机构-国家":
        "作者{name}的单位在哪个国家？",
    "作者-机构-国家-大洲":
        "作者{name}的单位所在国家在哪个洲？",
}


def make(src_name, out_name, kg):
    qa = json.loads((DATA / src_name).read_text(encoding="utf-8"))
    out = []
    for q in qa:
        tpl = q["template"]
        if tpl not in TEMPLATES:
            continue
        name = kg.name_of.get(q["start"], "")
        text = TEMPLATES[tpl].format(title=name, name=name)
        item = dict(q)
        item["question"] = text
        item["qid"] = "P" + q["qid"]
        item["source_qid"] = q["qid"]
        out.append(item)
    # 校验：解析 + 补全
    ok = 0
    for q in out:
        start, atype = kg.resolve_question(q["question"])
        plan = parse_plan(q["question"])
        full = complete_plan(kg, kg.type_of.get(start), atype, plan)
        gold = [r for r, _ in q["gold_path"]]
        ok += (start == q["start"] and atype == q["answer_type"] and full == gold)
    (DATA / out_name).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{out_name}: {len(out)} 题，解析+补全准确率 {ok}/{len(out)} = {ok/len(out):.1%}")
    return out


def main():
    kg = KnowledgeGraph()
    make("qa_dev.json", "qa_para_dev.json", kg)
    make("qa_test.json", "qa_para_test.json", kg)


if __name__ == "__main__":
    main()