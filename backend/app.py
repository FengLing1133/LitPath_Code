# -*- coding: utf-8 -*-
"""LitPath 后端服务：Flask API + 前端页面。"""
import argparse
import json
import threading
import webbrowser
from pathlib import Path

from flask import Flask, jsonify, request, send_from_directory

from pipeline import LitPathSystem

BASE = Path(__file__).resolve().parent.parent
FRONTEND = BASE / "frontend"

app = Flask(__name__, static_folder=str(FRONTEND), static_url_path="/static")
app.config["JSON_AS_ASCII"] = False

print("[LitPath] 正在加载系统 ...", flush=True)
SYSTEM = LitPathSystem()


@app.route("/")
def index():
    return send_from_directory(FRONTEND, "index.html")


@app.route("/api/stats")
def api_stats():
    return jsonify({
        "ok": True,
        "kg": SYSTEM.kg_stats,
        "papers": SYSTEM.kg_stats["types"].get("论文", 0),
        "qa_total": len(SYSTEM.dev) + len(SYSTEM.test),
        "qa_dev": len(SYSTEM.dev),
        "qa_test": len(SYSTEM.test),
        "init_ms": round(SYSTEM.init_ms, 1),
        "phase": "第二阶段：搜索 + 置信校准 + 证据校验",
        "llm": {"enabled": bool(SYSTEM.llm.enabled), "model": SYSTEM.llm.model},
    })


@app.route("/api/examples")
def api_examples():
    return jsonify({
        "ok": True,
        "examples": [
            {
                "qid": q["qid"],
                "question": q["question"],
                "hops": q["hops"],
                "template": q["template"],
                "answer_type": q["answer_type"],
            }
            for q in SYSTEM.examples
        ],
    })


@app.route("/api/ask", methods=["POST"])
def api_ask():
    data = request.get_json(silent=True) or {}
    question = (data.get("question") or "").strip()
    qid = data.get("qid")
    gold = None
    if qid:
        for q in SYSTEM.examples:
            if q["qid"] == qid:
                question = q["question"]
                gold = q["gold"]
                break
    if not question:
        return jsonify({"ok": False, "error": "问题为空"}), 400
    try:
        budget = int(data.get("budget", 25))
        budget = max(1, min(25, budget))
        use_llm = bool(data.get("use_llm", False))
        result = SYSTEM.ask(question, gold=gold, budget=budget, use_llm=use_llm)
    except Exception as e:  # 保证前端能显示错误而不是 500
        return jsonify({"ok": False, "error": f"推理异常：{e}"}), 500
    return jsonify(result)


@app.route("/api/health")
def api_health():
    return jsonify({"ok": True, "phase": 2})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=5001)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    if not args.no_browser:
        threading.Timer(1.5, lambda: webbrowser.open(f"http://127.0.0.1:{args.port}")).start()
    app.run(host="127.0.0.1", port=args.port, debug=False, use_reloader=False)
