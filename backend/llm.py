# -*- coding: utf-8 -*-
"""DeepSeek（OpenAI 兼容）适配层：路径核验 + 自然语言解释。

Key 只从环境变量或本地 .env 读取，不写入代码 / README / 提交仓库。
"""
import hashlib
import json
import os
import re
import time
from pathlib import Path

import requests

BASE = Path(__file__).resolve().parent.parent
ENV_FILE = BASE / ".env"


def _load_env():
    if ENV_FILE.exists():
        for line in ENV_FILE.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip())


class DeepSeek:
    def __init__(self):
        _load_env()
        self.api_key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
        self.base_url = os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1").rstrip("/")
        self.model = os.environ.get("DEEPSEEK_MODEL", "deepseek-flash")
        self.enabled = bool(self.api_key)
        self.usage = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        self.cache = {}
        if not self.enabled:
            print("[LLM] 未配置 DEEPSEEK_API_KEY，使用离线模式", flush=True)

    # ---------------------------------------------------------------- 底层调用
    def _chat(self, system, user, max_tokens=300, temperature=0.1):
        if not self.enabled:
            return None
        key = hashlib.sha256((system + "\x00" + user + str(max_tokens)).encode("utf-8")).hexdigest()
        if key in self.cache:
            return self.cache[key]
        payload = {
            "model": self.model,
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user}],
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        last_err = None
        for attempt in range(3):
            try:
                r = requests.post(
                    self.base_url + "/chat/completions",
                    headers={"Authorization": "Bearer " + self.api_key,
                             "Content-Type": "application/json"},
                    json=payload, timeout=60,
                )
                if r.status_code == 200:
                    js = r.json()
                    content = js["choices"][0]["message"]["content"]
                    u = js.get("usage") or {}
                    self.usage["calls"] += 1
                    self.usage["prompt_tokens"] += int(u.get("prompt_tokens", 0))
                    self.usage["completion_tokens"] += int(u.get("completion_tokens", 0))
                    self.usage["total_tokens"] += int(u.get("total_tokens", 0))
                    if content and content.strip():
                        self.cache[key] = content
                    return content
                last_err = f"HTTP {r.status_code}: {r.text[:160]}"
                if r.status_code in (400, 401, 403):
                    break
            except Exception as e:
                last_err = f"{type(e).__name__}: {e}"
            time.sleep(1.2 * (attempt + 1))
        print(f"[LLM] 调用失败：{last_err}", flush=True)
        return None

    @staticmethod
    def _parse_json(text):
        if not text:
            return None
        text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.MULTILINE).strip()
        try:
            return json.loads(text)
        except Exception:
            m = re.search(r"\{.*\}", text, re.S)
            if m:
                try:
                    return json.loads(m.group(0))
                except Exception:
                    pass
        # 最后兜底：从文本里抽取三个字段
        sup = re.search(r'"supported"\s*:\s*(true|false)', text, re.I)
        score = re.search(r'"score"\s*:\s*([0-9]*\.?[0-9]+)', text)
        reason = re.search(r'"reason"\s*:\s*"([^"]*)"', text)
        if sup or score:
            return {
                "supported": (sup.group(1).lower() == "true") if sup else False,
                "score": float(score.group(1)) if score else 0.0,
                "reason": reason.group(1) if reason else "",
            }
        return None

    # ---------------------------------------------------------------- 能力
    def verify_path(self, question, triples, answer):
        """判断推理路径是否支持答案；返回 {supported, score, reason}。"""
        if not self.enabled:
            return None
        lines = [f"{i+1}. {h} -[{r}]-> {t}" for i, (h, r, t) in enumerate(triples)]
        system = ("你是严格的学术知识图谱问答核验器。只根据给定路径判断它是否支持答案，"
                  "不要引入路径之外的知识。关系语义：通讯作者=论文的通讯作者；第一作者=论文的第一作者；"
                  "高被引参考文献=该论文引用的论文中、在当前语料内被引次数最高的一篇；"
                  "位于大洲=国家所在的大洲。只输出 JSON，不要输出其他文字。")
        user = (f"问题：{question}\n\n推理路径：\n" + "\n".join(lines) +
                f"\n\n答案：{answer}\n\n"
                "请判断：这条路径能否推出该答案？输出 JSON："
                '{"supported": true/false, "score": 0到1的小数, "reason": "一句话理由"}')
        raw, js = None, None
        for _ in range(2):
            raw = self._chat(system, user, max_tokens=900, temperature=0.0)
            js = self._parse_json(raw)
            if js:
                break
        if not js:
            return {"supported": None, "score": None, "reason": "LLM 返回无法解析", "raw": raw}
        try:
            score = float(js.get("score", 0.0))
        except Exception:
            score = 0.0
        return {
            "supported": bool(js.get("supported")),
            "score": max(0.0, min(1.0, score)),
            "reason": str(js.get("reason", ""))[:200],
            "raw": raw,
        }

    def explain(self, question, triples, answer):
        """生成基于路径的中文解释。"""
        if not self.enabled:
            return None
        lines = [f"{i+1}. {h} -[{r}]-> {t}" for i, (h, r, t) in enumerate(triples)]
        system = ("你是学术问答系统的解释生成器。只能依据给定推理路径解释答案，"
                  "不得补充路径之外的事实。用 2-3 句中文。")
        user = (f"问题：{question}\n\n推理路径：\n" + "\n".join(lines) +
                f"\n\n答案：{answer}\n\n请给出简洁、可核验的中文解释。")
        return self._chat(system, user, max_tokens=420, temperature=0.2)

    def stats(self):
        return dict(self.usage)


if __name__ == "__main__":
    ds = DeepSeek()
    print("enabled:", ds.enabled, "model:", ds.model)
    if ds.enabled:
        triples = [("Self-Consistency Improves Chain of Thought Reasoning in Language Models", "通讯作者", "Xuezhi Wang"),
                   ("Xuezhi Wang", "所属机构", "Google (United States)"),
                   ("Google (United States)", "位于国家", "美国")]
        print(ds.verify_path("论文《Self-Consistency Improves Chain of Thought Reasoning in Language Models》的通讯作者所在机构位于哪个国家？",
                             triples, "美国"))
        print(ds.explain("论文《Self-Consistency Improves Chain of Thought Reasoning in Language Models》的通讯作者所在机构位于哪个国家？",
                         triples, "美国"))
        print("usage:", ds.stats())
