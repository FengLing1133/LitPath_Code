# LitPath · 智研问答（源代码仓库）

面向学术知识图谱的可信多跳问答系统源代码。包含**搜索—校准—校验**三层实现与 Flask 前端。

> 本仓库只放源代码。论文、DEMO 视频、截图、实验报告与生成的数据文件不在此仓库中。
> 运行前需要先按下面步骤用 OpenAlex 构建数据（`data/*.json` 已加入 `.gitignore`）。

## 目录结构

```
LitPath_源代码/
├── backend/
│   ├── app.py            # Flask 服务与 API
│   ├── pipeline.py       # 问题 → 搜索 → 校准 → 校验 → 决策
│   ├── kg.py             # 知识图谱加载 / 实体识别 / 类型距离
│   ├── intent.py         # 关系线索解析 + 类型图补全
│   ├── search.py         # BFS/A*/MCTS/GA/规则/分类器/语义/混合
│   ├── calibration.py    # 置信校准 + ECE / Brier / risk-coverage
│   ├── verification.py   # 证据检索 + 对比式重排 + 结构化事实核验
│   └── llm.py            # 可选 DeepSeek 路径核验/解释
├── frontend/index.html   # 单页前端
├── data/
│   ├── build_dataset.py  # OpenAlex 抓取 + KG + 问答集
│   ├── augment_evidence.py
│   └── build_paraphrase.py
├── experiments/          # 评测/消融/预算/LLM 实验脚本
├── requirements.txt
├── 运行系统.bat
└── .env.example
```

## 环境

- Python 3.10
- 安装依赖：

```bat
pip install -r requirements.txt
```

## 构建数据（首次运行必须）

```bat
python data\build_dataset.py
python data\augment_evidence.py
python data\build_paraphrase.py
```

脚本会在 `data/` 下生成 `kg.json`、`papers.json`、`papers_evidence.json`、`qa_*.json` 等文件。
`build_dataset.py` 需要访问 OpenAlex API；数据规模约 337 篇论文、2681 个实体、15574 条三元组。

## 运行系统

双击 `运行系统.bat`，或：

```bat
python -X utf8 backend\app.py
```

浏览器打开 http://127.0.0.1:5001
接口：`/api/stats`、`/api/examples`、`/api/ask`、`/api/health`。

`/api/ask` 示例：

```json
{"question": "论文《...》的通讯作者所在机构位于哪个国家？", "budget": 25, "use_llm": false}
```

## 可选 LLM

复制 `.env.example` 为 `.env`，填入 DeepSeek key（`.env` 已被 `.gitignore` 忽略）：

```
DEEPSEEK_API_KEY=...
DEEPSEEK_BASE_URL=https://api.deepseek.com/v1
DEEPSEEK_MODEL=deepseek-flash
```

不配置 key 时系统自动使用纯离线模式。

## 复现实验

```bat
python experiments\run_benchmark.py
python experiments\eval_phase2.py
python experiments\run_ablations.py
python experiments\budget_sweep.py
python experiments\eval_llm.py
```

实验输出写到 `results/`（该目录不提交）。

## 说明

- 代码为个人独立实现，数据来自 OpenAlex。
- 生成的数据、论文、DEMO、截图均不进入本仓库。
- 本仓库不包含任何密钥；请勿把 `.env` 提交到 GitHub。