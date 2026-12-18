# data 目录

本目录只保留数据构建脚本；生成的 JSON 数据不提交到 GitHub（体积与数据授权原因）。

首次运行按顺序执行：

```bat
python data\build_dataset.py
python data\augment_evidence.py
python data\build_paraphrase.py
```

生成文件：

- `kg.json`：知识图谱
- `papers.json`：论文元数据
- `papers_evidence.json`：证据库
- `institution_country.json`：机构—国家映射
- `qa_dev.json`、`qa_test.json`、`qa_all.json`：问答集
- `qa_para_dev.json`、`qa_para_test.json`：同义改写集
- `stats.json`：数据统计

如果已有数据文件，也可以直接放入本目录，无需重新抓取。