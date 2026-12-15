# 融合知识图谱的航运信息问答与多路召回 RAG 系统（轻量上线 + 后训练闭环版）

本项目在原有航运信息系统基础上重构为**零外部数据库、免登录直达、可长期免费部署上线**的轻量级 AI Agent / RAG 工程，聚焦 **航运知识图谱多路召回问答 + 航运新闻检索 + 模型后训练结构化输出对齐**。

## 核心架构

1. **并行三路召回 + RRF 融合 + BGE-Reranker 精排**：
   - **路 1 · 港口知识图谱**（`system/app01/services/port_kg.py`）：基于 `port_data.json`（3,322 条记录，5 类实体、4 类关系）构建零延迟内存图谱，支持中英文/UNLOCODE 归一化与只读等价 Cypher 生成（亦可选接 Neo4j）。
   - **路 2 · BM25 稀疏检索**（`system/app01/utils/bm25.py`）：预构建 `MixedLanguageBM25` 索引（覆盖 `320` 篇航运新闻 + `69` 篇维基权威航运事实百科，共 `1,500` 个语义块），服务启动秒级加载，精准命中船司、港口、运价指数及海事术语。
   - **路 3 · 持久化向量数据库**（`scripts/build_indices.py` + `news_store.py`）：基于 `BAAI/bge-m3` 构建 L2 归一化 `embeddings.npy`（`(1500, 1024)`，可选 FAISS），支持无字面关键词匹配的语义改写召回。
   - **融合与精排**（`hybrid_retriever.py`）：RRF（$k=60$）+ `BAAI/bge-reranker-v2-m3`（无 Key 自动降级 RRF），独立标注 `[图谱]`、`[百科N]` 与 `[新闻N]` 证据编号。
2. **结构化输出与校验自修复**（`structured_qa.py` + `schema.py`）：
   - 强制 Pydantic Schema（`answer`, `citations`, `entities`, `confidence`, `refusal`, `refusal_reason`），校验 `[图谱]`/`[百科N]`/`[新闻N]` 引用真实性、超阈值自动拒答、失败自修复 1 次；无 API Key 时自动进入检索演示降级模式。
3. **白盒追踪前端 & 防刷护栏**：
   - 免登录双 Tab 界面（智能问答 + 航运新闻），提供 `5` 类一键示例（含纯向量语义复杂召回）、`yyyy/mm/dd` 日期检索与`仅按日期检索`模式、引用直跳新闻/百科弹窗详情（`/api/facts/<fact_id>`）、可折叠多路召回耗时与得分追踪面板，内置滑动窗口 IP 限流。
4. **单卡 RTX 3090 后训练闭环**（`post_train/`）：
   - 分组零泄漏 SFT 数据构造、MS-SWIFT LoRA SFT、4 维确定性 RLVR 规则奖励 GRPO（`grpo_reward.py`）、vLLM 部署对接与 Base/SFT/GRPO 对比评测。

---

## 本地快速启动（独立 Conda 环境 `shipping-rag`）

```bash
conda create -n shipping-rag python=3.11 -y
conda activate shipping-rag
pip install -r system/requirements.txt

# 1. 可选：抓取最新航运新闻/权威海事百科并构建切片/BM25/向量索引（仓库已内置 320 篇新闻、69 篇海事百科与索引）
python scripts/crawl_shipping_news.py --target 320
python scripts/fetch_maritime_facts.py
# 如需重算 BGE-M3 向量库，先在 system/.env 配置 EMBEDDING_API_KEY
python scripts/build_indices.py

# 2. 启动 Web 服务
cd system
cp .env.example .env
python manage.py migrate
python manage.py runserver 0.0.0.0:8000
```

浏览器访问 `http://127.0.0.1:8000/` 即可体验。

## 免费云部署（Render / HF Spaces）

- 仓库已提供瘦身版 [system/Dockerfile](system/Dockerfile)（~180MB）与 [system/render.yaml](system/render.yaml)。
- Render 控制台连接仓库后选择 Blueprint（或手动设 Root Directory 为 `system`），配置 `OPENAI_API_KEY`（DeepSeek）及可选 `EMBEDDING_API_KEY` / `RERANK_API_KEY`（SiliconFlow）即可一键上线。

## RTX 3090 后训练与全量评测

- 后训练完整步骤见 [post_train/README.md](post_train/README.md)，完整检索与三阶段对比数据见 [eval/BENCHMARK_REPORT.md](eval/BENCHMARK_REPORT.md)（`N=66` 盲测集：`Base` `0.4879` → `DeepSeek API` `0.8545→1.0000` → **`SFT+GRPO v2` `1.0000`**）。
- 后续部署架构、更大参数量模型、Agent 扩展与高并发系统路线图见 [docs/ROADMAP.md](docs/ROADMAP.md)。
- 检索对比评测：
  ```bash
  python eval/build_retrieval_benchmark.py
  python eval/run_retrieval_eval.py
  ```
