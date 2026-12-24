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

- 仓库已提供瘦身版 [system/Dockerfile](system/Dockerfile)（~180MB）及根目录 Blueprint [render.yaml](render.yaml)（同步维护 [system/render.yaml](system/render.yaml)），默认单 Worker + 4 线程适配 Render Free 512MB 内存。
- Render 控制台连接仓库后选择 Blueprint（或手动设 Branch 为 `main`、Root Directory 为 `system`、Health Check Path 为 `/healthz`），配置 `OPENAI_API_KEY`（DeepSeek）及可选 `EMBEDDING_API_KEY` / `RERANK_API_KEY`（SiliconFlow）即可一键上线；未配置 API Key 时自动降级为只读多路检索摘要演示模式。

## RTX 3090 后训练与全量评测

- 后训练完整步骤见 [post_train/README.md](post_train/README.md)，完整检索与多阶段对比数据见 [eval/BENCHMARK_REPORT.md](eval/BENCHMARK_REPORT.md)：
  - `N=66` 常规盲测集：`Base (1.5B)` `48.8% (0.4879)` → `DeepSeek API` `0.8545→1.0000` → **`SFT+GRPO v2/v3 (1.5B & Qwen3-8B)` `100.0% (1.0000)`**；
  - `N=60` 高难度对抗压测集：`Base (1.5B)` `0.0%` → `DeepSeek API (优化版)` `66.7% (0.9167)` → `SFT+GRPO v3 (1.5B)` `75.0% (0.8275)` → **`SFT+GRPO v3 (Qwen3-8B, 非思考 QLoRA)` `96.7% (0.9917)`**（其中长三源综合 `26.7%→93.3%`，防引用注入与强干扰拒答均达 `100.0%`），并已通过 `swift deploy` + 动态 `/v1/models` 探测实测接入本地 Django 前端。
- 检索对比评测：
  ```bash
  python eval/build_retrieval_benchmark.py
  python eval/run_retrieval_eval.py
  ```

## 未来可改进路线（奥卡姆剃刀演进原则）

本项目坚持“**如无必要，勿增实体**”：每一项新增模块都锚定已观测的真实瓶颈与明确触发前提，避免过度设计。完整分析与取舍理由见 [docs/ROADMAP.md](docs/ROADMAP.md)。

| 优先级 | 演进方向 | 当前进展 / 瓶颈 | 最小必要方案 | 触发前提 |
| :---: | :--- | :--- | :--- | :--- |
| **P0** | **部署上线方式** | 本地 3090 `swift deploy`（`shipping-agent-qwen3-8b`）动态接入已跑通；推进 Render 公网 Demo | 阶段 1 免费轻量云 Demo（Render）；阶段 2 主/备模型路由（本地微调模型优先，超时降级 DeepSeek API）；阶段 3 Docker Compose + `/healthz` | 需要对外在线体验或本地微调模型常驻高可用 |
| **P1** | **模型规模与公开基准评测** | `Qwen3-8B` 扩参已将 `N=60` 对抗总通过率从 `75.0%` 提至 **`96.7% (0.9917)`** | 补充 **`IFEval`**（格式/指令）、**`RGB`**（噪声鲁棒/拒答）、**`ALCE`**（引用忠实度）防遗忘抽检，以及 `SFT` / `DPO` / `GRPO` 同数据消融 | 需校验领域后训练是否导致通用能力退化或横向对比对齐算法 |
| **P2** | **Agent 能力演进** | **已完成核心落地**：有界短期 `Memory` + 5 个只读 `Tools / MCP` + `max_steps<=3` 受控 `Planning` | 配套 `session_memory.py`、`agent_tools.py`（含 Open-Meteo 实时港口气象与 SCFI/CCFI 速览）、`agent_planner.py` 及零依赖 Stdio MCP Server（[scripts/mcp_server.py](scripts/mcp_server.py)）；后续可按需接入 AIS 与付费指数 API | 出现商业船位追踪或实时付费运价指数订阅需求 |
| **P3** | **系统级工程完善** | 同步 WSGI、内存 NumPy 矩阵（1,500 切片 <10MB）、手工评测回放 | **并发与负载均衡**：ASGI 异步视图 + Nginx L7 分流 + Redis 分布式限流/熔断；**存储扩展**：语料达 `10万+` 切片再迁 Qdrant/Milvus 与 Neo4j；**可观测与飞轮**：OpenTelemetry 分段 P50/P95 延迟/Token 成本监控 + 线上 Bad Case 回流再训练 | 出现并发排队、语料跨越单机内存上限，或需要持续线上数据迭代闭环 |
