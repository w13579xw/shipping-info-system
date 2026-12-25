# 融合知识图谱的航运信息问答与多路召回 RAG 系统（轻量上线 + Agent + 后训练闭环版）

本项目在原有航运信息系统基础上重构为**零外部数据库、可长期免费部署上线、支持“游客免登录免费只读体验 + 单账号登录解锁外部 API”**的航运 AI Agent / 多路召回 RAG 工程，聚焦 **航运知识图谱多路召回问答 + P2 Agent 能力（Memory / Tools & MCP / 受控 Planning）+ 单卡 RTX 3090 后训练与全私有化本地推理闭环**。

- **在线演示地址**：<https://shipping-info-v2-demo.onrender.com/>（Render Free 云端在线版；游客可免登录浏览航运新闻与免费只读检索，登录预设账号后可解锁 DeepSeek 生成与 BGE 在线向量/精排）

## 核心架构

1. **并行三路召回 + RRF 融合 + BGE-Reranker 精排**：
   - **路 1 · 港口知识图谱**（`system/app01/services/port_kg.py`）：基于 `port_data.json`（3,322 条记录，5 类实体、4 类关系）构建零延迟内存图谱，支持中英文/UNLOCODE 归一化与只读等价 Cypher 生成（亦可选接 Neo4j）。
   - **路 2 · BM25 稀疏检索**（`system/app01/utils/bm25.py`）：预构建 `MixedLanguageBM25` 索引（覆盖 `320` 篇航运新闻 + `69` 篇维基权威航运事实百科，共 `1,500` 个语义块），服务启动秒级加载，精准命中船司、港口、运价指数及海事术语。
   - **路 3 · 持久化向量数据库**（`scripts/build_indices.py` + `news_store.py`）：基于 `BAAI/bge-m3` 构建 L2 归一化 `embeddings.npy`（`(1500, 1024)`，可选 FAISS），支持无字面关键词匹配的语义改写召回。
   - **融合与精排**（`hybrid_retriever.py`）：RRF（$k=60$）+ `BAAI/bge-reranker-v2-m3`（无 Key 或未登录自动降级 RRF），独立标注 `[图谱]`、`[百科N]`、`[新闻N]` 与 `[实时气象]` 证据编号。
2. **P2 Agent 能力扩展（Memory / Tools & MCP / 受控 Planning）**：
   - **短期会话记忆与指代改写**（`system/app01/services/session_memory.py`）：线程安全有界 LRU 滑窗（上限 200 会话、每会话 5 轮、2 小时 TTL），自动提取实体与日期槽位，对 `它`/`该港口`/`那条航线`/`同期` 等多轮追问执行确定性 Query Rewrite；前端提供记忆状态栏与一键清空（`POST /api/qa/session/reset`）。
   - **标准化只读工具集 & Stdio MCP Server**（`system/app01/services/agent_tools.py` + [scripts/mcp_server.py](scripts/mcp_server.py)）：使用 Pydantic v2 强校验封装 5 个只读航运工具，通过 `GET /api/agent/tools` 与零依赖 JSON-RPC 2.0 Stdio MCP Server（支持 `initialize` / `tools/list` / `tools/call`，可直接接入 Claude Code / Cursor / Antigravity）对外暴露：
     1. `query_port_kg`：3,322 条港口知识图谱多跳查询与只读等价 Cypher 生成；
     2. `search_maritime_news`：航运新闻 BM25 / 混合检索与 `yyyy/mm/dd` 日期范围过滤（严格遵守外部 API 鉴权门禁）；
     3. `search_maritime_facts`：69 篇维基权威航运事实百科检索；
     4. `get_port_weather`：覆盖 35 个全球核心枢纽港口的免费免密钥 Open-Meteo 实时天气与蒲福风力查询，生成独立 `[实时气象]` 证据；
     5. `get_freight_index_brief`：SCFI / CCFI / BDI 运价指数权威定义与最新带日期新闻速览。
   - **受控 Planning 路由器**（`system/app01/services/agent_planner.py`）：遵循奥卡姆剃刀路由策略——单轮常规问答与域外问题（如“明天杭州温度”）直走 `fast_rag` 不增额外延迟；仅在命中实时港口气象、运价指数、时间范围新闻或多港口对比时切入 `agent_planned`，硬限制 `max_steps <= 3`，参数校验或外部超时时自动回退至确定性三路召回。
3. **结构化输出与校验自修复**（`structured_qa.py` + `schema.py`）：
   - 强制 Pydantic Schema（`answer`, `citations`, `entities`, `confidence`, `refusal`, `refusal_reason`），校验 `[图谱]` / `[百科N]` / `[新闻N]` / `[实时气象]` 引用真实性、超阈值自动拒答、失败自修复 1 次；未登录或未配置 API Key 时自动进入免费只读检索摘要演示模式。
4. **单账号登录鉴权与外部 API 门禁（不开放注册）**（`system/app01/services/simple_auth.py` + `system/app01/views/auth.py`）：
   - **游客免登录免费只读体验**：不消耗外部 API 额度，支持新闻检索（`yyyy/mm/dd` / `仅按日期检索`）、港口知识图谱 + 本地 BM25 检索与免费实时气象工具；新闻 `vector`/`hybrid` 检索在未登录时自动降级为 `bm25`。
   - **单账号预设解锁全部 API 能力**：通过环境变量 `QA_AUTH_REQUIRED=true`、`QA_AUTH_USERNAME`、`QA_AUTH_PASSWORD` 配置唯一账号（常量时间比对 `hmac.compare_digest` + 单 IP 登录频控），登录后解锁 DeepSeek LLM 生成、`BAAI/bge-m3` 在线向量与 `BAAI/bge-reranker-v2-m3` 精排。
   - **显式禁用注册**：无注册前端入口，`POST /api/auth/register` 与 `GET /register/` 统一返回 HTTP `403`。
5. **白盒追踪前端 & 防刷护栏**（`system/app01/templates/workspace.html`）：
   - 双 Tab 界面（智能问答 + 航运新闻），内置 **`7` 类一键示例**（含实时港口气象 Tool、运价指数 Tool 规划、纯向量语义复杂召回、跨源复合与越界拒答）、多轮会话记忆状态栏与重置按钮、`[实时气象]` 引用角标、引用直跳新闻/百科弹窗详情（`/api/facts/<fact_id>`）、`yyyy/mm/dd` 日期检索与`仅按日期检索`模式、可折叠 **Agent 规划/短期记忆/多路召回耗时与得分白盒追踪面板**，内置滑动窗口 IP 限流。
6. **单卡 RTX 3090 后训练与全私有化本地推理闭环**（`post_train/`）：
   - **LLM 后训练与本地部署**：分组防泄漏 SFT 数据构造、MS-SWIFT 4-bit QLoRA SFT（`Qwen2.5-1.5B` → `Qwen3-8B` 非思考模式）、5 维规则奖励 GRPO（`grpo_reward.py`）、`swift deploy` 本地推理（默认端口 `8008` + `OPENAI_MODEL=auto` 自动模型发现）与 Base / DeepSeek / SFT / GRPO 对比评测。
   - **本地 Embedding + Rerank 服务**（`post_train/download_bge_models.py` + `post_train/serve_bge_3090.py`）：在单卡 3090 上同进程部署 `BAAI/bge-m3` + `BAAI/bge-reranker-v2-m3`（默认端口 `8009`，兼容 `/v1/embeddings` 与 `/v1/rerank`），配合本地微调 LLM 实现 100% 零外部 API 私有闭环。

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

## 主要接口与 MCP 接入

| 接口 | 说明 |
| :--- | :--- |
| `POST /api/qa/ask` | 问答主入口，支持 `session_id` 多轮短期记忆、受控 Agent 规划与白盒追踪返回 |
| `POST /api/qa/session/reset` | 清空指定会话的短期记忆与实体/日期槽位 |
| `GET /api/agent/tools` | 查看已注册的 5 个只读 Agent Tool Pydantic Schema |
| `GET /api/news` / `GET /api/facts/<fact_id>` | 航运新闻日期/关键词/语义检索（未登录时 `vector`/`hybrid` 降级 `bm25`）与百科详情 |
| `POST /api/auth/login` / `POST /api/auth/logout` / `GET /api/auth/me` | 单账号登录鉴权状态管理（`POST /api/auth/register` 与 `GET /register/` 固定返回 `403`） |
| `GET /api/system/status` / `GET /healthz` | 运行状态、已配置能力与健康检查 |

- **Stdio MCP Server**：可直接作为标准 MCP 工具进程接入支持 MCP 的客户端（Claude Code / Cursor / Antigravity）：
  ```bash
  python scripts/mcp_server.py
  ```
- **自动化回归测试**（当前 **10/10** 通过）：
  ```bash
  cd system
  python manage.py test app01
  ```

## 免费云部署（Render / HF Spaces）

- 仓库已提供瘦身版 [system/Dockerfile](system/Dockerfile)（~180MB）及根目录 Blueprint [render.yaml](render.yaml)（同步维护 [system/render.yaml](system/render.yaml)），默认单 Worker + 4 线程适配 Render Free 512MB 内存。
- 当前在线实例：<https://shipping-info-v2-demo.onrender.com/>（Branch: `main`，Root Directory: `system`，Health Check Path: `/healthz`）。
- 环境变量：配置 `OPENAI_API_KEY`（DeepSeek）及可选 `EMBEDDING_API_KEY` / `RERANK_API_KEY`（SiliconFlow）；公网部署建议同时开启单账号门禁 `QA_AUTH_REQUIRED=true`、`QA_AUTH_USERNAME`、`QA_AUTH_PASSWORD` 防止外部 API 额度被匿名消耗。未登录或未配置 API Key 时自动降级为免费只读多路检索摘要演示模式。
- **主/备自动降级路由**（`system/app01/services/model_router.py`）：可选配置 `PRIMARY_OPENAI_BASE_URL` + `PRIMARY_OPENAI_API_KEY`（以及可选 `PRIMARY_EMBEDDING_*` / `PRIMARY_RERANK_*`），使公网 Demo 优先路由至 3090 微调模型（配合 Cloudflare Tunnel HTTPS 暴露）；主节点离线、超时或鉴权失败时自动触发冷却熔断（默认 `PRIMARY_COOLDOWN_SECONDS=60`）并无缝切回 DeepSeek / SiliconFlow，且主/备密钥严格隔离。

## RTX 3090 后训练与全量评测

- 后训练完整步骤见 [post_train/README.md](post_train/README.md)，完整检索与多阶段对比数据见 [eval/BENCHMARK_REPORT.md](eval/BENCHMARK_REPORT.md)：
  - `N=66` 常规盲测集：`Base (1.5B)` `48.8% (0.4879)` → `DeepSeek API` `0.8545→1.0000` → **`SFT+GRPO v2/v3 (1.5B & Qwen3-8B)` `100.0% (1.0000)`**；
  - `N=60` 高难度对抗压测集：`Base (1.5B)` `0.0%` → `DeepSeek API (优化版)` `66.7% (0.9167)` → `SFT+GRPO v3 (1.5B)` `75.0% (0.8275)` → **`SFT+GRPO v3 (Qwen3-8B, 非思考 QLoRA)` `96.7% (0.9917)`**（其中长三源综合 `26.7%→93.3%`，防引用注入与强干扰拒答均达 `100.0%`），并已通过 `swift deploy`（端口 `8008`）+ 动态 `/v1/models` 探测实测接入本地 Django 前端。
  - **本地 Embedding + Rerank 服务与 Bearer API Key 鉴权**：支持通过 [post_train/start_3090_services.sh](post_train/start_3090_services.sh) 一键拉起 `8008`（`swift deploy --api_key`）与 `8009`（`serve_bge_3090.py` 读取 `BGE_API_KEY` 校验 `Authorization: Bearer`），从 `~/shipping_post_train/.local_api_key` 读取密钥，配合 `PRIMARY_*` 路由与 Cloudflare Tunnel 安全暴露给公网 Demo。
- 检索对比评测：
  ```bash
  python eval/build_retrieval_benchmark.py
  python eval/run_retrieval_eval.py
  ```

## 未来可改进路线（奥卡姆剃刀演进原则）

本项目坚持“**如无必要，勿增实体**”：每一项新增模块都锚定已观测的真实瓶颈与明确触发前提，避免过度设计。完整分析与取舍理由见 [docs/ROADMAP.md](docs/ROADMAP.md)。

| 优先级 | 演进方向 | 当前进展 / 瓶颈 | 最小必要方案 | 触发前提 |
| :---: | :--- | :--- | :--- | :--- |
| **P0** | **部署上线方式** | **阶段 1 & 阶段 2 核心已落地**：Render 公网 Demo 已上线（[shipping-info-v2-demo.onrender.com](https://shipping-info-v2-demo.onrender.com/)），已实现主/备自动降级路由与 3090 双端口 Bearer API Key 鉴权 | 阶段 1 免费轻量云 Demo（已完成）；阶段 2 `PRIMARY_*` 主/备自动降级 + 3090 端 Bearer 鉴权（已完成）；阶段 3 Docker Compose + Cloudflare Tunnel 常驻接入 | 需让公网 Render Demo 长期直连 3090 推理端点 |
| **P1** | **模型规模与公开基准评测** | `Qwen3-8B` 扩参已将 `N=60` 对抗总通过率从 `75.0%` 提至 **`96.7% (0.9917)`** | 补充 **`IFEval`**（格式/指令）、**`RGB`**（噪声鲁棒/拒答）、**`ALCE`**（引用忠实度）防遗忘抽检，以及 `SFT` / `DPO` / `GRPO` 同数据消融 | 需校验领域后训练是否导致通用能力退化或横向对比对齐算法 |
| **P2** | **Agent 能力演进** | **已完成核心落地**：有界短期 `Memory` + 5 个只读 `Tools / MCP` + `max_steps<=3` 受控 `Planning` | 配套 `session_memory.py`、`agent_tools.py`（含 Open-Meteo 实时港口气象与 SCFI/CCFI/BDI 速览）、`agent_planner.py` 及零依赖 Stdio MCP Server（[scripts/mcp_server.py](scripts/mcp_server.py)）；后续可按需接入 AIS 与付费指数 API | 出现商业船位追踪或实时付费运价指数订阅需求 |
| **P3** | **系统级工程完善** | 同步 WSGI、内存 NumPy 矩阵（1,500 切片 <10MB）、手工评测回放 | **并发与负载均衡**：ASGI 异步视图 + Nginx L7 分流 + Redis 分布式限流/熔断；**存储扩展**：语料达 `10万+` 切片再迁 Qdrant/Milvus 与 Neo4j；**可观测与飞轮**：OpenTelemetry 分段 P50/P95 延迟/Token 成本监控 + 线上 Bad Case 回流再训练 | 出现并发排队、语料跨越单机内存上限，或需要持续线上数据迭代闭环 |
