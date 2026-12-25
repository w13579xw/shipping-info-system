# 后续演进与工程完善路线图（ROADMAP）

> **核心演进原则：奥卡姆剃刀（Occam's Razor）**
> 本项目坚持“如无必要，勿增实体”。每一项新增模块或架构升级，都必须锚定当前系统已经观测到的明确瓶颈或触发前提，给出**最小必要改动方案**、**可量化收益**以及**现阶段刻意暂不引入的重型组件及原因**，避免为技术栈堆砌而盲目膨胀工程复杂度。

## 演进总览

| 优先级 | 演进方向 | 当前现状与实测瓶颈 | 最小必要方案 | 触发前提 |
| :---: | :--- | :--- | :--- | :--- |
| **P0** | **部署上线方式** | **阶段 1 & 2 已落地**：Render 公网 Demo 已上线；已实现 `model_router.py` 主/备自动降级（带 60s 熔断冷却）与 3090 双端口 Bearer API Key 鉴权（`start_3090_services.sh`） | 阶段 1 免费轻量云 Demo（已完成）；阶段 2 主/备混合路由 + 鉴权（已完成）；阶段 3 Cloudflare Tunnel + Docker Compose | 需公网 Demo 常驻直连 3090 推理端点 |
| **P1** | **更大参数量模型升级** | **核心扩参已完成**：`Qwen3-8B` 非思考模式 4-bit QLoRA 将 `long_tri_source_synthesis` 从 `26.7%` 提至 `93.3%`，`N=60` 对抗总通过率达 `96.7% (0.9917)` | 补充 `IFEval` / `RGB` / `ALCE` 公开基准防遗忘抽检与 `SFT` / `DPO` / `GRPO` 横向消融 | 需要验证通用能力无退化或做算法论文级对照 |
| **P2** | **Agent 能力扩展** | **已完成核心落地**：有界短期会话 `Memory` + 5 个只读 `Tools / MCP` + `max_steps<=3` 受控 `Planning` | 后续可按需接入商业 AIS / 船期与付费 SCFI/CCFI 实时接口 | 出现真实商业船位监控或实时付费指数订阅需求 |
| **P3** | **系统级工程完善** | 同步 WSGI Web 服务、内存 NumPy 检索（1,500 切片足够）、手工回放脚本 | ASGI 异步化 + Nginx L7 负载均衡；Redis 多级缓存；`10万+` 切片触发迁移 Qdrant/Milvus；OpenTelemetry + Bad Case 回流飞轮 | 并发请求排队、语料规模跨越单机内存上限，或需要持续线上迭代闭环 |

---

## 一、部署上线方式（从本地验证到可访问服务）

### 1.1 现状与痛点
- 当前项目检索层完全轻量化（3,322 条港口内存图谱 + 1,500 切片 BM25 / `embeddings.npy`），仓库已内置 [system/Dockerfile](file:///e:/Desktop/就业/shipping-info-system/system/Dockerfile) 与 [render.yaml](file:///e:/Desktop/就业/shipping-info-system/render.yaml)，并支持 DeepSeek API 或 3090 本地推理端点。
- **阶段 2 已验证**：RTX 3090 上已完成 `Qwen3-8B` 非思考模式 `SFT+GRPO v3` 后训练，并通过 `swift deploy`（`shipping-agent-qwen3-8b`）+ 本地 Django 动态 `/v1/models` 探测跑通端到端在线问答验证；当前重点推进阶段 1 Render 免费云端公开 Demo 上线。

### 1.2 分阶段最小必要方案

1. **阶段 1 · 零固定 GPU 成本公开 Demo（立即可用）**
   - **做法**：将 `system/` 直接托管至 Hugging Face Spaces（Docker SDK）或 Render 免费/低配实例，内置只读图谱与新闻/百科索引文件，推理端直接走环境变量配置的 DeepSeek API（`OPENAI_API_KEY`）。
   - **收益**：消除租用云端 GPU 的固定开销，保证简历与 GitHub 链接随时可点击运行，支持完整查看三路召回分数、耗时拆解与证据弹窗。
2. **阶段 2 · 主/备混合模型路由（本地微调模型联调）**
   - **做法**：在 RTX 3090 上通过 `swift deploy` 或 `vLLM` 导出并启动 OpenAI 兼容推理端点（合并 LoRA 权重，开启 JSON Schema 受限解码 / Guided Decoding 消除末尾极少见格式漂移）；Web 层增加轻量模型路由器（支持界面下拉切换 `微调模型` / `DeepSeek API`），默认主走本地微调端点，超时或离线时自动无缝降级至 DeepSeek API。
   - **收益**：在对抗场景（防引用注入 `93.3%`、强干扰拒答 `93.3%`）发挥领域微调模型优势，同时用云端 API 兜底高可用性。
3. **阶段 3 · 容器编排与探针**
   - **做法**：使用 Docker Compose 统一编排 `web`（Django）、`inference`（vLLM/swift）、`redis` 三容器，统一配置 `/healthz` 就绪探针与日志轮转。

### 1.3 暂不引入的设计
- **暂不直接上 Kubernetes / 多机推理集群**：单机只读检索 + 单卡推理即可覆盖前期演示与中等并发，过早引入 K8s 只会增加运维与调试成本。

---

## 二、更大参数量模型与评测体系升级

### 2.1 现状与实测瓶颈（已完成 1.5B → Qwen3-8B 扩参闭环）
- 在 `N=66` 常规盲测集上，`Qwen2.5-1.5B` 与 `Qwen3-8B` 经 `SFT+GRPO v3` 后均达到 **`100.0%`**（`1.0000`），与优化后的 DeepSeek API 持平且无回退。
- 在 `N=60` 高难度对抗压测集上，`1.5B SFT+GRPO v3` 综合达到 `75.0%`（`0.8275`），其中 `long_tri_source_synthesis`（长文档三源综合）仅 `26.7%`（11/15 失败集中于此），触及 `1.5B` 容量上限。
- **扩参验证完成**：保持数据、5 维规则奖励与评估集完全不变，仅关闭 Qwen3 思考模式（`qwen3_nothinking`）升级至 **`Qwen/Qwen3-8B` 4-bit QLoRA** 后，`long_tri_source_synthesis` 跃升至 **`93.3%`**，`N=60` 总全通过率突破至 **`96.7%`（58/60，综合得分 `0.9917`）**，`hard_boundary_refusal` 与 `complex_punct_and_trap` 均达 **`100.0%`**。

### 2.2 最小必要方案
1. **单变量升级基座规模（3B / 7B QLoRA）**
   - **做法**：保持现有训练集划分、5 维可验证规则奖励（GRPO）与评估脚本完全不变（严格单变量对照），仅在 RTX 3090（24GB 显存）上将基座替换为 `Qwen2.5-3B-Instruct` 或 `Qwen2.5-7B-Instruct`（4-bit QLoRA + Gradient Checkpointing + `vllm_mode="colocate"` 内存调节），优先对比 `long_tri_source_synthesis` 子类提升幅度。
   - **预期收益**：重点补齐长文档跨三源综合与多字段联合对齐短板，验证小参数 `1.5B` → `3B`/`7B` 的真实 Scaling Law 拐点。
2. **引入公开基准回归与算法横向消融**
   - **防遗忘核验**：在自建盲测集与对抗压测集之外，抽取公开基准 **`IFEval`**（通用指令/格式遵循）、**`RGB`**（RAG 噪声鲁棒性与不可回答拒答）、**`ALCE`**（长文引用忠实度）做小规模回归抽检，确保领域后训练没有破坏通用能力。
   - **算法对比**：在同一份实体/文章分组隔离数据上横向对比 `LoRA SFT` vs `SFT + DPO` vs `SFT + GRPO`，用实测指标替代经验判断。

### 2.3 暂不引入的设计
- **暂不训练 32B/70B 全量微调或自建复杂 Reward Model**：单卡 3090 显存与时间成本下，确定性规则奖励对格式/引用/拒答/边界任务的信噪比已显著高于额外训练一个神经 Reward Model；只有在引入主观看重文风/长文流畅度评判时才考虑加入 Judge 打分。

---

## 三、Agent 能力演进（Memory / Tools / Planning）

### 3.1 现状与已落地进展（已完成 P2 核心闭环）
- 已实现零外部依赖、向后兼容单轮接口与登录鉴权门禁的 **Memory / Tools & MCP / 受控 Planning** 完整链路：
  1. **Memory（`system/app01/services/session_memory.py`）**：基于 `session_id` 的有界线程安全 LRU 滑窗（上限 200 会话、每会话最近 5 轮、TTL 2h）+ 实体/日期槽位状态，对指代追问（如“它有哪些航线？”）执行确定性 Query Rewrite，并配 `/api/qa/session/reset` 与前端清空会话按钮。
  2. **Tools / MCP（`system/app01/services/agent_tools.py` + `scripts/mcp_server.py`）**：通过 Pydantic v2 强校验封装 5 个只读工具——`query_port_kg`、`search_maritime_news`、`search_maritime_facts`、`get_port_weather`（Open-Meteo 免密钥全球主要港口实时天气与风力等级）、`get_freight_index_brief`（SCFI/CCFI/BDI 速览），同步提供 `GET /api/agent/tools` 与标准 Stdio MCP Server（JSON-RPC 2.0）。
  3. **Planning（`system/app01/services/agent_planner.py`）**：轻量路由判定（常规单轮/越界题直走 `fast_rag` 避免延迟浪费；仅在实时港口气象、明确日期新闻、运价指数、多实体对比时触发 `agent_planned`），硬限制 `max_steps <= 3`，任意工具错误自动回退至确定性三路召回。
- 后续按需扩展：如需商业级实时船舶位置（AIS）与付费 SCFI/CCFI 实时接口，直接在 `agent_tools.py` 新增只读适配器即可复用现有 MCP 与 Planner 护栏。

### 3.2 最小必要方案（按需逐层打开）

1. **Memory（有界短期会话记忆 + 查询改写）**
   - **做法**：基于会话 ID 维护最近 $K$ 轮对话滑窗（如 $K=5$）与轻量实体槽位状态（最近提及的港口/国家/船司/日期范围）；新请求先经过一步轻量 Query Rewrite 将指代词补全为显式独立查询，再送入三路检索与证据校验。
   - **收益**：解决多轮追问时的指代丢失与时间窗继承问题，且保持底层检索完全无状态。
2. **Tools / MCP（标准化工具封装与实时外源接入）**
   - **做法**：将现有的“港口图谱查询”“新闻/百科日期范围检索”抽象为只读 JSON-Schema Tool / MCP Tool，并按需接入真实动态接口：
     - **实时船舶动态（AIS）与港口拥堵查询 API**
     - **海事气象 / 台风路径预警接口**
     - **SCFI / CCFI 周度运价指数数据源**
   - **收益**：补齐静态新闻抓包（`2026/09/17 ~ 2026/12/11`）和静态图谱的时效盲区。
3. **Planning（受控 ReAct 多步预算机制）**
   - **做法**：通过轻量分类器或路由规则仅在“单轮固定召回无法覆盖多源/动态需求”时才触发工具规划循环；强制设置严格安全边界——最大推理步数 `max_steps <= 3`、工具参数 Pydantic Schema 强校验、未知工具名或参数错误即时回退到确定性三路检索兜底。
   - **收益**：避免简单图谱查表题被强行套入多步 Agent 导致 3–5 倍延迟浪费，同时防止小参数模型陷入工具调用死循环。

### 3.3 暂不引入的设计
- **暂不引入复杂多 Agent 协同网（Multi-Agent Swarm）或跨用户长期向量记忆库**：当前业务核心是高事实准确率的航运问答与多源检索，单 Agent + 有界工具集即可用最小延迟覆盖绝大多数查询场景。

---

## 四、系统级工程完善（高并发、负载均衡与数据飞轮）

### 4.1 并发与负载均衡架构
- **现状痛点**：Django 默认同步视图在面对外部 LLM API / Rerank API 网络等待时会阻塞 Worker 线程；单进程难以应对突发并发，且当前仅有内存级单机 IP 滑动窗口限流。
- **最小必要方案**：
  1. **Web 网关异步化**：将核心问答接口逐步迁移至 ASGI 异步视图（`uvicorn` + `httpx.AsyncClient`），将并行三路召回、外部 Rerank 与 LLM 请求彻底改为非阻塞并发执行，大幅提升单机吞吐。
  2. **七层负载均衡与多实例扩展**：前置 Nginx 作为 L7 反向代理，依据 `/api/qa`（重计算/外部 IO）与 `/api/news`、`/api/facts`（轻量读请求）做路径分流与健康检查；后端无状态 Web 实例可水平扩展为多 Worker / 多容器。
  3. **多维度流控与熔断**：以 Redis 替代单进程内存计数器实现分布式限流（按 IP + 滑动时间窗 / Token 桶），对外部 LLM / Rerank 接口增加熔断器（连续失败自动触发降级至“纯检索摘要展示模式”），防止雪崩。

### 4.2 缓存与存储横向扩展（设明确触发阈值）
- **Redis 多级缓存**：
  - 缓存高频标准 Query 的结构化问答响应（带短 TTL）与近期热点词向量 Embedding 计算结果，直接省去重复的 Embedding API 调用与大模型推理开销。
- **存储引擎平滑升级阈值（奥卡姆剃刀约束）**：
  - 当前语料共 `1,500` 切片（`embeddings.npy` 维度 `(1500, 1024)`，不足 10MB）及 `3,322` 条港口图谱记录，**内存 NumPy + 内存字典**已达 `5.79ms` 图谱命中与毫秒级矩阵相似度计算，**现阶段无需常驻 Qdrant/Milvus 或 Neo4j**（代码已预留可选 Neo4j/FAISS 兼容接口）。
  - **触发前提**：当语料扩展至 **`10 万+` 切片**、需要分钟级增量增删改查或分布式多实例共享索引时，再平滑切换至独立 **Qdrant / Milvus**（向量）与持久化 **Neo4j**（图谱）。

### 4.3 可观测性与线上数据飞轮
- **全链路延迟与成本可观测**：接入结构化 JSON 日志与 OpenTelemetry（按 `graph_ms` / `bm25_ms` / `vec_ms` / `rerank_ms` / `llm_ms` 统计 P50/P95 分位延迟与单次问答 Token 成本，联动现有前端“检索追踪面板”）。
- **Bad Case 自动沉淀与持续后训练飞轮**：在网页端保留轻量“反馈纠错/点踩”按钮，联合后端自动捕获的 **Pydantic 校验失败、自修复触发、低置信度拒答** 样本定期脱敏归档，人工复核后直接补充进 `post_train` 的难例集，形成“**线上运行 -> Bad Case 暴露 -> 规则验证集扩充 -> SFT/GRPO 迭代 -> 指标验收上线**”的持续闭环。
