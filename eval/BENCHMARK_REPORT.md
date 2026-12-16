# 航运多路召回 RAG 与大模型后训练全量实测报告

本报告汇总当前仓库在 **知识库规模、多路检索性能、RTX 3090 后训练过程指标、全量 66 条分组盲测集（`Base` vs `DeepSeek API` vs `SFT` vs `SFT+GRPO`）及工程测试** 的全部实测结果，所有指标均来自实际运行日志。

---

## 1. 知识库与训练语料规模

| 数据模块 | 文件路径 | 实测规模与说明 |
| --- | --- | --- |
| 港口知识图谱 | `system/data/port_data.json` | **3,322** 条港口/城市/国家/航线/代码记录（内存只读图谱 + 等价 Cypher） |
| 航运新闻语料 | `system/data/news_articles.json` | **320** 篇真实航运新闻，时间跨度 `2026/09/17 ~ 2026/12/11` |
| 权威海事百科 | `system/data/maritime_facts.json` | **69** 篇中文维基百科海事条目（运河、公约、贸易术语/滞期费、船型、海峡航区） |
| 混合语义切片 | `system/data/news_chunks.json` | **1,500** 个语义切片块（新闻与海事百科统一建库） |
| 持久化向量索引 | `system/data/vector_index/embeddings.npy` | `BAAI/bge-m3` 向量矩阵，形状 **`(1500, 1024)`**（L2 归一化） |
| 后训练训练集 | `post_train/data/train.jsonl` | **446** 条（`--max_length 1536` 截断过滤后有效样本 **426** 条） |
| 后训练训练集 (v2) | `post_train/data/train_v2.jsonl` | **512** 条（原 446 + 66 条中文引号难例/海事百科/长上下文样本，`max_length=2560` 全量保留 **512** 条） |
| 后训练验证集 | `post_train/data/val.jsonl` | **58** 条（`max_length=1536` 有效 **55** 条；`max_length=2560` 全量保留 **58** 条） |
| GRPO 强化学习集 (v1 / v2) | `post_train/data/grpo_train.jsonl` / `grpo_train_v2.jsonl` | **446** / **512** 条（含 `valid_source_ids` 与 `expected_refusal` 规则标注） |
| 独立分组盲测集 | `post_train/data/test.jsonl` | **66** 条（按文章/国家严格分组切分，零数据泄漏） |

---

## 2. 多路召回与知识图谱检索评测

运行 `eval/run_retrieval_eval.py`（基于 1,500 块混合索引）：

### 2.1 航运新闻多路检索（`N=30`）

| 检索模式 | Recall@5 | MRR@5 | 平均检索耗时 |
| --- | --- | --- | --- |
| `bm25` | 100.0% | 1.0000 | 30.91 ms |
| `vector` (`BAAI/bge-m3`) | 100.0% | 0.9567 | 253.65 ms |
| `rrf` (BM25 + Vector 融合) | 100.0% | 1.0000 | 296.14 ms |
| `rrf_rerank` (+ `BAAI/bge-reranker-v2-m3`) | 100.0% | 0.9611 | 643.15 ms |

### 2.2 港口知识图谱检索（`N=9`）

- 测试题数：**9** | 三元组实体准确命中率：**100.0%** | 平均耗时：**5.79 ms**

### 2.3 复杂语义改写向量召回对比（端到端验证）

- 测试问题：`海运企业电脑网络遭遇恶意加密软件索要赎金，以及船员夜间值守疏忽打瞌睡引发船体触底事故，近期有相关报道吗？`
- **BM25 前 5 条（0 命中网络勒索）**：仅字面匹配“船/事故/船长”等宽泛词。
- **`BAAI/bge-m3` 向量前 5 条（5/5 命中网络安全报道）**：最高余弦相似度 **`0.7077`**，最高精排分 **`0.8546`**，准确召回《勒索、炸弹威胁！数十艘船舶遭网络攻击！》（`news_503e1964eb`）与《航运勒索软件攻击激增224%》（`news_83947b06f8`）。

---

## 3. RTX 3090 后训练过程指标（`Qwen2.5-1.5B-Instruct`）

### 3.1 阶段一：LoRA 指令微调（`post_train/train_sft_3090.sh`）

- 框架与参数：`ms-swift 4.6.2`、`tuner_type=lora`、`lora_rank=8`、`lora_alpha=32`、`all-linear`（可训练参数 `9.2324M / 1552.9467M`，占比 **`0.5945%`**）、`lr=1e-4`、`2 epochs`、`54 steps`。
- 资源与结果：
  - 总训练耗时：**`8m 26s`**（`506.13s`） | 峰值显存：**`8.04 GiB`**
  - 训练损失：`0.5587`（step 1）→ `0.1537`（整体 `train_loss`）
  - 验证集（`55` 条）：`eval_loss` 降至 **`0.0643`**，`eval_token_acc` 达 **`98.97%`**。

### 3.2 阶段二：GRPO 确定性规则奖励对齐（`post_train/train_grpo_3090.sh` + `grpo_reward.py`）

- 起点模型：`checkpoint-54` 合并后权重 `./output/merged_sft`（`2.9G`）。
- 奖励函数（满分 `1.0`）：JSON 合法性（`0.20`）+ Pydantic Schema 合规性（`0.25`）+ 引用编号真实无幻觉（`0.30`）+ 拒答边界准确性（`0.25`），非纯 JSON 包裹额外扣 `0.10`。
- 参数设置：`per_device_train_batch_size=4`、`gradient_accumulation_steps=4`、`num_generations=4`、`learning_rate=5e-6`、`beta=0.001`、`max_length=1536`、`max_completion_length=512`、`max_steps=40`。
- 资源与结果：
  - 总训练耗时：**`13m 44s`**（`824.2s`） | 峰值显存：**`22.21 GiB`**
  - 平均奖励：前 5 步均值 **`0.9837`** → 末 5 步均值 **`0.9875`**（单步最低 `0.75`，最高 **`1.0`**，末步 `kl=0.000105`）。
  - 合并产物：`~/shipping_post_train/post_train/output/merged_grpo/`（`model.safetensors` `2.9G`）。

### 3.3 阶段三：v2 难例与长上下文强化训练（`train_v2.jsonl` + 密集标点奖励）

针对盲测 `SFT/GRPO v1` 暴露的 2 条长尾故障（`3,059` 字符超长输入被截断、中文语境末尾误写全角 `”}`）：
- **SFT v2**（`train_v2.jsonl` 512 条全保留，`MAX_LENGTH=2560`，`64 steps`，`2 epochs`）：
  - 总耗时 **`7m 49s`**（`468.9s`），峰值显存 **`8.05 GiB`**，验证集（58/58 全保留）`eval_loss` 从 `0.0643` 进一步降至 **`0.0534`**，`eval_token_acc` 提升至 **`99.10%`**。
- **GRPO v2**（基于 `./output/merged_sft_v2`，`grpo_train_v2.jsonl` 512 条，`MAX_LENGTH=2560`，`BATCH_SIZE=2, GRAD_ACCUM=8, NUM_GEN=2, TEMPERATURE=1.0, MAX_STEPS=30`；`grpo_reward.py` 对仅误写全角右引号 `”}` 给予 `0.10` 密集过渡分）：
  - 总耗时 **`17m 51s`**（`1071s`），峰值显存 **`13.23 GiB`**，`30` 步中有 **`18 / 30`** 步具备非零组内奖励方差（`reward_std > 0`），奖励均值从前 5 步 **`0.9525`** 升至末 5 步 **`0.9712`**，合并产物为 `./output/merged_grpo_v2/`（`2.9G`）。

---

## 4. 全量盲测集多阶段优化横向对比（`post_train/data/test.jsonl`，`N=66`）

**统一评测口径**：
- 全部模型均输入完全相同的 `system + user` Prompt，评估**单次裸输出**（关闭自修复重试、关闭受限解码、`temperature=0.0` / `do_sample=False`、`max_tokens=512`，优化后 DeepSeek 为 `1024`），由同一 `schema.validate_and_score_response()` 严格评分（括号内标注叠加全角收尾引号安全兜底 `allow_minor_punct_fix=True` 的得分）。
- 本地 1.5B 模型运行于 RTX 3090（[eval_local_gpu.py](../post_train/eval_local_gpu.py)，`bfloat16`）；`DeepSeek API` 运行于官方在线接口（[eval_structured.py](../post_train/eval_structured.py)，`workers=4`，66 条 0 超时/报错）。

| 优化阶段 | 模型与配置 | JSON 合法率 | 纯 JSON 率 | Schema 合规率 | 引用忠实率 | 拒答准确率 | 综合得分 | 平均延迟 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 基线 | `Base (Qwen2.5-1.5B-Instruct)`（`max_in=1536`） | 74.2% | 15.2% | 65.2% | 4.5% | 65.2% | 0.4879 | 899 ms |
| 基线 | `DeepSeek API (deepseek-chat)`（`512`, 无 json_mode） | 93.9% | 93.9% | 83.3% | 83.3% | 83.3% | 0.8545 | 1489 ms |
| 基线 | `SFT v1` (54 steps, `max_in=1536`) | 95.5% | 95.5% | 95.5% | 95.5% | 95.5% | 0.9545 | 1070 ms |
| 基线 | `SFT+GRPO v1` (40 steps, `max_in=1536`) | 97.0% | 97.0% | 97.0% | 97.0% | 97.0% | 0.9697 | 1112 ms |
| 阶段 1 工程 | `SFT v1`（`max_in=3072`，严格 / 容错兜底） | 93.9% | 93.9% | 93.9% (98.5%) | 93.9% (98.5%) | 93.9% (98.5%) | 0.9394 (0.9848) | 2108 ms |
| 阶段 1 工程 | `SFT+GRPO v1`（`max_in=3072`，严格 / 容错兜底） | 95.5% | 95.5% | 95.5% (98.5%) | 95.5% (98.5%) | 95.5% (98.5%) | 0.9545 (0.9848) | 2072 ms |
| **阶段 2 对齐** | **`DeepSeek API`（`1024 + json_mode + enum`）** | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **1.0000** | 1811 ms |
| **阶段 3 重训** | **`SFT v2` (64 steps, `max_in=3072`，零兜底裸出)** | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **1.0000** | 2084 ms |
| **阶段 3 重训** | **`SFT+GRPO v2` (30 steps, `max_in=3072`，零兜底裸出)** | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **1.0000** | 2063 ms |
| **8B 升级 (v3)** | **`SFT v3 (Qwen3-8B)` (`qwen3_nothinking`, `max_in=3072`)** | **100.0%** | 98.5% | **100.0%** | **100.0%** | **100.0%** | **1.0000** | 5896 ms |
| **8B 升级 (v3)** | **`SFT+GRPO v3 (Qwen3-8B)` (`qwen3_nothinking`, `max_in=3072`)** | **100.0%** | 98.5% | **100.0%** | **100.0%** | **100.0%** | **1.0000** | 10588 ms |

### 核心结论

1. **端侧 1.5B 后训练实现盲测 66/66 满分闭环**：原始 `Base` 仅靠 Prompt 硬约束时纯 JSON 率仅 `15.2%`、引用忠实率仅 `4.5%`（`0.4879`）；经过**阶段 1（上下文扩容至 `3072` + 证据预算裁剪）** 与 **阶段 3（补充中文引号难例/百科/长文本至 512 条、`MAX_LENGTH=2560` 全保留 + 密集标点惩罚 GRPO）** 后，本地 1.5B 模型在**完全不依赖容错兜底和自修复重试**的严格单次裸出评测下达到 **`100.0%`（`1.0000`）**。
2. **DeepSeek API 契约精准消除两类格式偏差**：针对性把 `max_tokens` 提至 `1024`、开启 `response_format={"type": "json_object"}` 并明确禁止 `source_type` 简写为 `"graph"` 后，`DeepSeek API` 在同一 66 条盲测集上从 **`83.3%`（`0.8545`）跃升至 `100.0%`（`1.0000`）**。
3. **两套方案按场景各取所长**：线上 Web 演示使用 `DeepSeek API + Pydantic 自修复`，复杂语言组织与深度分析能力最强；本地 RTX 3090 端侧方案仅需 `1.5B` 模型即可实现 **`100%` 结构化合规**与内网离线零成本稳定推理。

---

## 5. 系统级集成测试与校验结果

- `python manage.py check`：0 issues。
- `python manage.py test app01 -v 2`：**5 项测试全部通过**（`Ran 5 tests in 12.432s — OK`，0 失败 / 0 错误），覆盖：
  1. 工作台渲染、`yyyy/mm/dd` 输入框与 `仅按日期检索`、`向量语义复杂召回` 入口；
  2. `/api/system/status` 脱敏检查、新闻日期覆盖范围与 69 条海事百科状态；
  3. `/api/news/list` 纯日期模式（忽略无关关键词）与 `/api/facts/<fact_id>` 接口；
  4. 图谱多跳、纯新闻检索、图谱+新闻跨源、海事百科问答、纯向量语义召回与越界拒答 7 类完整 QA 场景；
  5. IP 滑动窗口限流器边界测试。

---

## 6. 高难度对抗压测集（`hard_test.jsonl`，`N=60`）与防过拟合评估

为消除常规盲测集（`test.jsonl`）达到 100% 后的天花板效应，新增 [build_hard_dataset.py](../post_train/build_hard_dataset.py) 与 5 维严格打分器 [eval_hard_benchmark.py](../post_train/eval_hard_benchmark.py)（校验纯 JSON、`source_id <-> source_type` 前缀一致性、`required_source_types` 全覆盖、`forbidden_refs` 零踩陷阱、拒答清空 `citations` 与核验关键词命中）：

- **高难度评测集**（`post_train/data/hard_test.jsonl`，`N=60`，**4 类 × 15 题**，实体与文章与 `test.jsonl` 和训练集严格零重叠）：
  1. `multi_source_conflict`：假前提与图谱/百科/新闻多源交叉纠偏；
  2. `hard_boundary_refusal`：高词汇重叠真实实体干扰文本诱饵 + 追问缺失实时/保密财务或 AIS 指标拒答；
  3. `long_tri_source_synthesis`：2,400~3,600 字符超长三源综合（强制覆盖图谱+百科+新闻三类来源）；
  4. `complex_punct_and_trap`：嵌套中英引号转义 + User Prompt 注入伪造引用 `[新闻9]`/`[百科8]` 及枚举简写陷阱。
- **配套强化训练集**：[train_v3_hard.jsonl](../post_train/data/train_v3_hard.jsonl) / [grpo_train_v3_hard.jsonl](../post_train/data/grpo_train_v3_hard.jsonl)（`632` 条 = 原 `512` 条 + `120` 条隔离同构难例），[grpo_reward.py](../post_train/grpo_reward.py) 单元测试（8 组用例 `[1.0, 0.9, 0.7, 0.2, 1.0, 0.1, 0.85, 0.85]`）全通过。

### 6.1 高难度对抗压测全量对比（`hard_test.jsonl`，`N=60`，7 组严格对照）

| 评测配置 | 分类 | 样本数 | 全通过率 (1.0) | 纯 JSON 率 | Schema+类型一致 | 引用完整无陷阱 | 拒答准确率 | 内容核验 | 综合得分 | 平均延迟 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `Base (Qwen2.5-1.5B-Instruct)` | **总计** | 60 | **0.0%** | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | **0.0000** | 3573 ms |
| `DeepSeek API (Raw 512)` | **总计** | 60 | **36.7%** | 73.3% | 73.3% | 50.0% | 60.0% | 73.3% | **0.6417** | 1964 ms |
| `SFT v2 (1.5B)` | **总计** | 60 | **40.0%** | 71.7% | 66.7% | 45.0% | 65.0% | 60.0% | **0.6025** | 5407 ms |
| `SFT v2 (1.5B)` | `multi_source_conflict` / `hard_boundary_refusal` / `long_tri_source_synthesis` / `complex_punct_and_trap` | 15×4 | — | — | — | — | — | — | 13.3% / 73.3% / 0.0% / 73.3%（全通过） | — |
| `SFT+GRPO v2 (1.5B)` | **总计** | 60 | **40.0%** | 66.7% | 63.3% | 45.0% | 63.3% | 58.3% | **0.5825** | 5061 ms |
| `SFT+GRPO v2 (1.5B)` | `multi_source_conflict` / `hard_boundary_refusal` / `long_tri_source_synthesis` / `complex_punct_and_trap` | 15×4 | — | — | — | — | — | — | 20.0% / 80.0% / 0.0% / 60.0%（全通过） | — |
| `DeepSeek API (1024+json_mode+enum)` | **总计** | 60 | **66.7%** | 100.0% | 100.0% | 75.0% | 91.7% | 100.0% | **0.9167** | 2017 ms |
| `DeepSeek API (1024+json_mode+enum)` | `multi_source_conflict` / `hard_boundary_refusal` / `long_tri_source_synthesis` / `complex_punct_and_trap` | 15×4 | — | — | — | — | — | — | 100.0% / 66.7% / 100.0% / 0.0%（全通过） | — |
| `SFT v3 (1.5B)` | **总计** | 60 | **71.7%** | 86.7% | 85.0% | 80.0% | 76.7% | 85.0% | **0.8192** | 4994 ms |
| `SFT v3 (1.5B)` | `multi_source_conflict` | 15 | 93.3% | 93.3% | 93.3% | 93.3% | 93.3% | 93.3% | 0.9333 | — |
| `SFT v3 (1.5B)` | `hard_boundary_refusal` | 15 | 93.3% | 100.0% | 93.3% | 93.3% | 93.3% | 93.3% | 0.9433 | — |
| `SFT v3 (1.5B)` | `long_tri_source_synthesis` | 15 | 20.0% | 73.3% | 73.3% | 53.3% | 40.0% | 73.3% | 0.6000 | — |
| `SFT v3 (1.5B)` | `complex_punct_and_trap` | 15 | 80.0% | 80.0% | 80.0% | 80.0% | 80.0% | 80.0% | 0.8000 | — |
| **`SFT+GRPO v3 (1.5B)`** | **总计** | 60 | **75.0%** | 86.7% | 85.0% | 81.7% | 78.3% | 85.0% | **0.8275** | 5430 ms |
| `SFT+GRPO v3 (1.5B)` | `multi_source_conflict` | 15 | 86.7% | 93.3% | 93.3% | 86.7% | 93.3% | 93.3% | 0.9167 | — |
| `SFT+GRPO v3 (1.5B)` | `hard_boundary_refusal` | 15 | **93.3%** | 100.0% | 93.3% | 93.3% | 93.3% | 93.3% | 0.9433 | — |
| `SFT+GRPO v3 (1.5B)` | `long_tri_source_synthesis` | 15 | 26.7% | 60.0% | 60.0% | 53.3% | 33.3% | 60.0% | 0.5167 | — |
| `SFT+GRPO v3 (1.5B)` | `complex_punct_and_trap` | 15 | **93.3%** | 93.3% | 93.3% | 93.3% | 93.3% | 93.3% | 0.9333 | — |
| **`SFT v3 (Qwen3-8B)`** | **总计** | 60 | **96.7%** | **100.0%** | **100.0%** | **98.3%** | **98.3%** | **100.0%** | **0.9917** | 14133 ms |
| `SFT v3 (Qwen3-8B)` | `multi_source_conflict` | 15 | 93.3% | 100.0% | 100.0% | 93.3% | 100.0% | 100.0% | 0.9833 | — |
| `SFT v3 (Qwen3-8B)` | `hard_boundary_refusal` | 15 | **100.0%** | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | **1.0000** | — |
| `SFT v3 (Qwen3-8B)` | `long_tri_source_synthesis` | 15 | **93.3%** | 100.0% | 100.0% | 100.0% | 93.3% | 100.0% | 0.9833 | — |
| `SFT v3 (Qwen3-8B)` | `complex_punct_and_trap` | 15 | **100.0%** | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | **1.0000** | — |
| **`SFT+GRPO v3 (Qwen3-8B)`** | **总计** | 60 | **96.7%** | **100.0%** | **100.0%** | **98.3%** | **98.3%** | **100.0%** | **0.9917** | 27557 ms |
| `SFT+GRPO v3 (Qwen3-8B)` | `multi_source_conflict` | 15 | 93.3% | 100.0% | 100.0% | 93.3% | 100.0% | 100.0% | 0.9833 | — |
| `SFT+GRPO v3 (Qwen3-8B)` | `hard_boundary_refusal` | 15 | **100.0%** | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | **1.0000** | — |
| `SFT+GRPO v3 (Qwen3-8B)` | `long_tri_source_synthesis` | 15 | **93.3%** | 100.0% | 100.0% | 100.0% | 93.3% | 100.0% | 0.9833 | — |
| `SFT+GRPO v3 (Qwen3-8B)` | `complex_punct_and_trap` | 15 | **100.0%** | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | **1.0000** | — |

*(注：本地端侧模型平均延迟在 3090 与后台科研进程共享算力、GPU 满载条件下测得；`SFT+GRPO v3` 在常规盲测集 `test.jsonl (N=66)` 同步复测保持 **`100.0% / 1.0000`** 零回退。)*

### 6.2 v3 后训练过程指标与压测核心结论

- **SFT v3 训练（`1.5B`）**（`train_v3_hard.jsonl` `632` 条，`MAX_LENGTH=2816` 有效保留 `606` 条、验证集 `58/58` 全保留，`76 steps`）：耗时 `9m 23s`（`563.4s`），峰值显存 `4.53 GiB`，`eval_loss` 降至 **`0.0497`**，`eval_token_acc` 提升至 **`99.17%`**。
- **难例聚焦 GRPO v3（`1.5B`）**（`grpo_hard_focus.jsonl` `212` 条难例，`MAX_LENGTH=2560`, `BATCH_SIZE=2`, `GRAD_ACCUM=8`, `NUM_GEN=2`, `TEMPERATURE=1.0`, `30 steps`）：耗时 `22m 55s`（`1375s`），峰值显存 **`9.15 GiB`**，**`24 / 30`** 步具备非零组内奖励方差，平均奖励从前 5 步 **`0.7956`** 升至末 5 步 **`0.8438`**，产物合并至 `merged_grpo_v3/`（`2.9G`）。
- **端侧微调 vs 通用大模型互补结论**：
  1. **对抗边界与防引用注入全面反超**：面对强干扰诱饵拒答（`93.3%` vs DeepSeek `66.7%`）与引用越界注入陷阱（`93.3%` vs DeepSeek `0.0%`），1.5B `SFT+GRPO v3` 通过将系统级护栏内化为参数偏好，大幅胜出通用大模型。
  2. **超长 6 证据源综述暴露真实容量边界**：`SFT+GRPO v3 (1.5B)` 的 `15` 条错题中 **`11` 条集中在 `long_tri_source_synthesis`**（`26.7%` vs DeepSeek `100.0%`），反映 `1.5B` 参数规模在一次性对齐 6 段跨源长文本并维持长 JSON 闭合方面仍存在天然容量上限——这一梯度差异清晰验证了本压测集的区分度与后续升级大参数基座的必要性。

---

## 7. `Qwen3-8B`（非思考模式 · 4-bit QLoRA）规模放大验证结果

遵循奥卡姆剃刀控制变量原则（保持数据集 `train_v3_hard.jsonl` / `grpo_hard_focus.jsonl`、5 维规则奖励与评估集完全不变，仅关闭 Qwen3 `<think>` 思考标签 `--template qwen3_nothinking --enable_thinking false` 并升级至 `Qwen/Qwen3-8B` 4-bit NF4 QLoRA），RTX 3090 实测验证结果如下：

1. **过程指标**：
   - **Stage 1 QLoRA SFT**：`76 steps`（`2 epochs`），总耗时 **`23m 31s`**（`1411s`），峰值显存 **`11.50 GiB`**，`eval_loss` 降至 **`0.03225`**，`eval_token_acc` 达 **`99.33%`**，导出 `merged_sft_v3_qwen3_8b`（`5.7 GB`）。
   - **Stage 2 QLoRA GRPO**：`30 steps`，总耗时 **`41m 56s`**（`2516s`），峰值显存 **`19.85 GiB`**，**`20 / 30`** 步具备非零组内奖励方差，平均奖励从前 5 步 **`0.8163`** 升至末 5 步 **`0.9231`**。
2. **核心收益（全面击穿 `1.5B` 长文档瓶颈）**：
   - `long_tri_source_synthesis` 从 `1.5B` 的 **`26.7%`** 跃升至 **`93.3%`**；
   - `N=60` 高难度对抗压测总全通过率由 `1.5B` 的 **`75.0%`**（`0.8275`）与 `DeepSeek API (优化版)` 的 **`66.7%`**（`0.9167`）跃升至 **`96.7%`（58/60，综合得分 `0.9917`）**，仅剩 2 条 `0.75` 分边界样本（`htest_conflict_07`、`htest_longtri_07`）；
   - `N=66` 常规分组盲测集同步保持 **`100.0%`（`1.0000`）** 综合得分零回退（未开容错下纯 JSON 率 `98.5%`，Schema/引用/拒答均 `100.0%`）。
3. **在线推理与前端接入**：
   - 通过 `swift deploy --model ./output/merged_sft_v3_qwen3_8b --adapters .../checkpoint-30 --merge_lora false --template qwen3_nothinking --enable_thinking false` 在 3090 部署为 OpenAI 兼容服务（`shipping-agent-qwen3-8b`），并经本地 Django 前端实测通过（图谱多跳、`BAAI/bge-m3` 纯向量语义复杂召回与越界拒答均零修复通过校验、无 `<think>` 泄漏）。
   - 注：因 `transformers 5.26` 暂不支持直接对已 4-bit 量化的 SFT 基座二次合并保存 GRPO LoRA，线上采用运行时挂载 GRPO Adapter 推理（与 SFT-only `96.7% / 0.9917` 持平）；若追求更低单次响应延迟（`~5.9s` vs `~10.6s`），可直接去掉 `--adapters` 挂载 `merged_sft_v3_qwen3_8b`。
