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
| 后训练验证集 | `post_train/data/val.jsonl` | **58** 条（截断过滤后有效样本 **55** 条） |
| GRPO 强化学习集 | `post_train/data/grpo_train.jsonl` | **446** 条（含 `valid_source_ids` 与 `expected_refusal` 规则标注） |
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

---

## 4. 全量盲测集 4 模型横向对比（`post_train/data/test.jsonl`，`N=66`）

**统一评测口径**：
- 全部 4 组均输入完全相同的 `system + user` Prompt，评估**单次裸输出**（关闭自修复重试、关闭受限解码、`temperature=0.0` / `do_sample=False`、`max_tokens=512`），由同一 `schema.validate_and_score_response()` 评分。
- 本地 1.5B 模型（`Base` / `SFT` / `SFT+GRPO`）运行于 RTX 3090（[eval_local_gpu.py](../post_train/eval_local_gpu.py)，`bfloat16`，`batch_size=8`）；`DeepSeek API` 运行于官方在线接口（[eval_structured.py](../post_train/eval_structured.py)，`workers=4`，66 条全部成功返回，0 条超时/报错）。

| 模型标签 | 部署与推理形态 | JSON 合法率 | 纯 JSON 率 | Schema 合规率 | 引用忠实率 | 拒答准确率 | 综合得分 | 平均延迟 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `Base (Qwen2.5-1.5B-Instruct)` | 3090 本地原版基座（纯 Prompt） | 74.2% | 15.2% | 65.2% | 4.5% | 65.2% | 0.4879 | 899 ms |
| `DeepSeek API (deepseek-chat)` | 云端通用大模型（纯 Prompt 裸出） | 93.9% | 93.9% | 83.3% | 83.3% | 83.3% | 0.8545 | 1489 ms |
| `SFT` (54 steps) | 3090 本地 1.5B LoRA 微调 | 95.5% | 95.5% | 95.5% | 95.5% | 95.5% | 0.9545 | 1070 ms |
| **`SFT+GRPO` (40 steps)** | **3090 本地 1.5B SFT + RLVR** | **97.0%** | **97.0%** | **97.0%** | **97.0%** | **97.0%** | **0.9697** | 1112 ms |

### 核心结论

1. **端侧后训练收益显著**：原始 1.5B `Base` 仅靠 Prompt 硬约束时，常带 Markdown 代码块或前后缀（纯 JSON 率仅 `15.2%`），且引用忠实率仅 `4.5%`；经 `SFT+GRPO` 后，同一 1.5B 模型全部核心指标提升至 **`97.0%`**，综合得分从 **`0.4879` -> `0.9697`**（`+0.4818`）。
2. **GRPO 二次强化有效收敛长尾错误**：在 SFT 已达 `95.5%` 的高基线上，GRPO 仍将未见盲测集的错误率进一步压缩约 **33%**（`95.5%` -> `97.0%`）。
3. **专有格式任务上超越通用大模型单次裸输出**：云端 `DeepSeek API (deepseek-chat)` 单次裸输出虽具备 `93.9%` 纯 JSON 率，但在严格字段完整性、严格仅引用给定编号与拒答边界上仍有部分口径偏差（`83.3%`，综合得分 `0.8545`）；经后训练将业务 Schema 契约内化到权重后，本地 `1.5B SFT+GRPO` 单次直出准确率反超 **`+13.7` 个百分点**（`97.0%` vs `83.3%`），且平均延迟更低（`1112 ms` vs `1489 ms`）。

---

## 5. 系统级集成测试与校验结果

- `python manage.py check`：0 issues。
- `python manage.py test app01 -v 2`：**5 项测试全部通过**（`Ran 5 tests in 12.432s — OK`，0 失败 / 0 错误），覆盖：
  1. 工作台渲染、`yyyy/mm/dd` 输入框与 `仅按日期检索`、`向量语义复杂召回` 入口；
  2. `/api/system/status` 脱敏检查、新闻日期覆盖范围与 69 条海事百科状态；
  3. `/api/news/list` 纯日期模式（忽略无关关键词）与 `/api/facts/<fact_id>` 接口；
  4. 图谱多跳、纯新闻检索、图谱+新闻跨源、海事百科问答、纯向量语义召回与越界拒答 7 类完整 QA 场景；
  5. IP 滑动窗口限流器边界测试。
