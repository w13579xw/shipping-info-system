# 航运结构化问答后训练指南（RTX 3090 24GB · Ubuntu 22.04）

本目录基于 **MS-SWIFT + LoRA SFT + GRPO (RLVR) + vLLM** 构建航运结构化输出后训练闭环，与线上系统共用同一套 [Pydantic Schema](../system/app01/services/schema.py)。

## 1. 训练数据构造（已完成规则基线版，支持分组防泄漏）

```bash
python post_train/build_sft_dataset.py --mode rule
```

产出 `post_train/data/`：
- `train.jsonl` / `val.jsonl`：SFT 训练与验证集（严格按文章/国家分组切分，零泄漏）
- `grpo_train.jsonl`：带 `valid_source_ids` 与 `expected_refusal` 标注的 GRPO 强化学习集
- `test.jsonl`：独立盲测集

## 2. 3090 Ubuntu 22.04 环境准备

```bash
conda create -n shipping-train python=3.11 -y
conda activate shipping-train
pip install "ms-swift[llm]" vllm pydantic openai
```

## 3. 阶段一：LoRA 指令微调（SFT）

```bash
cd post_train
bash train_sft_3090.sh
```

合并 SFT LoRA 权重作为 GRPO 起点：

```bash
BASE_OR_MERGED=Qwen/Qwen2.5-3B-Instruct \
ADAPTER_DIR=./output/sft_qwen25_3b/vx-xxx/checkpoint-xxx \
MERGED_DIR=./output/merged_sft \
bash merge_and_deploy_vllm.sh merge
```

## 4. 阶段二：GRPO 结构化规则奖励对齐（RLVR）

核心奖励插件 `grpo_reward.py`（满分 `1.0`）：
- **JSON 合法性（0.20）** + **Schema 合规性（0.25）** + **引用编号真实无幻觉（0.30）** + **拒答边界准确性（0.25）**（带多余前后缀文字扣 `0.10`）。

```bash
# 先跑单元测试确认奖励逻辑
python grpo_reward.py

# 启动单卡 3090 GRPO 训练（colocate vLLM 省显存模式）
bash train_grpo_3090.sh
```

## 5. 合并最终模型、vLLM 上线并回接 Web 系统

```bash
BASE_OR_MERGED=./output/merged_sft \
ADAPTER_DIR=./output/grpo_qwen25_3b/vx-xxx/checkpoint-xxx \
MERGED_DIR=./output/final_shipping_agent \
bash merge_and_deploy_vllm.sh merge

# 启动 OpenAI 兼容服务（端口 8008）
bash merge_and_deploy_vllm.sh deploy
```

在 `system/.env` 中将生成端点指向你的 3090 vLLM 服务即可在线体验微调模型：

```env
OPENAI_BASE_URL=http://<3090服务器IP>:8008/v1
OPENAI_MODEL=shipping-agent-3b
OPENAI_API_KEY=EMPTY
```

## 6. Base vs SFT vs GRPO 对比评测（RTX 3090 实测）

```bash
# 本地 GPU 批量盲测（免起 vLLM 服务，test.jsonl N=66）
python eval_local_gpu.py --model ./output/merged_grpo --label "SFT+GRPO (40 steps)" --batch-size 8

# 或通过 OpenAI 兼容服务评测
python eval_structured.py --base-url http://127.0.0.1:8008/v1 --model shipping-agent-3b --api-key EMPTY --label "SFT+GRPO"
```

### RTX 3090 (24GB) 与云端对照实测结果（分组零泄漏盲测集 `N=66`）

- 完整实验汇总见 [eval/BENCHMARK_REPORT.md](../eval/BENCHMARK_REPORT.md)。
- **阶段一 · LoRA SFT**：`train=446`（截断过滤后有效 `426`）/ `val=58`（有效 `55`），`lora_rank=8`、`all-linear`（可训练参数 `9.23M / 0.5945%`），`54 steps`（`2 epochs`，耗时 `8m 26s`，峰值显存 `8.04 GiB`），`eval_loss` 降至 `0.0643`，`eval_token_acc` 达 `98.97%`。
- **阶段二 · GRPO (RLVR)**：基于 `./output/merged_sft`，`grpo_train=446`，`4 维确定性规则奖励`（`grpo_reward.py`），`per_device_train_batch_size=4`、`gradient_accumulation_steps=4`、`num_generations=4`、`lr=5e-6`、`beta=0.001`、`40 steps`（耗时 `13m 44s`，峰值显存 `22.21 GiB`），奖励均值从前 5 步 `0.9837` 稳步收敛至末 5 步 `0.9875`（最高 `1.0`）。
- **评测口径**：4 组均输入完全相同的 Prompt 并评估**单次裸输出**（无自修复重试、`temperature=0.0`/`do_sample=False`、`max_tokens=512`）。

| 模型阶段 | JSON 合法率 | 纯 JSON 率 | Schema 合规率 | 引用忠实率 | 拒答准确率 | 综合得分 | 平均延迟 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `Base (Qwen2.5-1.5B-Instruct)` | 74.2% | 15.2% | 65.2% | 4.5% | 65.2% | 0.4879 | 899 ms |
| `DeepSeek API (deepseek-chat)` | 93.9% | 93.9% | 83.3% | 83.3% | 83.3% | 0.8545 | 1489 ms |
| `SFT` (54 steps) | 95.5% | 95.5% | 95.5% | 95.5% | 95.5% | 0.9545 | 1070 ms |
| **`SFT+GRPO` (40 steps)** | **97.0%** | **97.0%** | **97.0%** | **97.0%** | **97.0%** | **0.9697** | 1112 ms |
