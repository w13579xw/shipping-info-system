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

- 完整三阶段优化汇总与失败分析见 [eval/BENCHMARK_REPORT.md](../eval/BENCHMARK_REPORT.md)。
- **v1 基线训练（`max_length=1536`）**：`SFT v1`（`426/55` 有效，`54 steps`，`eval_loss=0.0643`，`eval_token_acc=98.97%`）+ `GRPO v1`（`40 steps`，峰值 `22.21 GiB`，末 5 步 reward `0.9875`）。
- **v2 强化训练（`train_v2.jsonl` 512 条，`MAX_LENGTH=2560` 全量保留）**：`SFT v2`（`64 steps`，`7m 49s`，峰值 `8.05 GiB`，`eval_loss` 降至 **`0.0534`**，`eval_token_acc` 达 **`99.10%`**）+ `GRPO v2`（`30 steps`，`temperature=1.0` + 全角引号密集过渡分，`18/30` 步有效方差，末 5 步 reward `0.9712`）。

| 模型阶段 | JSON 合法率 | 纯 JSON 率 | Schema 合规率 | 引用忠实率 | 拒答准确率 | 综合得分 | 平均延迟 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `Base (Qwen2.5-1.5B-Instruct)` (`1536`) | 74.2% | 15.2% | 65.2% | 4.5% | 65.2% | 0.4879 | 899 ms |
| `DeepSeek API` (基线 `512`, 无 json_mode) | 93.9% | 93.9% | 83.3% | 83.3% | 83.3% | 0.8545 | 1489 ms |
| `SFT v1` (`max_in=1536`) | 95.5% | 95.5% | 95.5% | 95.5% | 95.5% | 0.9545 | 1070 ms |
| `SFT+GRPO v1` (`max_in=1536`) | 97.0% | 97.0% | 97.0% | 97.0% | 97.0% | 0.9697 | 1112 ms |
| **`DeepSeek API` (`1024+json_mode+enum`)** | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **1.0000** | 1811 ms |
| **`SFT v2` (`max_in=3072`, 零兜底)** | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **1.0000** | 2084 ms |
| **`SFT+GRPO v2` (`max_in=3072`, 零兜底)** | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **1.0000** | 2063 ms |

## 7. 高难度对抗压测（`hard_test.jsonl`, `N=60`）与 v3 强化结果

新增 4 类对抗压测集（多源冲突纠偏、强词汇重叠诱饵拒答、2400~3600 字符长三源综述、引用注入陷阱），`v2`/`DeepSeek`/`v3` 在 `hard_test.jsonl (N=60)` 上的完整全通过率对比（详见 [eval/BENCHMARK_REPORT.md](../eval/BENCHMARK_REPORT.md) 第 6 节）：

| 模型 | 总全通过率 (`score=1.0`) | 综合得分 | `multi_source_conflict` | `hard_boundary_refusal` | `long_tri_source_synthesis` | `complex_punct_and_trap` |
| --- | --- | --- | --- | --- | --- | --- |
| `Base (1.5B)` | 0.0% | 0.0000 | 0.0% | 0.0% | 0.0% | 0.0% |
| `DeepSeek API (Raw 512)` | 36.7% | 0.6417 | 100.0% | 46.7% | 0.0% | 0.0% |
| `SFT v2 (1.5B)` | 40.0% | 0.6025 | 13.3% | 73.3% | 0.0% | 73.3% |
| `SFT+GRPO v2 (1.5B)` | 40.0% | 0.5825 | 20.0% | 80.0% | 0.0% | 60.0% |
| `DeepSeek API (1024+json_mode+enum)` | 66.7% | 0.9167 | **100.0%** | 66.7% | **100.0%** | 0.0% |
| `SFT v3 (1.5B)` | 71.7% | 0.8192 | 93.3% | **93.3%** | 20.0% | 80.0% |
| **`SFT+GRPO v3 (1.5B)`** | **75.0%** | **0.8275** | 86.7% | **93.3%** | 26.7% | **93.3%** |
| **`SFT v3 (Qwen3-8B, 非思考)`** | **96.7%** | **0.9917** | 93.3% | **100.0%** | **93.3%** | **100.0%** |
| **`SFT+GRPO v3 (Qwen3-8B, 非思考)`** | **96.7%** | **0.9917** | 93.3% | **100.0%** | **93.3%** | **100.0%** |

同时，`SFT+GRPO v3 (1.5B)` 与 **`Qwen3-8B (SFT v3 / SFT+GRPO v3)`** 在常规分组盲测集 `test.jsonl (N=66)` 上均保持 **`100.0%` 综合得分（`1.0000`）** 零回退。

```bash
# 复现高难度评测与 Qwen3-8B（非思考模式 QLoRA）训练与部署命令（RTX 3090）
cd ~/shipping_post_train/post_train
MODEL_ID=/home/ez/models/Qwen3-8B DATASET=./data/train_v3_hard.jsonl MAX_LENGTH=2816 \
  QUANT_BITS=4 TEMPLATE=qwen3_nothinking ENABLE_THINKING=false OUTPUT_DIR=./output/sft_v3_qwen3_8b bash ./train_sft_3090.sh
# 导出 SFT 合并权重后接难例聚焦 QLoRA GRPO：
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True SFT_MERGED_MODEL=./output/merged_sft_v3_qwen3_8b \
  DATASET=./data/grpo_hard_focus.jsonl MAX_LENGTH=2560 BATCH_SIZE=2 GRAD_ACCUM=8 NUM_GEN=2 TEMPERATURE=1.0 MAX_STEPS=30 \
  QUANT_BITS=4 TEMPLATE=qwen3_nothinking ENABLE_THINKING=false OUTPUT_DIR=./output/grpo_v3_qwen3_8b bash ./train_grpo_3090.sh
# 评测与 OpenAI 兼容部署（--disable-thinking / --enable_thinking false）：
python eval_hard_benchmark.py --backend local --model ./output/merged_sft_v3_qwen3_8b --adapter ./output/grpo_v3_qwen3_8b/v0-.../checkpoint-30 --label "SFT+GRPO v3 (Qwen3-8B)" --batch-size 1 --max-input-length 4096 --disable-thinking
swift deploy --model ./output/merged_sft_v3_qwen3_8b --adapters ./output/grpo_v3_qwen3_8b/v0-.../checkpoint-30 --merge_lora false --infer_backend pt --torch_dtype bfloat16 --template qwen3_nothinking --enable_thinking false --host 127.0.0.1 --port 8008 --served_model_name shipping-agent-qwen3-8b
```

## 8. RTX 3090 本地化 Embedding + Rerank 服务（全离线零外部 API 闭环）

使用 [download_bge_models.py](download_bge_models.py)（精简过滤跳过 `onnx/`、`imgs/`、`assets/`，仅需 `~4.58 GB` 磁盘）与 [serve_bge_3090.py](serve_bge_3090.py) 在单进程同端口 `8009` 暴露 OpenAI 兼容 `/v1/embeddings`（`BAAI/bge-m3`，1024d L2 归一化）与 `/v1/rerank`（`BAAI/bge-reranker-v2-m3`，sigmoid `(0,1)`）：

```bash
cd ~/shipping_post_train/post_train
python download_bge_models.py
nohup python serve_bge_3090.py --host 127.0.0.1 --port 8009 > deploy_bge.log 2>&1 < /dev/null &
```

本地 Web 通过 SSH 转发端口 `8008`（`Qwen3-8B`）与 `8009`（`bge-m3` + `reranker`）：

```powershell
ssh -N -o ServerAliveInterval=30 -L 127.0.0.1:8008:127.0.0.1:8008 -L 127.0.0.1:8009:127.0.0.1:8009 -p 2222 ez@127.0.0.1
```

在本地 `system/.env` 将 `EMBEDDING_BASE_URL` / `RERANK_BASE_URL` 改为 `http://127.0.0.1:8009/v1`、`EMBEDDING_API_KEY=EMPTY`、`RERANK_API_KEY=EMPTY` 即可切换为 100% 本地 3090 私有化链路。

### 对外暴露时的 Bearer API Key 鉴权（推荐配合 Cloudflare Tunnel）

```bash
# 生成随机密钥并写入 ~/shipping_post_train/.local_api_key（权限 600，切勿提交 Git）
python3 -c 'import secrets; print(secrets.token_urlsafe(32))' > ~/shipping_post_train/.local_api_key
chmod 600 ~/shipping_post_train/.local_api_key

# 一键重启 8008（swift deploy --api_key）与 8009（BGE_API_KEY 环境变量，不暴露在 ps 中）并自动执行 401/200 自检
bash ~/shipping_post_train/post_train/start_3090_services.sh
```

随后在 Render 环境变量中配置 `PRIMARY_OPENAI_BASE_URL`、`PRIMARY_OPENAI_API_KEY`、`PRIMARY_OPENAI_MODEL=auto`（可选同步配置 `PRIMARY_EMBEDDING_*` / `PRIMARY_RERANK_*`），即可让公网 Demo 优先走 3090 微调模型、离线或超时自动冷却 60 秒并无缝降级至 DeepSeek API。

### 单端口统一网关（`8010`）+ ngrok 免费固定域名（推荐免域名方案）

通过 [gateway_3090.py](gateway_3090.py)（`127.0.0.1:8010`）将 `8008`（LLM）和 `8009`（BGE-M3 + Reranker）合并为单个带 Bearer 鉴权的入口，配合 [start_3090_ngrok.sh](start_3090_ngrok.sh) 绑定 1 个免费 ngrok 固定域名（Render 端已自动附带 `ngrok-skip-browser-warning: 1`）：

```bash
# 1. 绑定 ngrok authtoken 并保存固定域名（不含 https://）
~/bin/ngrok config add-authtoken <YOUR_NGROK_AUTHTOKEN>
echo "your-domain.ngrok-free.app" > ~/shipping_post_train/.ngrok_domain

# 2. 启动 8010 统一网关与 ngrok 隧道，自动完成 401/200 全端点鉴权自检
bash ~/shipping_post_train/post_train/start_3090_ngrok.sh
```
