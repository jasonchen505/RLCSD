# RLCSD 项目 8x3090 全流程复现计划

> 原项目：8x H20 (96GB each, 768GB total)
> 你的资源：8x RTX 3090 (24GB each, 192GB total)
> VRAM 差距：约 4x，需要系统性适配

---

## 0. 硬件差距分析与可行性评估

### 显存预算拆解

| 组件 | H20 原配置 | 3090 适配策略 |
|------|-----------|-------------|
| Actor model (FSDP2) | ~60GB (全参 bf16) | 1.7B 可行; 4B 需 offload; 8B 需 LoRA+offload |
| vLLM rollout | ~20GB | 降低 gpu_memory_utilization 到 0.3-0.4 |
| Teacher forward (K+1 次) | 额外 ~40GB | 共享 actor 的 FSDP 分片，不额外占显存 |
| Ref model | ~60GB (param_offload=True) | 已 offload 到 CPU，不占 GPU |
| Optimizer states | ~120GB (AdamW) | 必须 offload 或用 LoRA 减少 |

### 模型可行性矩阵

| 模型 | 参数量 | bf16 显存 | 3090 可行性 | 策略 |
|------|--------|----------|------------|------|
| Qwen3-1.7B | 1.7B | ~3.4GB | ✅ 完全可行 | 全参训练，可跑满 |
| Qwen3-4B | 4B | ~8GB | ⚠️ 需要优化 | 降低 batch size + gradient checkpointing |
| Qwen3-8B | 8B | ~16GB | ❌ 非常困难 | 需要 LoRA + CPU offload，可能 OOM |
| Olmo3-7B | 7B | ~14GB | ❌ 非常困难 | 同上 |

**结论**：优先复现 Qwen3-1.7B 的全流程，尝试 Qwen3-4B，放弃 8B 和 Olmo3-7B。

---

## 1. Phase 0: 环境准备（Day 1-2）

### 1.1 硬件检查

```bash
# 确认 8 张 3090 都可用
nvidia-smi -L
# 确认 CUDA 版本
nvcc --version
# 确认每张卡的显存
nvidia-smi --query-gpu=name,memory.total --format=csv
```

### 1.2 环境安装

```bash
# 创建 conda 环境
conda create -n rlcsd python=3.10 -y
conda activate rlcsd

# 安装 PyTorch (CUDA 12.1，3090 兼容)
pip install torch>=2.5.0,<2.10 --index-url https://download.pytorch.org/whl/cu121

# 安装项目依赖
cd /home/chenyizhou/RLCSD
pip install -r requirements.txt

# 安装 flash-attn (3090 支持)
pip install flash-attn --no-build-isolation

# 验证
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}, GPUs: {torch.cuda.device_count()}')"
python -c "import vllm; print(f'vLLM version: {vllm.__version__}')"
```

### 1.3 数据下载

```bash
cd /home/chenyizhou/RLCSD
python scripts/download_data.py --all
# 数据会下载到 data/verl/ 下
ls data/verl/
```

---

## 2. Phase 1: 基线验证 — GRPO on Qwen3-1.7B（Day 3-5）

> 目标：先跑通最简单的 GRPO，确认环境和数据没问题

### 2.1 创建 3090 适配配置

创建 `configs/math_deepmath/qwen3_1_7b_grpo_3090.yaml`：

```yaml
method: grpo
model_path: Qwen/Qwen3-1.7B
use_lora: false

learning_rate: 1e-6
num_epochs: 30
per_device_batch_size: 4          # 原始: 8, 3090 减半
group_size: 8
ppo_mini_batch_size: 8            # 原始: 16, 等比缩减
max_grad_norm: 1.0
warmup_steps: 50
weight_decay: 0.01
max_train_samples: 60000
save_steps: 50
eval_steps: 50
logging_steps: 5
rollout_is: token
rollout_is_threshold: 2.0

max_prompt_length: 2048
max_completion_length: 8192       # 原始: 16384, 缩短以省显存
val_max_completion_length: 16384  # 验证时可以用长一点
actor_max_token_len_per_gpu: 16384  # 原始: 40960, 大幅缩减

temperature: 1.0
top_p: 0.95
top_k_sampling: 20
student_enable_thinking: true
val_enable_thinking: true
val_do_sample: true
val_n: 8                          # 原始: 12, 减少验证采样数
val_temperature: 0.6
val_top_p: 0.95
val_top_k: 20
val_batch_size: 8                 # 原始: 16

vllm_gpu_memory_utilization: 0.3  # 原始: 0.6, 3090 需要降低
vllm_tensor_parallel_size: 1

output_dir: ./outputs/math_deepmath/Qwen3-1.7B/grpo_3090
data_dir: ./data
train_dataset: deepmath_filtered_level5_7
val_dataset: amc23,aime24,aime25
use_swanlab: true
project_name: rlcsd-3090
experiment_name: qwen3_1_7b_grpo_3090
val_before_train: true
```

### 2.2 创建启动脚本

创建 `scripts/math_deepmath/run_qwen3_1_7b_grpo_3090.sh`：

```bash
#!/usr/bin/env bash
bash "$(dirname "$0")/../_run_verl.sh" configs/math_deepmath/qwen3_1_7b_grpo_3090.yaml "$@"
```

### 2.3 运行 GRPO 基线

```bash
cd /home/chenyizhou/RLCSD
bash scripts/math_deepmath/run_qwen3_1_7b_grpo_3090.sh
```

### 2.4 监控检查点

```bash
# 监控 GPU 使用
watch -n 1 nvidia-smi

# 监控训练日志
tail -f outputs/math_deepmath/Qwen3-1.7B/grpo_3090/*/train_log.txt

# 检查 SwanLab
# 浏览器打开 https://swanlab.cn 查看训练曲线
```

### 2.5 成功标准

- [ ] 训练不 OOM
- [ ] Training reward 稳定增长
- [ ] Validation accuracy 在 AMC23 上 > 60%（base model ~74%，GRPO 应该更高）
- [ ] Entropy 和 response length 稳定

---

## 3. Phase 2: RLCSD 核心复现 — Qwen3-1.7B（Day 6-10）

> 目标：跑通 RLCSD 完整流程，验证核心创新点

### 3.1 创建 3090 适配 RLCSD 配置

创建 `configs/math_deepmath/qwen3_1_7b_rlcsd_3090.yaml`：

```yaml
method: rlcsd
model_path: Qwen/Qwen3-1.7B
use_lora: false

learning_rate: 1e-6
num_epochs: 30
per_device_batch_size: 4
group_size: 8
ppo_mini_batch_size: 8
max_grad_norm: 1.0
warmup_steps: 50
weight_decay: 0.01
max_train_samples: 60000
save_steps: 50
eval_steps: 50
logging_steps: 5
rollout_is: token
rollout_is_threshold: 2.0

max_prompt_length: 2048
max_completion_length: 8192
val_max_completion_length: 16384
actor_max_token_len_per_gpu: 16384

temperature: 1.0
top_p: 0.95
top_k_sampling: 20
student_enable_thinking: true
val_enable_thinking: true
val_do_sample: true
val_n: 8
val_temperature: 0.6
val_top_p: 0.95
val_top_k: 20
val_batch_size: 8
teacher_enable_thinking: true

privileged_text_mode: solution_answer

vllm_gpu_memory_utilization: 0.3
vllm_tensor_parallel_size: 1

kl_loss_coef: 0
epsilon: 0.2
rlcsd_tau: 0.02
rlcsd_beta: 1.0
rlcsd_lam: 0.5
rlcsd_delta: 0.02
rlcsd_eta: 1.0
rlcsd_residual_clip_low: -2.0
rlcsd_residual_clip_high: 2.0
rlcsd_k_max: 4
teacher_sync_interval: 10
teacher_mode: snapshot

output_dir: ./outputs/math_deepmath/Qwen3-1.7B/rlcsd_3090
data_dir: ./data
train_dataset: deepmath_filtered_level5_7
val_dataset: amc23,aime24,aime25
use_swanlab: true
project_name: rlcsd-3090
experiment_name: qwen3_1_7b_rlcsd_3090
val_before_train: true
```

### 3.2 RLCSD 可能遇到的显存问题与应对

**问题 1：Teacher forward 时 OOM**

Teacher 需要做 K+1=5 次 forward pass（1 positive + 4 negative）。在 3090 上可能 OOM。

**应对方案**：
```yaml
# 降低 K 值
rlcsd_k_max: 2               # 原始: 4, 减少 teacher forward 次数
```

**问题 2：Multi-context teacher batch 太大**

`_build_teacher_multi_batch_from_prompt_groups` 会构建 `[batch, K, seq_len]` 的 3D tensor。

**应对方案**：
```yaml
actor_max_token_len_per_gpu: 8192  # 进一步降低
max_completion_length: 4096         # 缩短 response 长度
```

**问题 3：Dynamic batch size 导致 NCCL hang**

verl 的 `use_dynamic_bsz=True` 会在运行时调整 batch size，可能在 3090 上触发 edge case。

**应对方案**：如果遇到 hang，尝试关闭 dynamic batch：
```yaml
# 在 hydra override 中添加
actor_rollout_ref.actor.use_dynamic_bsz=False
actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=2
```

### 3.3 运行 RLCSD

```bash
bash scripts/math_deepmath/run_qwen3_1_7b_rlcsd_3090.sh
```

### 3.4 关键监控指标

```bash
# 在 train_log.txt 中 grep 以下指标
grep "rlcsd/aborted_ratio" train_log.txt      # 应 < 0.3
grep "rlcsd/valid_group_ratio" train_log.txt   # 应 > 0.7
grep "rlcsd_selected_token_count" train_log.txt # 应占总 token 的 20-30%
grep "rlcsd_e_ctr_mean" train_log.txt          # 应在合理范围
grep "actor/entropy" train_log.txt             # 应稳定
grep "response_length" train_log.txt           # 应稳定
```

### 3.5 成功标准

- [ ] RLCSD 训练不 OOM
- [ ] Aborted ratio < 30%
- [ ] Selected token ratio 20-30%
- [ ] Entropy 稳定（不爆炸）
- [ ] Response length 稳定（不收缩）
- [ ] Validation accuracy 对比 GRPO 有提升或持平

---

## 4. Phase 3: Baseline 对比实验（Day 11-15）

> 目标：复现所有 baseline，做 fair comparison

### 4.1 需要复现的方法

| 方法 | 配置文件 | 优先级 |
|------|---------|--------|
| GRPO | qwen3_1_7b_grpo_3090.yaml | P0 (已完成) |
| RLCSD | qwen3_1_7b_rlcsd_3090.yaml | P0 (已完成) |
| OPSD | qwen3_1_7b_opsd_3090.yaml | P1 |
| RLSD | qwen3_1_7b_rlsd_3090.yaml | P1 |
| SDPO | qwen3_1_7b_sdpo_3090.yaml | P2 |
| SRPO | qwen3_1_7b_srpo_3090.yaml | P2 |

### 4.2 OPSD 3090 适配要点

```yaml
method: opsd
# OPSD 需要 full-logit distillation，显存开销更大
# 可能需要：
per_device_batch_size: 2           # 进一步降低
top_k_distill: 32                  # 使用 top-k 而非 full vocab
jsd_token_clip: 0.05              # 保持原有的 token clipping
```

### 4.3 RLSD 3090 适配要点

```yaml
method: rlsd
# RLSD 的显存开销和 GRPO 类似（不需要 full-vocab distillation）
# 可以用和 RLCSD 相同的 batch size
per_device_batch_size: 4
```

### 4.4 公平对比原则

- 所有方法用相同的 `max_train_samples: 60000`
- 所有方法用相同的 `num_epochs: 30`
- 所有方法用相同的 validation 协议
- 学习率统一 `1e-6`
- 只改变方法特定的超参数

---

## 5. Phase 4: 逻辑推理任务（Day 16-20）

> 目标：在 Knights & Knaves 上验证泛化性

### 5.1 KK 任务 3090 配置

创建 `configs/logic_kk/qwen3_1_7b_rlcsd_3090.yaml`：

```yaml
method: rlcsd
model_path: Qwen/Qwen3-1.7B
use_lora: false

learning_rate: 5e-6               # KK 任务原始用 5e-6
num_epochs: 30
per_device_batch_size: 4
group_size: 8
ppo_mini_batch_size: 8

# ... 其余参数同 math 配置

train_dataset: kk_4to8
val_dataset: kk_4to8_test,kk_9,kk_10,kk_11
output_dir: ./outputs/logic_kk/Qwen3-1.7B/rlcsd_3090
```

### 5.2 KK 数据生成

```bash
# 如果 kk 数据未下载，先下载
python scripts/download_data.py --dataset kk_4to8 --split train
python scripts/download_data.py --dataset kk_4to8_test --split val
```

---

## 6. Phase 5: 尝试 Qwen3-4B（Day 21-25）

> 目标：在更大模型上验证，挑战 3090 极限

### 6.1 4B 3090 极限配置

```yaml
method: rlcsd
model_path: Qwen/Qwen3-4B
use_lora: true                    # 关键：开启 LoRA 减少显存
# lora_r: 64                      # 由 _run_verl.sh 自动处理
# lora_alpha: 128

per_device_batch_size: 2          # 大幅降低
group_size: 8
ppo_mini_batch_size: 4

max_completion_length: 4096       # 缩短 response
actor_max_token_len_per_gpu: 8192

vllm_gpu_memory_utilization: 0.25  # vLLM 也要降低

rlcsd_k_max: 2                    # 减少 teacher forward 次数
```

### 6.2 4B 可能需要的额外优化

如果仍然 OOM，尝试：

```bash
# 1. 开启 optimizer offload
actor_rollout_ref.actor.fsdp_config.optimizer_offload=True

# 2. 开启 param offload (actor)
actor_rollout_ref.actor.fsdp_config.param_offload=True

# 3. 使用 gradient accumulation 替代大 batch
actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1
```

### 6.3 4B 成功标准

- [ ] 训练不 OOM（可能需要多次调参）
- [ ] 如果 4B 全参不行，LoRA 版本的 RLCSD 也能工作
- [ ] 至少跑 10 epochs 收集初步结果

---

## 7. Phase 6: 消融实验与分析（Day 26-30）

> 目标：验证关键设计选择的贡献

### 7.1 必做的消融

| 消融 | 改动 | 目的 |
|------|------|------|
| -K marginal | rlcsd_k_max: 1 | 验证 K-marginalization 的贡献 |
| +self hint | 修改 self_distill_main.py 允许自身作为 hint | 验证 self-exclusion |
| -contrast (用 e_c) | 切换到 rlsd 方法 | 验证 contrastive 的贡献 |

### 7.2 训练动态对比

从 SwanLab 导出以下曲线做对比：
- Actor entropy over steps
- Response length over steps
- Training reward over steps
- Validation accuracy over steps

---

## 8. 完整时间线

```
Week 1 (Day 1-5):
  Day 1-2: 环境安装 + 数据下载
  Day 3-5: GRPO on 1.7B 基线

Week 2 (Day 6-10):
  Day 6-10: RLCSD on 1.7B 核心复现

Week 3 (Day 11-15):
  Day 11-13: OPSD/RLSD baseline
  Day 14-15: SDPO/SRPO baseline

Week 4 (Day 16-20):
  Day 16-18: KK 逻辑推理任务
  Day 19-20: 结果整理 + 对比分析

Week 5 (Day 21-25):
  Day 21-24: 挑战 4B 模型
  Day 25: 4B 结果分析

Week 6 (Day 26-30):
  Day 26-28: 消融实验
  Day 29-30: 论文级结果整理
```

---

## 9. 风险与降级方案

### 风险 1：3090 显存不够跑 RLCSD

**降级方案**：
- 用 LoRA 替代全参训练
- 减小 K 到 2 甚至 1
- 缩短 max_completion_length 到 4096
- 如果以上都不行，只跑 GRPO + 分析代码，不训练 RLCSD

### 风险 2：训练时间过长

**估算**：
- 1.7B GRPO: ~2-3 天/30 epochs
- 1.7B RLCSD: ~4-5 天/30 epochs（teacher forward 额外开销）
- 4B RLCSD: ~7-10 天/30 epochs

**优化**：
- 减少 epochs 到 15-20
- 减少 max_train_samples 到 30000
- 只跑 math 任务，跳过 KK

### 风险 3：verl 框架兼容性问题

verl 可能对 3090 的支持不如 H20 完善。

**应对**：
- 遇到 NCCL 问题时，设置 `NCCL_P2P_DISABLE=1`
- 遇到 FlashAttention 问题时，设置 `FLASH_ATTENTION_FORCE_DISABLE=1`
- 遇到 CUDA kernel 问题时，检查 compute capability (3090 = 8.6)

---

## 10. 验收清单

### 必须完成

- [ ] GRPO on 1.7B 正常训练
- [ ] RLCSD on 1.7B 正常训练
- [ ] 训练曲线保存在 SwanLab
- [ ] 在 AMC23 上的 validation accuracy
- [ ] 训练动态对比图（entropy, length, reward）

### 加分项

- [ ] 所有 6 种方法的对比表格
- [ ] KK 逻辑推理结果
- [ ] Qwen3-4B 结果
- [ ] 消融实验结果
- [ ] 对原论文 Table 1 的部分复现
