# RLCSD 项目复现学习 — 第三轮增量笔记

> 对比前两轮：第一轮建立了项目全局认知，第二轮完成了 5 类面试能力结构化。
> 第三轮聚焦于：3090 适配、verl 框架内部机制、代码级实现细节、以及复现中会踩的工程坑。

---

## 1. verl 框架架构：从 monkey-patch 到 Ray actor 的完整链路

### 1.1 为什么用 monkey-patch 而不是继承

前两轮知道 `self_distill_main.py` 通过 monkey-patch 修改 `RayPPOTrainer`，但没理解为什么。

**根因**：verl 的 `RayPPOTrainer` 在 Ray actor 内部实例化（`SelfDistillTaskRunner.run()`），训练器的生命周期由 Ray 管理。如果用继承，需要修改 verl 的 TaskRunner 注册逻辑；而 monkey-patch 在 `if __name__ == "__main__"` 之前通过 `_apply_patches()` 完成，所有 patch 在 import 时生效，不需要修改 verl 源码。

```python
# self_distill_main.py:965-982
def _apply_patches():
    global _ORIGINAL_RLHF_BUILD_MESSAGES
    from verl.utils.dataset.rl_dataset import RLHFDataset
    if _ORIGINAL_RLHF_BUILD_MESSAGES is None:
        _ORIGINAL_RLHF_BUILD_MESSAGES = RLHFDataset._build_messages
    RLHFDataset._build_messages = _patched_rlhf_build_messages

    RayPPOTrainer._extract_problems_answers_solutions = _extract_problems_answers_solutions
    RayPPOTrainer._generate_rationales = _generate_rationales
    RayPPOTrainer._compute_teacher_log_probs = _compute_teacher_log_probs
    RayPPOTrainer._prepare_actor_update_batch = _prepare_actor_update_batch
    RayPPOTrainer._judge_rationales = _judge_rationales
    RayPPOTrainer._get_data_metric_overrides = _get_data_metric_overrides
    RayPPOTrainer._save_train_rollout = _save_train_rollout
```

**面试要点**：这不是 hack，而是 verl 设计的 intended usage — 它的 `main_ppo.py` 暴露了 `TaskRunner`，允许外部覆盖 trainer 行为。项目选择了最轻量的方式。

### 1.2 双重 patch 路径

`_apply_patches()` 被调用两次：
1. **Driver 端**：`if __name__ == "__main__"` 块中 import 时自动执行
2. **Ray actor 端**：`SelfDistillTaskRunner.run()` 内部再次调用 `apply_sd_patches()`

这是因为 Ray actor 在 fork 出去的子进程中运行，子进程需要重新 patch。这个设计保证了无论 Ray 怎么 fork，patch 都会生效。

---

## 2. teacher_forward_context：快照权重的深拷贝机制

### 2.1 原始实现 vs 直觉

前两轮理解 "snapshot 模式下 teacher 共享 actor 权重"，但没看到具体怎么实现的。

```python
# dp_actor.py:652-678
@contextmanager
def _teacher_forward_context(self):
    """Temporarily swap the actor into teacher mode for one or more forwards."""
    if self._teacher_mode in ("ema", "snapshot"):
        if self._teacher_shadow is None:
            yield None
            return
        backup = {}
        for name, param in self.actor_module.named_parameters():
            if name in self._teacher_shadow:
                backup[name] = param.data.detach().clone()   # 深拷贝当前权重
                param.data.copy_(self._teacher_shadow[name])  # 替换为 teacher 权重
        adapter_ctx = nullcontext()
    elif self._teacher_mode == "fixed" and hasattr(self.actor_module, "disable_adapter"):
        backup = None
        adapter_ctx = self.actor_module.disable_adapter()
    else:
        backup = None
        adapter_ctx = nullcontext()
    try:
        with adapter_ctx:
            yield True
    finally:
        if backup is not None:
            for name, param in self.actor_module.named_parameters():
                if name in backup:
                    param.data.copy_(backup[name])  # 恢复原始权重
```

**关键发现**：
- 这是一个 **context manager**，通过 yield 切换到 teacher 模式
- 对每个参数做 `clone()` + `copy_()` — 这意味着 teacher forward 期间会额外占用一份模型参数的显存
- 对 3090 来说，1.7B 模型额外 ~3.4GB，4B 模型额外 ~8GB
- 如果 `teacher_mode=fixed`（如 OPD），则不需要 backup/restore，直接用 `disable_adapter()`（LoRA）

**3090 影响**：teacher forward 的显存开销不只是 forward pass 本身，还有权重备份。对于 snapshot 模式，每个 micro-batch 的 teacher forward 都要 swap 权重 — 这解释了为什么 teacher forward 的实际开销比理论计算大。

### 2.2 整个训练步骤中的权重 swap 次数

对于 RLCSD，每个 micro-batch 需要做：
1. Teacher correct forward（1 次 swap）
2. Teacher wrong multi forward（1 次 swap）

总共 2 次 swap per micro-batch。如果 mini_batch_size=8, micro_batch_size=4, 那就是 2 * 2 = 4 次 swap。

---

## 3. Dynamic Batching 与 Teacher-aware Workload 计算

### 3.1 传统 dynamic batching

verl 的 `use_dynamic_bsz=True` 会根据 token 数动态分 micro-batch，避免显存溢出。核心是 `calculate_workload()` 函数。

### 3.2 Teacher-aware 版本

对于需要 teacher forward 的方法，`_prepare_update_micro_batches` 做了特殊处理：

```python
# dp_actor.py:802-848
def _prepare_update_micro_batches(self, mini_batch, needs_teacher_forward):
    ...
    if not needs_teacher_forward:
        micro_batches, _ = prepare_dynamic_batch(mini_batch, max_token_len=max_token_len, dp_group=dp_group)
        return micro_batches

    # Teacher-aware: 考虑 teacher mask 的 workload
    teacher_masks = [...]
    effective_workloads = calculate_workload(effective_seq_lens)
    for teacher_mask in teacher_masks:
        if teacher_mask.dim() == 3:  # Multi-context (RLCSD)
            teacher_effective_seq_lens = teacher_mask.sum(dim=-1)
            effective_workloads = effective_workloads + calculate_workload(teacher_effective_seq_lens).sum(dim=1)
        else:  # Single-context (OPSD/RLSD)
            teacher_effective_seq_lens = teacher_mask.sum(dim=1)
            effective_workloads = effective_workloads + calculate_workload(teacher_effective_seq_lens)
```

**新发现**：
- Multi-context teacher（RLCSD 的 K 个 wrong hints）的 workload 是 **K 个上下文的 workload 之和**
- 这意味着 RLCSD 的 micro-batch 大小会因为 K 个 wrong hints 的存在而被进一步压缩
- 这是 3090 上 RLCSD 显存开销的主要来源之一

---

## 4. RLCSD 的 Pad-to-DP 机制

### 4.1 问题背景

RLCSD 会在 group 级别过滤样本（全对或全错的 group 被丢弃），导致 batch size 不是 DP 的整数倍。

### 4.2 零 loss replica padding

```python
# self_distill_main.py:180-214
def _prepare_actor_update_batch(self, batch: DataProto) -> DataProto:
    if _cfg_get(self, "loss_mode", "vanilla") not in RLCSD_LOSS_MODES:
        return batch
    batch_size = len(batch)
    actor_dp_size = _get_actor_dp_size(self)
    if batch_size == 0 or actor_dp_size <= 1 or batch_size % actor_dp_size == 0:
        return batch  # 无需 padding

    pad_size = actor_dp_size - (batch_size % actor_dp_size)
    pad_indices = [idx % batch_size for idx in range(pad_size)]
    padded_tail = batch.select_idxs(pad_indices)  # 循环采样已有样本
    padded_tail.meta_info = dict(batch.meta_info)

    if "response_mask" in padded_tail.batch.keys():
        padded_tail.batch["response_mask"] = torch.zeros_like(padded_tail.batch["response_mask"])  # 全零 mask
    if "uid" in padded_tail.non_tensor_batch:
        padded_tail.non_tensor_batch["uid"] = np.asarray(
            [f"__rlcsd_pad__{i}" for i in range(pad_size)], dtype=object)
    actor_batch = DataProto.concat([batch, padded_tail])
    return actor_batch
```

**新发现**：
- Pad replica 的 `response_mask` 被设为全零，因此在 loss 计算中 `_sd_token_mean` 不会产生任何梯度
- Pad replica 的 `uid` 被标记为 `__rlcsd_pad__`，在后续的 group 分析中会被忽略
- Pad replica 的 `global_token_num` 被复制，确保 metric 聚合正确
- 这是防止 NCCL collective desync 的关键 — 如果 DP rank 间 batch size 不同，FSDP 的 all-reduce 会 hang

---

## 5. `_build_teacher_multi_batch_from_prompt_groups` 的 3D tensor 构建

### 5.1 3D tensor 的含义

RLCSD 需要 K 个 wrong hints 的 teacher forward。实现方式是将 `[batch, K, seq_len]` 的 3D tensor 逐列 forward：

```python
# dp_actor.py:707-767
@torch.no_grad()
def _teacher_forward_multi(self, model_inputs, temperature, calculate_entropy=True):
    valid_mask = model_inputs["valid_mask"].to(dtype=torch.bool)  # [batch, K]
    responses = model_inputs["responses"]
    batch_size, num_ctx = valid_mask.shape
    response_length = responses.shape[1]

    log_probs = torch.zeros((batch_size, num_ctx, response_length), ...)
    ...
    for ctx_idx in range(num_ctx):
        ctx_outputs = self._forward_micro_batch(
            {"input_ids": model_inputs["input_ids"][:, ctx_idx, ...], ...},
            ...)
        ctx_valid = valid_mask[:, ctx_idx].to(dtype=log_probs.dtype).unsqueeze(-1)
        log_probs[:, ctx_idx, :] = ctx_outputs["log_probs"] * ctx_valid  # 无效 slot 用 0 填充
```

**新发现**：
- 每个 ctx slot 独立 forward，通过 `valid_mask` 屏蔽无效 slot
- 无效 slot（当 K 不足时）的 log_probs 被设为 0，而无效 slot 的 `teacher_wrong_multi_lp` 在 loss 计算中被 masked_fill 为 `-inf`
- 这意味着无效 slot 不会影响 logsumexp 计算

### 5.2 空 slot 的填充策略

```python
# self_distill_main.py:467-528
# 无效 slot 用第一个 prompt 的副本填充
for sample_idx, prompt_group in enumerate(teacher_prompt_groups):
    for group_idx in range(max_group_size):
        real = group_idx < len(prompt_group)
        prompt = prompt_group[group_idx] if real else prompt_group[0]  # 复制第一个
        flat_prompts.append(prompt)
        flat_responses.append(responses[sample_idx])
        flat_indices.append((sample_idx, group_idx, real))
```

**为什么这样设计**：verl 的 FSDP2 要求所有 DP rank 执行相同的 forward pass 路径（包括相同的 CUDA kernel 调用）。如果某些 rank 的 valid_mask 列数不同，NCCL 会 desync。所以必须让所有 rank 都 forward 完整的 `max_group_size` 列，只是无效列的梯度被 zero 掉。

---

## 6. KL loss 的条件禁用

### 6.1 配置中的 KL 策略

```bash
# _run_verl.sh:548
actor_rollout_ref.actor.kl_loss_coef=$(if [ -n "$KL_LOSS_COEF" ] && [ "$KL_LOSS_COEF" != "None" ]; then
    echo "$KL_LOSS_COEF"
else
    case "$METHOD" in rlsd|sdpo|srpo|opsd|opd) echo "0";; *) echo "0.001";; esac
fi)
```

**新发现**：
- RLCSD/RLSD/SDPO/SRPO/OPSD 的 `kl_loss_coef=0`，而 GRPO/PPO 的默认是 `0.001`
- 原因：这些方法通过 teacher 的 privileged context 隐式约束了策略，不需要显式 KL 惩罚
- 但 `use_kl_loss=True` 仍然被设置，只是系数为 0 — 这保证了 `ref_log_prob` 仍然被计算，只是不参与 loss

### 6.2 KL 系数对训练稳定性的影响

从训练日志看：
- KL=0：RLCSD 策略可以自由偏离 base，依赖 teacher 的对比信号引导
- KL=0.001（GRPO/PPO）：策略被锚定在 base 附近

**面试要点**：这不是"RLCSD 不需要 KL 约束"，而是"RLCSD 的 teacher 对比机制本身就提供了比 KL 更强的约束 — 它直接约束了 token 级别的行为，而不是分布级别的距离"。

---

## 7. Reward 函数的工程细节

### 7.1 三种 Reward 函数

```python
# verl_reward.py:70-85
def compute_score(data_source, solution_str, ground_truth, extra_info=None, **kwargs):
    src = str(data_source).strip().lower()
    if src in CODE_DATA_SOURCES:  # apps, codecontests, codeforces, taco
        return _compute_code_score(solution_str, ground_truth)
    if src in KK_DATA_SOURCES:
        return _compute_kk_score(solution_str, ground_truth)
    return _compute_math_score(solution_str, ground_truth)  # 默认
```

### 7.2 Math reward 的完整逻辑

```python
def _compute_math_score(solution_str, ground_truth):
    predicted = extract_boxed_answer(solution_str)  # 从 \boxed{} 提取
    formatted = 1.0 if predicted is not None else 0.0  # 格式分
    correct = grade_boxed_answer(predicted, ground_truth) if predicted is not None else False
    return {"score": 1.0 if correct else 0.0, "acc": 1.0 if correct else 0.0, "formatted": formatted}
```

**新发现**：
- `formatted` 分数被返回但没被直接使用 — 它通过 verl 的 `token_level_rewards` 机制传递到 advantage 计算
- `score` 和 `acc` 是同一个值（0 或 1），是 binary reward
- 对于 OPSD 的 JSD distillation，`formatted` 分数可以被用来调制 distillation 权重，但 RLCSD 没有使用这个信号

### 7.3 extract_boxed_answer 的 robustness

```python
def extract_boxed_answer(text):
    idx = text.rfind("\\boxed")  # 从最后一个 \boxed 开始
    if idx < 0:
        return None
    i = idx
    num_left_braces = 0
    while i < len(text):
        if text[i] == "{":
            num_left_braces += 1
        if text[i] == "}":
            num_left_braces -= 1
            if num_left_braces == 0:
                right_brace_idx = i
                break
        i += 1
    if right_brace_idx is None:
        return None
    boxed_str = text[idx:right_brace_idx + 1]
    if boxed_str.startswith("\\boxed{") and boxed_str.endswith("}"):
        return boxed_str[7:-1].strip()
    return None
```

**新发现**：
- 这个解析器处理嵌套大括号（如 `\boxed{\frac{1}{2}}`）
- 使用 `rfind` 而不是 `find` — 优先取最后一个 `\boxed{}`
- 不处理 `\boxed` 后面不紧跟 `{` 的情况（如 `\boxed \frac{1}{2}`）
- 在 3090 上，这个解析在 CPU 端执行，不在 GPU 上，所以不影响训练速度

---

## 8. OPD 框架 vs RLCSD 框架的区别

### 8.1 OPD 使用独立的 vLLM teacher

```python
# _run_verl.sh:446-468
if [ "$METHOD" = "opd" ]; then
    DISTILL_ARGS=(
        distillation.enabled=True
        distillation.teacher_model.model_path=${TEACHER_MODEL_PATH}
        distillation.teacher_model.inference.name=vllm
        distillation.teacher_model.inference.tensor_model_parallel_size=${TEACHER_TP_SIZE}
        ...)
fi
```

**新发现**：
- OPD 用独立的 vLLM 实例做 teacher inference（`distillation.teacher_model`）
- RLCSD 用 actor 自身的 FSDP 做 teacher forward（`_teacher_forward_context`）
- 这意味着 OPD 的 teacher 和 student 可以在不同的 GPU 上运行
- RLCSD 的 teacher 必须和 actor 在同一组 GPU 上运行

### 8.2 主入口的区别

```python
# _run_verl.sh:491-495
case "$METHOD" in
    grpo|opd) MAIN=verl.trainer.main_ppo ;;  # OPD 用 verl 原生入口
    *)        MAIN=src.self_distill_main ;;  # RLCSD/RLSD/SDPO/SRPO 用自定义入口
esac
```

**新发现**：
- OPD 走的是 verl 原生的 `main_ppo.py`，不需要 monkey-patch
- RLCSD/RLSD/SDPO/SRPO 走自定义的 `self_distill_main.py`
- OPD 的 distillation 框架是 verl 内置的，RLCSD 的是项目自己实现的

---

## 9. 3090 适配的具体技术方案

### 9.1 显存预算分析（Qwen3-1.7B）

| 组件 | H20 (96GB) | 3090 (24GB) |
|------|-----------|-------------|
| Actor FSDP2 params (bf16) | ~3.4GB | ~3.4GB (per GPU) |
| Optimizer states (AdamW) | ~13.6GB | ~13.6GB per GPU |
| Gradients | ~3.4GB | ~3.4GB per GPU |
| Teacher backup weights | ~3.4GB | ~3.4GB per GPU |
| Forward activations | ~5GB | ~5GB per GPU |
| vLLM KV cache | ~10GB | ~5GB (降低 util) |
| Total | ~39GB | ~34GB (刚好!) |

**结论**：1.7B 在 3090 上非常紧但可行，4B 几乎不可能全参训练。

### 9.2 关键优化参数

```yaml
# 3090 适配核心参数
per_device_batch_size: 4           # 原始 8, 减半
max_completion_length: 8192        # 原始 16384, 缩短
actor_max_token_len_per_gpu: 16384 # 原始 40960
vllm_gpu_memory_utilization: 0.3   # 原始 0.6
rlcsd_k_max: 2                     # 原始 4, 减少 teacher forward 次数
ppo_micro_batch_size_per_gpu: 2    # 原始 4
```

### 9.3 NCCL 兼容性

3090 支持 PCIe 4.0，NVLink 不可用。如果遇到 NCCL 性能问题：
```bash
export NCCL_P2P_DISABLE=1       # 禁用 P2P 传输
export NCCL_IB_DISABLE=1        # 禁用 InfiniBand
export OMP_NUM_THREADS=4         # 控制 CPU 线程数
```

---

## 10. 训练日志中的关键指标含义

### 10.1 RLCSD 特有指标

| 指标 | 含义 | 健康范围 |
|------|------|---------|
| `rlcsd/aborted_ratio` | 全对或全错的 group 比例 | < 0.3 |
| `rlcsd/valid_group_ratio` | 有效 group 比例 | > 0.7 |
| `rlcsd_selected_token_count` | contrastive signal 被激活的 token 数 | 20-30% of total |
| `rlcsd_response_token_count` | 总 response token 数 | - |
| `rlcsd_sample_count` | 有效 sample 数 | - |
| `rlcsd_K_valid_mean` | 每个 sample 实际使用的 K 值 | 接近 rlcsd_k_max |
| `rlcsd_e_ctr_mean` | contrastive signal 的平均值 | - |
| `rlcsd_e_ctr_abs_mean` | contrastive signal 的绝对值平均 | - |

### 10.2 训练稳定性指标

| 指标 | 含义 | 异常信号 |
|------|------|---------|
| `actor/entropy` | 策略的熵 | 持续上升 = entropy explosion |
| `response_length/mean` | 平均 response 长度 | 持续下降 = style collapse |
| `actor/pg_clipfrac` | PPO clip 触发比例 | > 0.5 说明更新步长过大 |
| `ppo_kl` | 策略 KL 散度 | > 0.1 说明偏离 base 过多 |

---

## 11. 复现顺序与验证策略

### 11.1 最小验证路径

```
Step 1: 环境检查 (1天)
  → 确认 8x3090 都可用
  → 安装依赖，跑通 import

Step 2: GRPO on 1.7B (2-3天)
  → 验证训练能跑通
  → 确认 reward 曲线增长
  → 确认 validation accuracy

Step 3: RLCSD on 1.7B (3-4天)
  → 验证 teacher forward 不 OOM
  → 确认 contrastive signal 的分布
  → 对比 GRPO 和 RLCSD 的 validation accuracy

Step 4: OPSD/RLSD baseline (3-4天)
  → 对比三种方法的训练曲线

Step 5: 消融实验 (2-3天)
  → 验证 K-marginalization 的贡献
  → 验证 self-exclusion 的影响
```

### 11.2 失败降级路径

如果 1.7B RLCSD 在 3090 上 OOM：
1. 尝试 LoRA（r=64, alpha=128）
2. 降低 rlcsd_k_max 到 1
3. 缩短 max_completion_length 到 4096
4. 如果仍然 OOM，只跑 GRPO + 分析代码，不训练 RLCSD

---

## 12. 代码级理解：loss 计算中的 sign-preserving clamp

### 12.1 完整的 clamp 逻辑

```python
# core_algos.py:2964-2968
raw_mod_adv = advantages + residual_for_adv
mod_adv = torch.where(
    advantages > 0,
    raw_mod_adv.clamp_min(0.0),      # 正 advantage 的修正值不低于 0
    torch.where(advantages < 0,
        raw_mod_adv.clamp_max(0.0),   # 负 advantage 的修正值不高于 0
        torch.zeros_like(raw_mod_adv)))  # 零 advantage 保持 0
```

**新发现**：
- 这个 `torch.where` 嵌套是 RLCSD 保证 "sign-preserving" 的关键实现
- 对于正 advantage：修正后的 advantage 至少为 0（不会因为负的 contrastive signal 把正的 advantage 翻转）
- 对于负 advantage：修正后的 advantage 至多为 0
- 对于零 advantage：保持 0

**面试追问**：如果去掉这个 clamp 会怎样？
→ 对比 contrastive signal 可能把一个正的 advantage 翻转为负的，导致 "good response 被惩罚"。这是 style drift 的反向 — "contrastive drift"。

### 12.2 selected vs nonselected 的分离 loss

```python
# core_algos.py:2972-2987
nonselected_mask = response_mask * (1.0 - selected_float)
selected_mask = response_mask * selected_float

surr_nonselected1 = ratio * advantages
surr_nonselected2 = ratio_clamped * advantages
nonselected_per_token_loss = -torch.min(surr_nonselected1, surr_nonselected2)

surr_selected1 = ratio * mod_adv
surr_selected2 = ratio_clamped * mod_adv
selected_per_token_loss = -torch.min(surr_selected1, surr_selected2)

loss = nonselected_loss + eta * selected_loss
```

**新发现**：
- Nonselected token 只用 GRPO advantage（无 contrastive 修正）
- Selected token 用 mod_adv（有 contrastive 修正）
- 两个 loss 通过 `eta` 权重混合
- 这意味着对于 `|residual| < delta` 的 token，GRPO loss 完全不受 contrastive signal 影响
- 这是一个 **sparse attention** 机制：只在 "content-heavy" 位置（高 e_ctr）上施加 contrastive 正则化

---

## 13. 数据流完整追踪

### 13.1 从原始数据到训练 batch 的完整路径

```
1. Dataset → RLHFDataset._patched_rlhf_build_messages()
   → 应用 chat template + \boxed{} instruction

2. DataProto → custom_build_rollout_batch()
   → 保存原始 problem 到 extra_info

3. Rollout → vLLM generate responses
   → 通过 reward function 评分
   → uid 标记 group

4. Trainer → _compute_rlcsd_teacher_inputs()
   → 按 uid 分组
   → 过滤全对/全错 group
   → 构建 positive/negative teacher prompts
   → 构建 3D wrong hint tensor

5. Actor → _teacher_forward() × 1 + _teacher_forward_multi() × 1
   → 计算 teacher log probs

6. Loss → compute_policy_loss_rlcsd()
   → K-marginalize wrong log probs
   → 计算 contrastive signal
   → sign-preserving clamp + selected token threshold
   → GRPO loss + eta * contrastive loss

7. Metrics → _judge_rationales() + _get_data_metric_overrides()
   → 返回 RLCSD 特有指标
```

---

## 14. 总结：复现中最容易踩的 5 个坑

1. **显存不足**：RLCSD 的 teacher forward 需要额外的权重备份（snapshot 模式），实际显存开销比理论值大 1.5-2x

2. **NCCL hang**：DP 对齐是 RLCSD 的硬约束。如果 batch size 不是 DP 的整数倍，必须用 zero-loss replica padding。遇到 hang 时先检查 `rlcsd/actor_pad_count` 是否 > 0

3. **Dynamic batching 的 edge case**：teacher-aware workload 计算可能在 3090 上产生异常小的 micro-batch，导致训练极慢。解决方法是降低 `ppo_max_token_len_per_gpu`

4. **Reward 全对或全错**：如果数据太简单（全对）或太难（全错），RLCSD 会 abort 大量 group。检查 `rlcsd/aborted_ratio`，如果 > 0.5 需要调整数据难度

5. **Teacher prompt 一致性**：positive 和 negative teacher prompt 必须在 token 级别对齐。如果 chat template 或 privileged text 格式变化，会破坏 RLCSD 的对比结构。用 `diagnose_prompt_alignment.py` 验证
