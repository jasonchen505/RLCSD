# LLM 后训练 & Agent 方向面试准备手册

> 基于 RLCSD 项目的深度技术拆解，面向找 LLM 算法实习的 MS 在读生

---

## 目录

1. [项目速览：RLCSD 是什么](#1-项目速览)
2. [核心技术深挖：Privilege-Induced Style Drift](#2-核心问题诊断)
3. [RLCSD 三阶段 Pipeline 详解](#3-三阶段-pipeline)
4. [RL 训练框架基础：GRPO / PPO / verl](#4-rl-训练框架基础)
5. [On-Policy Self-Distillation (OPSD) 全家族对比](#5-opsd-全家族对比)
6. [代码实现关键路径解读](#6-代码关键路径)
7. [面试高频问题 & 深挖点](#7-面试高频问题)
8. [自我介绍话术模板](#8-自我介绍话术)
9. [LLM 后训练领域速查知识库](#9-后训练知识库)

---

## 1. 项目速览

### 一句话概括

RLCSD (Reinforcement Learning with Contrastive On-Policy Self-Distillation) 通过**对比正确/错误 hint 的 token-level 分布差异**，消除 on-policy self-distillation 中的 **privilege-induced style drift**，在 GRPO 框架中注入更纯净的细粒度信用分配信号。

### 核心创新点（面试必讲）

| 创新 | 关键词 | 为什么重要 |
|------|--------|-----------|
| 诊断 privilege-induced style drift | style vs task tokens | 发现现有 OPSD 方法的 token-level 信号被 style tokens 主导（0.263 vs 0.083）|
| 对比消融 (Contrastive Cancellation) | symmetric template, K-marginalize | 通过正确/错误 hint 的 log-prob 差值消除共享 style 成分 |
| Verifier-Anchored Modulation | sign-preserving clamp | 不替代 GRPO 的 A_ORM，而是作为 per-token 调制，保持方向安全 |
| Two-Path Loss | independent normalization | 未调制 token 和调制 token 独立归一化，避免信号稀释 |

### 实验规模

- 模型: Qwen3-1.7B/4B/8B, Olmo-3-7B-Think
- 任务: 数学推理 (AMC23/AIME24/AIME25) + 逻辑推理 (Knights & Knaves 4-11 roles)
- 硬件: 8x H20 GPU, full-parameter training
- 关键结果: 比 Base 模型平均 +4.3 (math) / +10.9 (logic) @1.7B; 在 OOD KK 11-role 上 +21.0 @8B

---

## 2. 核心问题诊断：Privilege-Induced Style Drift

### 这是什么？

On-Policy Self-Distillation (OPSD) 中，teacher 被赋予 privileged context（如正确答案/解题过程），但这个条件不仅让 teacher 在 **task-bearing tokens**（数字、算符、数学符号）上更确信，还会系统性地改变 **style tokens**（格式、语气词、discourse markers）的分布——更短、更武断、抑制探索性 hedge。

### 量化证据

```
Per-rollout mean |e_{c,t}|:
  Style tokens: 0.263  ← 3x 更大！
  Task tokens:  0.083
```

这意味着 teacher-student 的 log-prob gap **大部分来自 style tokens**，真正决定答案的 task tokens 反而被稀释。

### 两种 Failure Mode

| Failure Mode | 表现 | 受影响方法 |
|-------------|------|-----------|
| Entropy explosion → collapse | entropy 快速增长，length 爆炸，reward 骤降 | OPSD, SDPO, SRPO |
| Premature length shrinkage | response 长度持续缩短，限制长链推理 | RLSD |

### 面试深挖点

**Q: 你怎么定义 "style tokens" 和 "task tokens" 的？词表怎么划分的？**
> A: 按照功能划分。Style set 包含格式和 discourse markers（如 "Wait", "Therefore", "\n\n"）；Task set 包含 numerals, operators, math symbols。划分细节在 Appendix vocab-split 中。核心观察是：分布分离几乎无重叠。

**Q: 为什么 style drift 会导致 entropy explosion？**
> A: 当 teacher 在 style tokens 上给出不同于 student 的分布时，student 被推向一个"不自然"的风格。这种偏移不断累积，使 student 的策略分布越来越分散（entropy 增大），最终不稳定。

**Q: 为什么 RLSD 会导致 length shrinkage？**
> A: RLSD 用 teacher-student gap 调制 advantage 的幅度，但这个 gap 主要来自 style tokens。当 gap 持续影响 advantage 时，模型倾向于生成更短、更"确定性"的回复来降低这种 gap，导致 length 退化。

---

## 3. RLCSD 三阶段 Pipeline 详解

### Stage 1: Rollout Sampling & Partitioning

```
对每个 query x:
  1. 从 student π_S 采样 G 条 rollout {y^(g)}
  2. Rule-based verifier 判对错 → binary reward r ∈ {0,1}
  3. 分为 correct set G+ 和 incorrect set G-
  4. 若 G+ 或 G- 为空 → 丢弃（GRPO group normalization 下该组 advantage=0）
```

**代码路径**: `self_distill_main.py:_compute_rlcsd_teacher_inputs`

**面试要点**: 这和 GRPO 的 rollout 策略完全一致，只是多了分组和排除自身逻辑。

### Stage 2: Contrastive Token-Level Signal

核心公式：

```
e_{ctr,t} = log π_T(y_t | x, y*_c, y_<t) - log (1/K) Σ_k π_T(y_t | x, y*_{w,k}, y_<t)

其中:
  y*_c  ~ G+ \ {y}  (从正确组中排除自身取一个)
  {y*_w,k} ~ G- \ {y}  (从错误组中排除自身取 K 个)
```

#### 两个关键 Refinement

**Refinement 1: K-marginalized negative hints**

问题：错误解高度异质化，随机取一个 negative hint 可能和 target rollout 错误类型不同，导致对比信号方向错误。

解决：取 K 个独立 negative hints，取概率均值。实验中 K=4。

**量化效果**：单个 negative hint 的 wrong-sign rate 51% → K-marginalized 后 <8%

**Refinement 2: Exclude target rollout from hint pool**

问题：如果用 rollout y 自身作为 hint，teacher 分布会极端 over-confident（P_T > 1-10^-5 的 token 比例上升约 30%），破坏 token-level uniqueness。

解决：从 G±\{y} 中采样，永远不用自身。

#### 为什么对比能消除 style drift？

因为正负 hint 使用**完全相同的 prompt template**（byte-for-byte identical），teacher 对 style 的偏移在两个分支中是共享的，相减时抵消，留下的是对 task content 的响应。

### Stage 3: Verifier-Anchored Modulation & Two-Path Loss

```
Step 1: Soft normalization
  r_t = λ · tanh(e_{ctr,t} / τ)    ∈ (-λ, λ)

Step 2: Token-level mask
  m_t = 1(|r_t| > δ)    (约 20-30% tokens 被选中)

Step 3: Sign-preserving clamp
  Ã_t = max(0, A_ORM + r_t)  if A_ORM ≥ 0
  Ã_t = min(0, A_ORM + r_t)  if A_ORM < 0

Step 4: Two-path loss
  L = (1/|U|) Σ_{t∈U} g_t(A_ORM; θ) + η · (1/|M|) Σ_{t∈M} g_t(Ã_t; θ)

  U = {t: m_t=0} (unmodulated),  M = {t: m_t=1} (modulated)
  g_t(A; θ) = min(ρ_t·A, clip(ρ_t, 1-ε, 1+ε)·A)  (PPO clip)
```

### 关键超参数

| 参数 | 默认值 | 含义 |
|------|--------|------|
| K (rlcsd_k_max) | 4 | 负 hint 边际化数量 |
| τ (rlcsd_tau) | 0.02 | tanh 软阈值斜率 |
| λ (beta) | 1.0 | r_t 缩放因子 |
| δ (rlcsd_delta) | 0.02 | token mask 阈值 |
| η (rlcsd_eta) | 1.0 | 调制路径权重 |
| ε (epsilon) | 0.2 | PPO clip 范围 |
| residual clip | [-2.0, 2.0] | residual 截断范围 |

### 面试深挖点

**Q: 为什么 tanh 而不是直接用 e_ctr？**
> A: e_ctr 可能有 heavy-tailed 分布，个别 outlier token 会主导优化。tanh 压缩到 (-1,1) 后乘以 λ，保证 bounded modulation。

**Q: 为什么用 sign-preserving clamp 而不是直接加？**
> A: 保证 contrastive modulation 不会**反转** verifier 确定的方向。A_ORM > 0 时，modulated advantage 也 ≥ 0。这是 "verifier-anchored" 的含义——GRPO 的 outcome reward 决定方向，contrastive signal 只调制幅度。

**Q: 为什么 two-path 要独立归一化而不是全局平均？**
> A: 如果全局平均，modulated tokens 只占 20-30%，其信号会被 unmodulated tokens 稀释，modulated path 的有效权重随 batch 波动。独立归一化使 η 成为唯一的、稳定的控制参数。

---

## 4. RL 训练框架基础

### GRPO (Group Relative Policy Optimization)

```
对每个 query x:
  采样 G 条 rollout, 得到 rewards R^(g) ∈ {0,1}
  A_ORM^(g) = (R^(g) - μ_G) / (σ_G + ε)    ← group-relative normalization
  L_GRPO = -E[min(ρ_t·A_ORM, clip(ρ_t, 1-ε, 1+ε)·A_ORM)]
```

**与 PPO 的区别**: 不需要 critic/value network，用 group 内 reward 的均值/方差归一化代替 baseline。这简化了训练但只有 outcome-level 信号。

### PPO Clipped Surrogate

```
L = -E_t[min(ρ_t·A_t, clip(ρ_t, 1-ε, 1+ε)·A_t)]

ρ_t = π_θ(y_t|y_{<t}, x) / π_{θ_old}(y_t|y_{<t}, x)  ← importance ratio
```

**Dual-clip PPO**: 额外加了下界 clip（clip_ratio_c），防止 positive advantage 的 loss 在 ratio 太小时被过度惩罚。

### Importance Sampling (IS) Correction

当 rollout policy 和 current policy 不同时（如 bypass mode），需要 IS 权重修正：

```
w = π_current / π_rollout  (truncated at threshold)
```

项目中支持 token-level 和 sequence-level IS，以及 rejection sampling。

### verl 框架

verl 是字节跳动开源的 RLHF 训练框架，支持：
- 分布式训练 (FSDP/Megatron)
- vLLM 做 rollout 生成
- 多种 advantage estimator (GAE, GRPO, RLOO, REINFORCE++ 等)
- 注册式 policy loss（通过 `@register_policy_loss` 装饰器）

RLCSD 通过 monkey-patch 方式扩展 verl：
- `self_distill_main.py` → 覆盖 trainer 的 teacher context 构建逻辑
- `core_algos.py` → 注册 `rlcsd`, `opsd_ectr`, `rlsd_ectr` loss

---

## 5. OPSD 全家族对比

| 方法 | 信号来源 | 损失类型 | 优势调制 | 关键特点 |
|------|---------|---------|---------|---------|
| **GRPO** | Outcome reward only | PPO-clip | No | 无 token-level 信号 |
| **OPSD** | Teacher (GT solution) | Forward KL (β=0) | No | Dense distillation, but style drift |
| **SDPO** | Teacher (GT solution) | JSD (α=0.5) | No | Top-k + IS correction |
| **SRPO** | 混合 | Correct→GRPO, Wrong→SDPO | No | Sample-level routing |
| **RLSD** | Teacher (GT solution) | PPO-clip + evidence ratio | Yes (scalar) | Length shrinkage 问题 |
| **RLCSD** | 对比正确/错误 rollout | PPO-clip + contrastive modulation | Yes (per-token) | 消除 style drift |
| **OPSD-ECTR** | 对比正确/错误 rollout | JSD with CFG target | No | 将 contrastive 接入 OPSD |
| **RLSD-ECTR** | 对比正确/错误 rollout | PPO-clip + contrastive ratio | Yes (scalar) | 将 contrastive 接入 RLSD |

### 关键观察

1. **Hint source 不重要**：用 GT solution vs model's own correct rollout，性能几乎无差别
2. **Contrast 才重要**：加上 contrast 后，OPSD/RLSD/RLCSD 都一致提升
3. **Contrast 是 method-agnostic 的**：可以作为 plug-in 组件

---

## 6. 代码关键路径

### 数据流概览

```
1. Dataset → build_rollout_messages() → student rollout prompt
2. vLLM rollout → responses + log_probs
3. Verifier → binary rewards (extract_boxed_answer → grade_boxed_answer)
4. _compute_rlcsd_teacher_inputs():
   - 按 uid 分组 rollout
   - 从 G+ 取 positive hint, G- 取 K negative hints
   - 构建 teacher prompt (identical template)
   - 返回 teacher_correct/teacher_wrong_multi DataProto
5. Teacher forward → teacher log_probs (positive + K negative)
6. compute_policy_loss_rlcsd():
   - K-marginalize negative branch
   - Compute e_ctr, tanh squash, mask, sign-preserving clamp
   - Two-path PPO-clip loss
```

### 关键代码位置

| 功能 | 文件 | 行号/函数 |
|------|------|----------|
| RLCSD loss 计算 | `core_algos.py` | `compute_policy_loss_rlcsd` (L2900-2999) |
| Teacher context 构建 | `self_distill_main.py` | `_compute_rlcsd_teacher_inputs` (L531-772) |
| Prompt template | `opsd_format.py` | `build_teacher_messages` (L197-235) |
| K-marginalization | `core_algos.py` | L2941-2948 (logsumexp masking) |
| Sign-preserving clamp | `core_algos.py` | L2964-2968 (torch.where) |
| Two-path loss | `core_algos.py` | L2971-2987 (independent mean) |
| Answer extraction | `opsd_format.py` | `extract_boxed_answer` (L238-266) |
| Math grading | `opsd_format.py` | `grade_boxed_answer` (L341-364) |

### OPSD-ECTR 的 CFG-style target

```python
# core_algos.py L2777-2779
guided_logits = (1.0 + alpha) * correct_dist - alpha * wrong_clamped
guided_log_probs = guided_logits - logsumexp(guided_logits, dim=-1)
```

这是 Classifier-Free Guidance 的思想：将正确 teacher 的 log-prob 放大，减去错误 teacher 的 log-prob，得到一个"增强版"蒸馏目标。α=0 退化为 vanilla OPSD。

---

## 7. 面试高频问题 & 深挖点

### Part A: RL 基础

**Q1: PPO 的 clipped surrogate objective 是什么？为什么要 clip？**

> L = -E[min(ρ_t·A_t, clip(ρ_t, 1-ε, 1+ε)·A_t)]
>
> Clip 防止 importance ratio ρ_t 偏离 1 太远，避免过大的策略更新导致训练不稳定。这是 Trust Region Optimization 的近似。

**Q2: GRPO 相比 PPO 做了什么简化？**

> 去掉了 critic/value network。用同一 query 的 G 条 rollout 的 reward 均值/方差做 group-relative normalization 来代替 GAE advantage estimation。优势：更简单、不需要额外的 value 模型；劣势：只有 outcome-level 信号，对长链推理信用分配粗糙。

**Q3: 什么是 importance sampling？在 RL 训练中什么时候需要？**

> 当 rollout 由旧策略 π_{θ_old} 生成，但要更新到新策略 π_θ 时，需要 IS 权重 ρ = π_θ/π_{θ_old} 来修正分布偏移。PPO 通过 clip 隐式处理 IS；在 bypass mode 或 off-policy 场景下需要显式 IS 权重 + truncation。

**Q4: REINFORCE 和 PPO 的核心区别是什么？**

> REINFORCE: L = -E[log π(a|s) · A] — 直接用 log prob 乘 advantage，方差大
> PPO: L = -E[min(ρ·A, clip(ρ)·A)] — 用 importance ratio 做 clipping，更稳定
> REINFORCE++: 加了 token-level return 和 whitening

### Part B: Distillation & Self-Distillation

**Q5: On-Policy Distillation 和 Off-Policy Distillation 的区别？**

> On-Policy: teacher 在 student 自己采样的 rollout 上计算 log-probs，减少 exposure bias
> Off-Policy: teacher 在 dataset 的 solution 上计算，类似 SFT 但用 KL loss
> OPSD 特殊之处：student 和 teacher 是同一个模型，只是条件不同（有/无 privileged context）

**Q6: Forward KL vs Reverse KL vs JSD 在蒸馏中各有什么特点？**

> Forward KL (β=0): KL(teacher || student) — "mean-seeking"，student 会覆盖 teacher 的所有模式，可能导致 mode-covering
> Reverse KL (β=1): KL(student || teacher) — "mode-seeking"，student 聚焦 teacher 的高概率区域
> JSD (0<β<1): 对称的，介于两者之间，更稳定
> OPSD 默认 β=0 (forward KL)，SDPO 默认 α=0.5 (JSD)

**Q7: Top-k logit distillation 是什么？为什么需要？**

> 蒸馏时只取 teacher 最高概率的 top-k 个 token 做 KL，加一个 tail bucket 捕获剩余概率。好处：(1) 减少计算量；(2) 避免低概率噪声 token 的干扰；(3) 保持概率归一化。

### Part C: RLCSD 核心

**Q8: 用一句话解释 privilege-induced style drift。**

> 给 teacher 提供 privileged context（正确解）后，它不仅在 task-bearing tokens 上更确信，还在 style/formatting tokens 上系统性偏移，导致 token-level 信号被 style 主导。

**Q9: 对比消融为什么能消除 style drift？**

> 因为正负 hint 使用完全相同的 prompt template（"Reference Solution" framing, "Correct final answer" label），teacher 对 style 的偏移在两个分支中是共享的，相减抵消，留下的是对 task content 的响应。类似 CFG (Classifier-Free Guidance) 的思想。

**Q10: K-marginalization 解决了什么问题？**

> 解决 "noisy negative contrast"：错误解高度异质化，随机取一个 negative hint 可能和 target rollout 错误类型不同，导致对比信号方向不确定。K 个 negative hints 的概率均值让信号对 error-type mismatch 更鲁棒。量化：wrong-sign rate 从 51% 降到 <8%。

**Q11: Sign-preserving clamp 的作用是什么？**

> 保证 contrastive modulation 不会反转 GRPO advantage 的方向。A_ORM > 0 时 Ã_t ≥ 0，A_ORM < 0 时 Ã_t ≤ 0。这让 GRPO 的 verifier 始终决定 update direction，contrastive signal 只调制幅度。

**Q12: 为什么 two-path 要独立归一化？**

> 如果全局平均，modulated tokens 只占 20-30%，其信号会被 unmodulated tokens 稀释。独立归一化使 η 成为唯一控制参数，不随 batch 中 modulated token 的比例波动。

**Q13: RLCSD 和 RLSD 的核心区别是什么？**

> RLSD: 用 teacher_student gap (e_c = teacher_lp - student_lp) 调制 advantage
> RLCSD: 用 contrastive gap (e_ctr = teacher_correct_lp - log_marginal_wrong_lp) 调制 advantage
>
> 关键区别：RLCSD 的 e_ctr 消除了 style drift，而 RLSD 的 e_c 包含了 style drift。这导致 RLSD 出现 length shrinkage，RLCSD 保持稳定。

**Q14: self-exclusion（排除自身）为什么重要？**

> 如果 rollout y 被用作自己的 hint，teacher 分布会极端 over-confident（高概率 token 比例 +30%），破坏 e_ctr 意图捕获的 token-level uniqueness。排除自身后，teacher 看到的是"另一个 rollout"的解，分布更自然。

### Part D: 工程实践

**Q15: vLLM 在 RL 训练中扮演什么角色？**

> vLLM 做 rollout generation（高吞吐推理），训练时用 verl 框架做 forward/backward。Rollout 和 training 可以异步进行。

**Q16: teacher model 怎么实现？和 student 是同一个模型吗？**

> 是同一个模型。Teacher 是 student 的 snapshot（每隔 N 步刷新一次）。Teacher forward 时加上 privileged context，但不更新参数（stop gradient）。

**Q17: 训练数据的 difficulty filtering 是怎么做的？**

> DeepMath-103K 按难度分级，不同模型用不同级别：1.7B 用 level 5-7，4B 用 6-8，8B 用 7-10。这确保训练数据对模型来说"不太简单也不太难"。

**Q18: Binary reward（0/1）和 continuous reward 各有什么优劣？**

> Binary: 简单、不需要训练 reward model、适合有 verifiable answer 的任务（数学、逻辑）
> Continuous: 需要 reward model，可以提供更细粒度的反馈，适合开放式生成
> RLCSD 用 binary reward，但这限制了其适用范围

---

## 8. 自我介绍话术模板

### 30 秒版

> 我在 RLCSD 项目中研究了 on-policy self-distillation 的 token-level 信用分配问题。我们发现现有方法的 token-level 信号被 style tokens 主导（3x 于 task tokens），导致训练不稳定。我们提出了对比消融方法，通过正确/错误 hint 的 symmetric template 对比消除 style drift，作为 GRPO advantage 的 per-token 调制，在 Qwen3 和 Olmo-3 上一致超越 GRPO 和所有 OPSD baseline。

### 2 分钟版（带技术细节）

> RLVR（如 GRPO）是当前训练 reasoning model 的主流范式，但它只有 outcome-level 的 reward，对长链推理的信用分配很粗糙。On-Policy Self-Distillation (OPSD) 通过 teacher 在 privileged context 下的 token-level log-prob gap 来提供 dense 信号，但存在一个问题：我们发现 teacher 在正确条件下的分布偏移**主要来自 style tokens**（mean |e_c| = 0.263）而非 task tokens（0.083），导致两个 failure mode：entropy explosion 和 length shrinkage。
>
> 我们提出 RLCSD，核心思路是：如果正负 hint 使用完全相同的 prompt template，那么 style drift 在两个分支中是共享的，相减就能抵消。具体地，我们从同一 group 的正确/错误 rollout 中各取 hint，在完全相同的 template 下让 teacher 分别 forward，对比差值 e_ctr 作为 token-level 信号。我们还做了两个 refinement：K-marginalize 负 hint（降低 error-type mismatch 噪声）和 self-exclusion（避免 over-confidence）。
>
> 最后，我们将 e_ctr 通过 tanh squash + sign-preserving clamp 作为 GRPO advantage 的 per-token 调制，用 two-path loss 独立归一化未调制和调制 token。实验上，在 Qwen3 三个 scale + Olmo-3-7B 上，RLCSD 在数学和逻辑推理上一致超越 GRPO 和所有 baseline，在 OOD KK 11-role 上最高 +21.0。

### 亮点准备（面试官可能追问的方向）

1. **"你在这个项目中具体负责什么？"**
   - 准备好说清楚自己写的模块（如 loss 实现、teacher context 构建、ablation 实验等）

2. **"这个方法有什么局限性？"**
   - 需要 rule-based verifier（只适用于有 verifiable answer 的任务）
   - 需要 group 内同时有正确和错误 rollout（group size 要够大）
   - Teacher 是 snapshot 而非 EMA（可能不是最优的 teacher 更新策略）

3. **"如果让你改进，你会怎么做？"**
   - 探索 continuous reward 下的对比消融
   - 用 EMA teacher 代替 snapshot
   - 将 contrastive principle 扩展到 multi-turn agent 场景

---

## 9. 后训练知识库

### Post-Training Pipeline 概览

```
Pre-trained Model
  → SFT (Supervised Fine-Tuning) → Alignment
    → RLHF/DPO/RLVR → Deployment

RLVR (RL with Verifiable Rewards):
  无需 reward model，用 rule-based verifier
  GRPO 为代表，已被 Qwen3, DeepSeek-V3, GLM-5 等采用
```

### 关键方法族

| 族 | 代表 | 核心思想 |
|----|------|---------|
| PPO-based | PPO, GRPO, Dr.GRPO | Clipped surrogate objective |
| REINFORCE-based | REINFORCE++, RLOO | Policy gradient + baseline |
| Distillation-based | OPSD, SDPO, RLSD, RLCSD | Token-level teacher signal |
| Preference-based | DPO, KTO, IPO | 对比偏好数据 |
| Hybrid | SRPO, RLCSD | 路由/混合多种信号 |

### 关键概念速查

- **Exposure Bias**: SFT 训练时用 GT 前缀，推理时用自己的前缀，导致分布偏移。On-policy 方法（RL, OPSD）缓解此问题。
- **Credit Assignment**: 确定序列中哪个 token 对最终 reward 贡献最大。Outcome reward 只在序列末尾给信号，token-level signal（如 OPSD）提供更细粒度的分配。
- **KL Constraint**: 防止策略偏离参考模型太远，维持生成质量。可用 fixed 或 adaptive KL controller。
- **Entropy Regularization**: 鼓励探索，防止 mode collapse。但过高会导致不稳定（如 OPSD 的 entropy explosion）。
- **Group Normalization**: GRPO 的核心——用同一 query 的多个 rollout 的 reward 均值/方差归一化 advantage。
- **Verifiable Reward**: 可以用规则验证正确性的 reward（如数学答案、代码测试用例），不需要训练 reward model。

### Agent 后训练相关（面试加分）

- **Tool-use RL**: 训练 agent 学习何时调用工具、如何解析工具返回
- **Multi-turn RL**: 每个 tool call 是一个 turn，需要 credit assignment 跨 turn
- **Reflection/Refinement**: 训练 agent 在得到反馈后修正自己的答案
- **Process Reward Model (PRM)**: 对每一步推理给 reward，而非只看最终答案。与 RLCSD 的 token-level signal 思想相通。
- **Monte Carlo Tree Search (MCTS) + RL**: AlphaProof 风格，用 search + reward model 做 planning

### 2024-2026 关键论文（面试可能问到）

| 论文 | 关键词 | 要点 |
|------|--------|------|
| DeepSeek-R1 | RLVR, GRPO | 证明 RL 可以从 base model 激发 reasoning |
| Qwen3 | Post-training pipeline | SFT + RLVR 的完整流程 |
| MiMo (Xiaomi) | OPD | On-policy distillation 的早期工作 |
| DAPO | Clip-higher, Dynamic sampling | 改进 GRPO 的训练稳定性 |
| Dr.GRPO | 去掉 std normalization | 讨论 GRPO 中 std normalization 的必要性 |
| Logic-RL | Knights & Knaves | 逻辑推理 benchmark |
| DeepMath-103K | Training data | 数学推理训练数据集 |

---

## 附录：项目结构速查

```
RLCSD/
├── src/
│   ├── self_distill_main.py      # 核心入口：monkey-patch verl trainer
│   ├── losses.py                 # 独立的 loss 实现（legacy trainer）
│   ├── opsd_format.py            # Prompt template + answer grading
│   ├── verl_reward.py            # Reward function (math/code/KK)
│   └── data_utils.py             # Dataset loading
├── third_party/verl/
│   └── verl/trainer/ppo/
│       └── core_algos.py         # 注册的 policy loss (rlcsd/opsd_ectr/rlsd_ectr)
├── configs/
│   ├── math_deepmath/            # 数学推理配置
│   └── logic_kk/                 # 逻辑推理配置
├── paper/arXiv-2606.11709v1/     # 论文 LaTeX 源码
└── scripts/                      # 训练启动脚本
```
