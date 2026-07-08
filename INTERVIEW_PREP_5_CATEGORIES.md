# 技术面试五类能力深度应对手册

> 基于 RLCSD 项目的实战经验，面向 LLM 算法实习面试

---

## 目录

1. [底层原理深度理解](#1-底层原理深度理解)
2. [实验与方案验证能力](#2-实验与方案验证能力)
3. [问题定位与排查能力](#3-问题定位与排查能力)
4. [工程落地能力](#4-工程落地能力)
5. [业务与场景理解](#5-业务与场景理解)

---

## 1. 底层原理深度理解

> 面试核心：不是背概念，而是讲清楚**为什么这么设计、解决了什么问题、有什么局限、怎么改进**

### 1.1 GRPO 为什么去掉 Critic？这对长链推理有什么影响？

**回答框架：问题 → 设计动机 → 代价 → 改进方向**

GRPO 去掉 value network 的核心动机是**简化训练 pipeline**。PPO 需要同时维护 actor 和 critic 两个模型，显存开销翻倍，且 critic 的训练本身也有方差和稳定性问题。GRPO 的做法是：对同一个 query 采样 G 条 rollout，用 group 内 reward 的均值/方差做归一化来代替 GAE advantage。

**代价**：GRPO 只有 outcome-level 的 advantage——A_ORM 是一个标量，broadcast 到该 rollout 的所有 token 上。对于长链推理（比如 AIME 级别的数学题，response 可达数千 token），这意味着**所有 token 收到完全相同的学习信号**，无法区分哪一步推理是关键转折点、哪一步是冗余。

**这就是 OPSD 家族存在的原因**：通过 teacher 在 privileged context 下的 token-level log-prob gap 提供 dense 信号。但正如 RLCSD 发现的，这个 gap 本身有问题（style drift），不能直接用。

**如果面试官追问"那你怎么看 GRPO vs PPO"**：
> PPO 的 critic 如果训得好，token-level advantage 更准确；但 critic 本身训不好也很常见，尤其是 reward 稀疏时。GRPO 是一个工程上的 trade-off：用更简单的架构换取训练稳定性，代价是信用分配粗糙。未来的方向可能是 Process Reward Model (PRM) 或者 RLCSD 这类 token-level signal 作为补充。

### 1.2 Forward KL vs Reverse KL — 不是数学选择，是工程选择

**核心区别用一句话讲清**：

- Forward KL (KL(teacher||student), β=0): student 试图覆盖 teacher 的所有模式，"mode-covering"，适合 teacher 分布多峰的场景
- Reverse KL (KL(student||teacher), β=1): student 聚焦 teacher 的高概率区域，"mode-seeking"，适合 teacher 本身很确信的场景

**OPSD 选 β=0（Forward KL）的原因**：数学推理中 teacher 给出的正确解是高确定性的，但不同 rollout 的解题路径可能不同（多峰）。Forward KL 鼓励 student 学到所有正确路径，而不是只学一种。

**局限性**：Forward KL 容易受到 outlier token 的影响（因为它是 mean-seeking，低概率 token 也会贡献梯度）。这就是为什么 OPSD 需要 per-token KL clipping（`jsd_token_clip=0.05`）来稳定训练。

**SDPO 选 JSD (α=0.5) 的原因**：JSD 是对称的，数值上更稳定。SDPO 还加了 top-k logit 限制和 importance sampling correction，进一步抑制噪声。

**如果面试官问"你更推荐哪个"**：
> 没有绝对更好，取决于 teacher 分布的特性。如果 teacher 本身很确信（如 OPSD 中 conditioned on GT），Forward KL + clipping 够用。如果 teacher 分布更分散（如 EMA teacher 或 reward model 信号弱），JSD 更稳定。实际中这个超参数需要调。

### 1.3 PPO Clipping 的本质 — 不只是"防止大更新"

PPO clip 的常见解释是"防止 policy 更新太大"，但这没讲到本质。

**更准确的理解**：PPO clip 实际上是在做 **importance sampling 的隐式 truncation**。当 rollout policy 和 current policy 不同时，ρ_t = π_θ/π_{θ_old} 会偏离 1。clip 的作用是：即使 ρ_t 很大，也不会让 loss 无限增大。

**Dual-clip PPO**（本项目用到的）额外加了下界 clip（clip_ratio_c=3.0），解决的问题是：当 A > 0 且 ρ 很小时（policy 概率大幅下降），loss 会变得非常负（非常大的梯度），这同样不稳定。下界 clip 限制了这种"过度惩罚"。

**实际工程中**：verl 框架默认用 dual-clip。在 RLCSD 的 `compute_policy_loss_rlcsd` 中（`core_algos.py:2971-2981`），可以看到 clip 分别应用于 selected 和 nonselected 两个 path，这是 two-path loss 设计的一部分。

### 1.4 为什么用 Classifier-Free Guidance (CFG) 的思想做对比蒸馏？

RLCSD 的 OPSD-ECTR 变体直接用了 CFG 的公式：

```
guided_logits = (1 + α) · log p_correct − α · log p_wrong
```

**为什么 CFG 在这里 work？** CFG 原本用于 diffusion model 的条件生成：用 conditional 和 unconditional 分布的差值来增强条件信号。在 RLCSD 中，"条件"是 privileged context，"unconditional"是错误 context。差值恰好能消除 shared style bias，留下 task-relevant signal。

**但 RLCSD 没有直接用 CFG 作为最终方案**，而是把对比消融用在 advantage modulation 上（Stage 3），而不是 distribution distillation 上（Stage 2）。原因是：
- CFG-style target 改变了蒸馏目标分布，需要 full-vocab distillation，计算量大
- Advantage modulation 更轻量，且保持了 GRPO 的 verifier anchor

### 1.5 局限性与改进方向（面试必答）

| 局限 | 原因 | 可能的改进 |
|------|------|-----------|
| 需要 rule-based verifier | 只适用于有 verifiable answer 的任务（数学、代码） | 探索 LLM-as-judge 或 learned verifier |
| Group 内必须有正负样本 | 如果 G 条 rollout 全对或全错，该组被丢弃 | 动态调整 group size，或引入 curriculum |
| Teacher 是 snapshot 非 EMA | 每 N 步刷新一次，不是最优的 teacher 更新策略 | EMA teacher（如 SDPO 的做法），或 exponential moving average |
| Binary reward 过于粗糙 | 0/1 无法区分"差一点对"和"完全错" | Continuous reward（需要 reward model），或 outcome-level credit |
| 只验证了推理任务 | 没有在开放式生成（写作、对话）上验证 | 在 summarization/code generation 上做 ablation |
| Style drift 分析是启发式的 | vocab 分割不是严格定义的 | 更严格的因果分析方法 |

---

## 2. 实验与方案验证能力

> 面试核心：不只说"我做了什么"，而是说"我怎么证明它有效、怎么控制变量、发现了什么反直觉的结果"

### 2.1 实验设计的完整逻辑链

RLCSD 的实验设计遵循一个清晰的逻辑链：

```
Step 1: 诊断问题
  → 量化 style drift (|e_c| on style vs task tokens: 0.263 vs 0.083)
  → 识别两种 failure mode (entropy explosion, length shrinkage)

Step 2: 提出方案
  → 对比消融 (contrastive cancellation)
  → K-marginalization + self-exclusion

Step 3: 主实验验证
  → 4 个模型 × 2 类任务 × 6 种方法
  → 一致超越 GRPO 和所有 OPSD baseline

Step 4: 证明方案的通用性 (plug-in study)
  → 将 contrastive 构造接入 OPSD 和 RLSD
  → 证明是 method-agnostic 的

Step 5: 消融实验
  → 去掉 K-marginalization → 数学 -1.2, KK -2.5
  → 允许 self-rollout 进 hint pool → 数学 -1.2, KK -3.2
```

**面试话术**：
> 我们的实验设计不是直接上方法看结果，而是先**量化诊断**问题（style drift 有多大），然后**分步骤**验证每个设计选择的贡献。消融实验不只看最终指标，还看 training dynamics（entropy 曲线、length 曲线），因为有些方法最终指标还行但训练过程不稳定。

### 2.2 对比实验的关键控制变量

**Hint source ablation**（论文 Table: contrastive ablation）：

| 设置 | 说明 | Math Avg | KK Avg |
|------|------|----------|--------|
| Dataset CoT | 用 dataset 提供的 GT solution | baseline | baseline |
| Own correct rollout | 用模型自己的正确 rollout | ≈ baseline | ≈ baseline |
| Own rollout + contrast | 对比正确/错误 rollout | **+2.2~3.0** | **+1.0~5.4** |

**关键观察**：切换 hint source（从 dataset GT 到 self rollout）几乎没影响，但加 contrast 后一致提升。这证明**不是 hint 的来源重要，而是对比结构本身重要**。

**面试话术**：
> 这个 ablation 回答了一个很自然的疑问："用模型自己的 rollout 做 hint 质量不如 dataset GT，会不会变差？" 结果发现几乎没差别。这很重要，因为它意味着 RLCSD 不依赖外部数据质量，可以 self-play。

### 2.3 训练动态分析 — 不只看最终指标

**两种 failure mode 的量化表现**：

| 指标 | OPSD/SDPO/SRPO | RLSD | RLCSD |
|------|----------------|------|-------|
| Actor entropy | 快速增长→爆炸 | 稳定 | 稳定（≈ GRPO） |
| Response length | 爆炸或崩溃 | 持续缩短 | 稳定（≈ GRPO） |
| Training reward | 骤降 | 缓慢增长 | 稳定增长 |
| Validation accuracy | 先升后降 | 后期受限 | 持续增长 |

**面试话术**：
> 我们不只报告最终 accuracy，还监控了 entropy、response length、training reward 的训练曲线。这很关键——比如 RLSD 的最终数学平均分和 GRPO 差不多，但它的 length 在持续缩短，这意味着后期长链推理题（如 AIME）会受限。RLCSD 在保持 stable dynamics 的同时取得了更好的最终性能。

### 2.4 反直觉的结果与解释

**反直觉 1：Hint source 不影响性能**

直觉上，用 dataset 的 GT solution 作为 privileged context 应该比用自己的 rollout 好（更准确、更详细）。但实验显示两者几乎无差别。

**解释**：因为 style drift 的主要成分来自 template 的 framing（"Here is a reference solution"），而不是 hint 的具体内容。只要 template 一致，drift 就一致，contrast 就能消除。

**反直觉 2：Contrast 对 OPSD 的 entropy explosion 有缓解作用**

OPSD-ECTR（OPSD + contrastive）的 entropy 不再爆炸。直觉上，contrast 只是改变了蒸馏目标的分布，为什么会稳定 entropy？

**解释**：因为 contrast 消除了 style tokens 上的偏移。Style drift 让 student 被推向一个不自然的风格，entropy 增大；contrast 后，student 只在 task-relevant 方向更新，entropy 保持稳定。

### 2.5 消融实验的设计原则

**每个设计选择都单独消融**：

1. K-marginalization vs single negative → 数学 -1.2, KK -2.5
2. Self-exclusion vs allowing self-hint → 数学 -1.2, KK -3.2
3. Two-path independent normalization vs global mean → (paper shows this is essential)
4. Sign-preserving clamp vs direct addition → (direction reversal would destabilize)

**面试话术**：
> 我们遵循"一次只改一个变量"的原则。比如 K-marginalization 的消融只改 negative hint 的采样策略，其他所有超参数保持不变。这样每个数字的变化都能归因到具体的设计选择。

---

## 3. 问题定位与排查能力

> 面试核心：遇到问题时怎么定位根因，而不是只描述现象

### 3.1 训练不稳定的排查流程

**场景：OPSD 训练到中期，entropy 突然爆炸，reward 骤降**

**排查步骤**：

```
Step 1: 确认现象
  → 监控 entropy 曲线：哪个 step 开始异常？
  → 监控 response length：是否同步爆炸？
  → 监控 gradient norm：是否出现 spike？

Step 2: 定位根因
  → 检查 teacher-student gap 的分布：style tokens 的 |e_c| 是否在增大？
  → 检查 per-token KL：是否有 outlier tokens 的 KL 值异常大？
  → 对比不同 token 类型的梯度贡献

Step 3: 验证假设
  → 假设：style drift 导致 student 被推向不稳定区域
  → 验证：如果只对 task tokens 做蒸馏（mask 掉 style tokens），entropy 是否稳定？
  → 结果：是的，这正是 RLCSD 的核心思路

Step 4: 设计修复
  → 方案：对比消融消除 style drift
  → 验证：OPSD-ECTR（加了 contrast 的 OPSD）entropy 不再爆炸
```

**面试话术**：
> 我不会只说"OPSD 训练不稳定"。我会说：我们观察到 entropy 在第 N 步开始异常增长，同时 response length 也爆炸。通过分析 teacher-student gap 在不同 token 类型上的分布，我们发现 style tokens 的 |e_c| 是 task tokens 的 3 倍。这说明 student 被推向了一个不自然的风格区域，entropy 增大。我们的修复方案是通过对比消消除 style drift，实验验证了 OPSD-ECTR 的 entropy 确实稳定了。

### 3.2 Reward 设计的排查

**场景：数学题的 reward accuracy 看起来很高，但 AIME 上不去**

**排查步骤**：

```
Step 1: 检查 reward 函数
  → extract_boxed_answer() 是否正确提取了答案？
  → grade_boxed_answer() 的 numeric matching 是否正确？
  → 是否有 edge cases（如 LaTeX 格式差异、大数比较精度）？

Step 2: 检查数据分布
  → 训练集难度分布是否合理？太简单→模型只学 pattern，太难→学不到东西
  → DeepMath 的 level 5-7/6-8/7-10 划分是否 match 模型能力？

Step 3: 检查 rollout 质量
  → group_size=8 时，是否经常出现全对或全错的 group？
  → 全对/全错的 group 无法提供训练信号（advantage=0）
  → 监控 rlcsd/aborted_ratio 指标
```

**代码中的具体排查点**（`self_distill_main.py:581-614`）：
```python
positives = [idx for idx in group_indices if rewards[idx] > 0]
negatives = [idx for idx in group_indices if rewards[idx] <= 0]
if not positives or not negatives:
    num_aborted += 1  # ← 这个指标就是监控全对/全错的 group
```

**面试话术**：
> 我们的 reward 是 binary 的（boxed answer 对不对），这很干净但也有局限。比如一个 group 8 条 rollout 全对，那 GRPO 的 group normalization 会让所有 advantage=0，整个 group 的训练信号为零。我们通过监控 `aborted_ratio` 来跟踪这个问题。如果太高，说明 group size 可能需要调大。

### 3.3 Prompt Template 的排查

**场景：换成更 verbose 的 teacher prompt 后，RLCSD 性能下降**

**排查步骤**：

```
Step 1: 确认 template 是否 byte-for-byte identical
  → RLCSD 的核心假设：正负 hint 用相同 template
  → 如果 template 不一致，对比消融无法消除 style drift

Step 2: 检查 wrapper variant
  → neutral/verbose/terse 三种 variant 的 framing 和 transition 不同
  → 如果正 hint 用 neutral，负 hint 用 verbose，对比就失效了

Step 3: 检查 robustness probe 结果
  → 项目中有 diagnose_prompt_robustness_dists.py 做 template robustness 测试
  → 用 LLM judge 评分不同 template 下的分布差异
```

**代码中的 template 一致性保证**（`opsd_format.py:197-235`）：
```python
# 正负 hint 用完全相同的 framing_prompt 和 transition_prompt
user_content = (
    f"Problem: {problem}\n\n"
    f"{framing_prompt}\n"              # ← 相同
    "=== Reference Solution Begin ===\n"
    f"{privileged_text}\n"             # ← 内容不同
    "=== Reference Solution End ==="
    f"{transition_prompt}\n"           # ← 相同
    f"{BOXED_ANSWER_INSTRUCTION}"
)
```

**面试话术**：
> RLCSD 的一个隐含假设是 template 必须 byte-for-byte identical。如果正负 hint 的 framing 不同（比如一个用 "Here is a reference solution"，另一个用 "Below is a fully worked-out solution"），style drift 在两个分支中就不再共享，对比消融就失效。我们做了 robustness probe 验证了这一点。

### 3.4 "实验结果和预期不一致"的排查框架

```
1. 先检查代码 bug
   → 单元测试核心函数（loss 计算、reward 计算）
   → 打印中间变量的 shape 和值
   → 检查 gradient flow（是否有 NaN/Inf）

2. 检查数据问题
   → 数据是否正确加载？有没有 shuffle 错误？
   → 奖励函数是否对齐？不同 data_source 的 routing 是否正确？

3. 检查超参数
   → 学习率是否合理？（太高→发散，太低→不动）
   → batch size 和 group size 是否 match？

4. 检查随机种子
   → 多个 seed 跑结果是否一致？
   → 差异大说明方差大，需要更多样本或调参

5. 检查 baseline 是否 fair
   → 所有方法用相同的训练数据、相同的数据增强、相同的评估协议
   → 不同方法的特殊超参数是否都调到最优？
```

---

## 4. 工程落地能力

> 面试核心：理论可行 ≠ 工程可行，讲清楚实际落地中遇到的坑和解决方案

### 4.1 显存管理 — RLCSD 的 teacher forward 是个大问题

**问题**：RLCSD 需要做 teacher forward（positive + K negative），每个 sample 需要 K+1 次 teacher forward pass。对于 K=4，teacher forward 的计算量是 student 的 5 倍。

**工程解决方案**（`self_distill_main.py:467-528`）：

```python
# 将 K 个 negative hints 打包成 [batch, num_ctx, seq] 的 3D tensor
# 一次 forward pass 处理所有 K 个 negative hints
teacher_wrong_multi = _build_teacher_multi_batch_from_prompt_groups(
    self,
    teacher_prompt_groups=teacher_wrong_prompt_groups,
    responses=batch.batch["responses"],
    prefix="teacher_wrong_multi")
```

**关键设计**：
1. **打包而非循环**：K 个 negative hints 的 prompt 和 response 被打包成 `[batch, K, seq_len]` 的 tensor，一次 forward 处理所有 K 个，而不是循环 K 次
2. **valid_mask 处理 padding**：如果某个 sample 的 negative pool 不足 K 个，用第一个 prompt 填充但标记为 invalid，下游 loss 忽略这些 slot
3. **Token budget 控制**：`_teacher_total_token_budget` 限制 teacher prompt 的最大长度，防止 OOM

**面试话术**：
> 项目最大的工程挑战是 teacher forward 的计算量。我们用两个手段解决：一是把 K 个 negative hints 打包成 3D tensor 一次 forward，避免 Python 循环；二是严格控制 teacher prompt 的 token budget。还有一个 tricky 的点是 DP 对齐——当 batch size 不能被 DP size 整除时，需要 pad 零 loss 的 replica，否则 NCCL collective 会 desync。

### 4.2 分布式训练的坑

**问题：DP 对齐导致 NCCL desync**

在 FSDP2 下，不同 DP rank 需要看相同的 batch 结构。但 RLCSD 过滤掉了一些 sample（全对/全错的 group），导致不同 rank 的 batch size 可能不同。

**解决方案**（`self_distill_main.py:180-214`）：

```python
def _prepare_actor_update_batch(self, batch: DataProto) -> DataProto:
    """Pad rlcsd actor batches to DP divisibility with zero-loss replicas."""
    batch_size = len(batch)
    actor_dp_size = _get_actor_dp_size(self)
    if batch_size % actor_dp_size != 0:
        pad_size = actor_dp_size - (batch_size % actor_dp_size)
        # 用零 mask 的 replica 填充
        padded_tail.batch["response_mask"] = torch.zeros_like(...)
        padded_tail.non_tensor_batch["uid"] = np.asarray(
            [f"__rlcsd_pad__{i}" for i in range(pad_size)])
```

**还有 multi-context teacher forward 的 NCCL 问题**（`self_distill_main.py:467-528`）：

```python
# 如果不同 DP rank 的 valid_mask 列数不同，NCCL collective 会 desync
# 解决：用第一个 prompt 填充空 slot，标记为 invalid
for group_idx in range(max_group_size):
    real = group_idx < len(prompt_group)
    prompt = prompt_group[group_idx] if real else prompt_group[0]  # 填充
```

**面试话术**：
> 分布式训练中最容易被忽视的问题是 DP 对齐。RLCSD 过滤掉全对/全错 group 后，不同 rank 的有效 sample 数不同。如果不 pad 到相同大小，FSDP 的 all-reduce 会 hang。我们用 zero-loss replica 解决，但这引入了一个 metrics 问题：`rlcsd/aborted_ratio` 必须在 pad 之前计算，否则会低估。

### 4.3 Checkpoint 管理与恢复

**问题：长时间训练（30 epochs × 60K samples）需要可靠的 checkpoint**

**工程方案**（`_run_verl.sh:365-417`）：

```bash
# Checkpoint 恢复逻辑
if [ -n "$RESUME_DIR" ]; then
    # 验证 checkpoint 完整性
    if [ ! -f "$DIR/latest_checkpointed_iteration.txt" ]; then
        echo "Resume directory is missing latest_checkpointed_iteration.txt"
        exit 1
    fi
    # 恢复 SwanLab logging state
    SWANLAB_RUN_ID_FOUND="$(discover_swanlab_run_id "$DIR" "$EXP")"
    export SWANLAB_RESUME=must
fi
```

**关键点**：
1. `latest_checkpointed_iteration.txt` 标记最新 checkpoint
2. SwanLab run ID 需要持久化保存，否则 resume 后 logging 会创建新实验
3. 配置文件在启动时复制到 output 目录，确保可复现

### 4.4 数据 Pipeline 的工程细节

**问题：DeepMath-103K 需要按难度过滤**

```python
# 不同模型用不同难度级别
# 1.7B: level 5-7, 4B: level 6-8, 8B: level 7-10
TRAIN_DATASET = "deepmath_filtered_level6_8"  # ← 4B 用的
```

**为什么不能用所有数据？**
- 太简单的题：模型已经能做对，没有学习信号
- 太难的题：模型怎么做都错，同样没有有效信号
- 难度匹配的题：有正有错的 rollout，group normalization 才有效

**面试话术**：
> 数据工程在 RL 训练中比 SFT 更重要。SFT 只要数据质量高就行；RL 需要数据难度匹配——太简单或太难的题都无法提供有效的 advantage signal。我们按 difficulty band 过滤 DeepMath，不同模型用不同级别。

### 4.5 超参数搜索的工程策略

**RLCSD 的超参数空间**（6 个核心参数）：

| 参数 | 搜索范围 | 默认值 | 敏感度 |
|------|---------|--------|--------|
| K | [2, 4, 8] | 4 | 中 |
| τ | [0.01, 0.02, 0.05] | 0.02 | 高 |
| λ (beta) | [0.5, 1.0, 2.0] | 1.0 | 低 |
| δ | [0.01, 0.02, 0.05] | 0.02 | 中 |
| η | [0.5, 1.0, 2.0] | 1.0 | 中 |
| residual clip | [-1,-0.5], [-2,2] | [-2, 2] | 低 |

**搜索策略**：
1. 先固定其他参数，调 τ（最敏感，控制 tanh 饱和度）
2. 然后调 K（影响计算量和信号质量的 trade-off）
3. 最后调 η（调制路径的权重）

**面试话术**：
> 我们的超参数不多（6 个），但每个都有物理含义。τ 控制 tanh 的饱和度——太小所有 token 都被选中，太大几乎没有 token 被调制。K 影响计算量和信号质量——K 越大信号越稳定但 teacher forward 越贵。我们没有做大规模 grid search，而是根据物理含义逐步调参。

---

## 5. 业务与场景理解

> 面试核心：你的方法适合什么场景？上线成本多高？用户关心什么？

### 5.1 RLCSD 适合什么场景？

**适合的场景**：

| 场景 | 原因 |
|------|------|
| 数学推理 (AMC/AIME 级别) | 有 rule-based verifier，binary reward 有效 |
| 代码生成 (有测试用例) | 可以用 test cases 做 verifier |
| 逻辑推理 (Knights & Knaves) | 可以 parse answer 做验证 |
| 竞赛类问题 (编程竞赛) | 有明确的对错判断 |

**不适合的场景**：

| 场景 | 原因 |
|------|------|
| 开放式写作 | 没有 verifiable answer |
| 对话/客服 | 质量主观，需要 reward model |
| 翻译 | 虽然有参考译文，但多种正确形式 |
| 多模态推理 | 需要多模态 verifier，目前未验证 |

### 5.2 上线成本分析

**训练成本**（8x H20 GPU）：

| 组件 | 显存占比 | 时间占比 |
|------|---------|---------|
| Student model (FSDP2) | ~60% | forward + backward |
| vLLM rollout | ~30% | 采样 G=8 条 rollout |
| Teacher forward (K+1 次) | ~40% | 比 GRPO 多 ~40% 开销 |
| Ref model (param offload) | ~10% | KL 计算 |

**总训练时间**：RLCSD 比 GRPO 多约 40-60%（主要是 teacher forward 开销）

**如果面试官问"成本值不值"**：
> 看场景。对于数学竞赛（AMC/AIME），每一点 accuracy 提升都很有价值（直接影响排名）。RLCSD 在 AIME24 上比 GRPO 高 1.5-2 个点，这在竞赛场景下是 significant 的。但对于一般对话场景，这个成本可能不 justified。

### 5.3 如果资源有限，优先优化什么？

**优先级排序**：

```
1. 数据质量 > 数据数量
   → DeepMath 的 difficulty filtering 比增加数据量更重要
   → 不匹配的数据不仅没用，还会引入噪声

2. Group size > 模型大小
   → group_size=8 比 group_size=4 效果好很多
   → 更大的 group 意味着更好的 group normalization

3. 训练稳定性 > 最终性能
   → 先确保不崩溃（entropy explosion），再追求更好的指标
   → RLCSD 的价值之一就是稳定性

4. Prompt engineering > 超参数调优
   → Template 的 wording 影响 style drift 的大小
   → 好的 prompt 可以减少对复杂方法的需求
```

### 5.4 用户更关心什么？

**不同用户群体**：

| 用户 | 关心什么 | RLCSD 怎么回答 |
|------|---------|---------------|
| 算法研究员 | 方法的 novelty 和 generalizability | Contrastive principle 是 method-agnostic 的 |
| 工程师 | 实现复杂度和维护成本 | 只需要在 verl 框架上加 ~500 行代码 |
| 产品经理 | 最终效果和成本 | 数学推理 +2-4 分，训练时间 +40% |
| 竞赛选手 | 能不能帮我拿奖 | AIME24 上 +1.5-2 分，对排名有影响 |

### 5.5 这个方案的 production readiness

**已经 ready 的部分**：
- ✅ 代码完整，有配置文件和启动脚本
- ✅ 训练稳定（entropy 和 length 都稳定）
- ✅ 支持 checkpoint resume
- ✅ 支持 SwanLab/TensorBoard 监控
- ✅ 支持多种模型（Qwen3, Olmo-3）

**还需要工作的部分**：
- ⚠️ 只在 8 GPU 上验证，需要大规模分布式测试
- ⚠️ Teacher forward 的计算效率可以进一步优化（如 continuous batching）
- ⚠️ 缺少 serving 部分的集成（vLLM serving + reward router）
- ⚠️ 需要 A/B 测试框架来验证线上效果

### 5.6 面试常见业务场景题

**Q: 如果要上线一个数学辅导产品，你会怎么做 post-training？**

> 1. 先用 SFT 在高质量数学数据上做 warm-up（确保格式正确、基本推理能力）
> 2. 用 GRPO 做 RLVR（rule-based verifier 验证 boxed answer）
> 3. 如果需要更细粒度的信用分配，考虑 RLCSD（但需要 group 内有正负样本）
> 4. 部署时用 vLLM serving，加上 result caching（相同 question 直接返回）
> 5. 监控线上 accuracy，定期用新数据做 continual training

**Q: 如果模型上线后能力突然下降，你怎么排查？**

> 1. 检查 serving 系统：vLLM 是否有 OOM、是否有请求超时
> 2. 检查数据分布：线上 question 的分布是否和训练集差异大（OOD）
> 3. 检查 checkpoint：是否用了错误的 checkpoint 版本
> 4. 检查 reward model（如果有的话）：reward model 是否漂移
> 5. 回滚到上一个 stable checkpoint，再做 A/B 测试

---

## 附录：面试追问准备清单

### 高概率追问

| 追问 | 你的回答方向 |
|------|-------------|
| "你在这个项目中具体做了什么？" | 准备好说清自己写的模块、调试过的问题 |
| "这个方法的 compute overhead 是多少？" | Teacher forward K+1 次，约 +40-60% |
| "如果 group 内全对/全错怎么办？" | 被丢弃，监控 aborted_ratio |
| "K=4 是怎么选的？" | K 越大信号越稳定但计算越贵，4 是 trade-off |
| "为什么不用 EMA teacher？" | Snapshot 更简单，EMA 的 benefit 在这个 setting 下不明确 |
| "这个方法能 scale 到 70B 吗？" | Teacher forward 开销会线性增长，需要 more efficient implementation |
| "和 PRM (Process Reward Model) 比怎么样？" | PRM 需要标注 step-level reward，RLCSD 不需要额外标注 |
| "如果数据没有 GT solution 怎么办？" | RLCSD 用自己的 rollout 做 hint，不依赖 GT solution |

### 信号题（面试官在测试你是否真正理解）

| 信号 | 你应回答的深度 |
|------|---------------|
| "解释一下 style drift" | 不只说概念，要给出量化数字（0.263 vs 0.083）和两种 failure mode |
| "contrastive 怎么 work 的" | 说清 symmetric template → shared drift → cancellation |
| "sign-preserving clamp 为什么必要" | 如果不 clamp，modulation 可能反转 advantage 方向 |
| "two-path 为什么独立归一化" | 全局平均会让 modulated token 的信号被稀释 |
