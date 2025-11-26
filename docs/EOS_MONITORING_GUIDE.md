# EOS Token Probability Monitoring Guide

## 概述

本指南介绍如何使用 VERL 的 EOS (End-of-Sequence) token 概率监控工具来分析和理解**为什么思维链（Chain-of-Thought）在 RL 训练过程中会越来越长**。

### 核心思想

在 RL 训练过程中，如果模型生成的回复越来越长，一个可能的原因是：
- **EOS token 的概率在训练过程中逐渐降低**
- 模型"不愿意"结束生成，导致回复长度增加

通过监控 EOS token 在每个位置的概率，我们可以：
1. 量化这种现象
2. 理解训练过程中的变化趋势
3. 为调整训练策略提供依据

---

## 快速开始

### 方法 1：离线分析（推荐新手）

这种方法最简单，适合快速验证想法。

```bash
# 1. 准备数据
cd /root/verl

# 2. 运行分析脚本
python scripts/analyze_eos_probabilities.py \
    --model_path Qwen/Qwen2.5-1.5B-Instruct \
    --data_file /root/data/gsm8k/test.parquet \
    --num_samples 50 \
    --output_dir ./eos_analysis_baseline \
    --max_tokens 256 \
    --temperature 1.0 \
    --use_vllm

# 3. 查看结果
ls -lh ./eos_analysis_baseline/
# 输出：
#   - metadata.json              # 元数据
#   - eos_stats.json             # 统计数据
#   - eos_raw_probs.json         # 原始概率（可选）
#   - generated_responses.csv    # 生成的回复
#   - eos_prob_by_position.png   # 概率随位置变化图
#   - eos_prob_heatmap.png       # 热力图
#   - eos_prob_trend.png         # 趋势图
#   - response_length_trend.png  # 长度趋势图
```

### 方法 2：对比训练前后的模型

```bash
# 分析训练前的模型
python scripts/analyze_eos_probabilities.py \
    --model_path Qwen/Qwen2.5-1.5B-Instruct \
    --data_file /root/data/gsm8k/test.parquet \
    --num_samples 100 \
    --output_dir ./eos_analysis_before \
    --max_tokens 256

# 分析训练后的模型（假设保存在 ./checkpoints/step_1000）
python scripts/analyze_eos_probabilities.py \
    --model_path ./checkpoints/step_1000 \
    --data_file /root/data/gsm8k/test.parquet \
    --num_samples 100 \
    --output_dir ./eos_analysis_after \
    --max_tokens 256

# 对比两个结果
python scripts/compare_eos_analysis.py \
    --before ./eos_analysis_before \
    --after ./eos_analysis_after \
    --output_dir ./eos_comparison
```

---

## 详细使用说明

### 1. 分析脚本参数

```bash
python scripts/analyze_eos_probabilities.py --help
```

**主要参数：**

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `--model_path` | 模型路径（HuggingFace 或 ModelScope） | 必需 |
| `--data_file` | 包含 prompts 的 parquet 文件 | 可选 |
| `--prompts` | 直接提供 prompts 列表 | 可选 |
| `--num_samples` | 分析的样本数量 | 100 |
| `--max_tokens` | 最大生成 token 数 | 512 |
| `--temperature` | 采样温度 | 1.0 |
| `--top_p` | Top-p 采样参数 | 1.0 |
| `--use_vllm` | 使用 vLLM（推荐） | True |
| `--output_dir` | 结果保存目录 | ./eos_analysis |
| `--create_plots` | 创建可视化图表 | True |

### 2. 输出文件说明

#### `metadata.json`
```json
{
  "eos_token_id": 151643,
  "num_batches_recorded": 1,
  "total_samples_recorded": 100,
  "config": { ... }
}
```

#### `eos_stats.json`
```json
{
  "0": [  // Step 0
    {
      "position": 0,
      "mean_prob": 0.023456,
      "std_prob": 0.012345,
      "min_prob": 0.001234,
      "max_prob": 0.098765,
      "median_prob": 0.019876,
      "p25_prob": 0.012345,
      "p75_prob": 0.034567,
      "num_samples": 100
    },
    // ... 更多位置
  ]
}
```

#### 可视化图表

1. **`eos_prob_by_position.png`**
   - X 轴：序列位置
   - Y 轴：EOS token 概率
   - 显示 EOS 概率随位置的变化

2. **`eos_prob_heatmap.png`**
   - X 轴：序列位置
   - Y 轴：训练步数
   - 颜色：EOS 概率（热力图）

3. **`eos_prob_trend.png`**
   - X 轴：训练步数
   - Y 轴：EOS 概率
   - 显示特定位置的 EOS 概率随训练的变化

4. **`response_length_trend.png`**
   - X 轴：训练步数
   - Y 轴：平均回复长度
   - 显示回复长度随训练的变化

---

## 使用示例

### 示例 1：分析 DeepSeek-R1-Distill 模型

```bash
# 使用 ModelScope 下载模型
export VERL_USE_MODELSCOPE=True

python scripts/analyze_eos_probabilities.py \
    --model_path deepseek-ai/DeepSeek-R1-Distill-Qwen-3B \
    --data_file /root/data/gsm8k/test.parquet \
    --num_samples 200 \
    --output_dir ./eos_analysis_deepseek_r1 \
    --max_tokens 512 \
    --temperature 1.0 \
    --gpu_memory_utilization 0.5
```

### 示例 2：使用自定义 prompts

```bash
python scripts/analyze_eos_probabilities.py \
    --model_path Qwen/Qwen2.5-1.5B-Instruct \
    --prompts \
        "Solve step by step: What is 25 * 17?" \
        "Explain why the sky is blue." \
        "Write a short poem about AI." \
    --output_dir ./eos_analysis_custom \
    --max_tokens 256
```

### 示例 3：对比不同温度

```bash
# Temperature = 0.7
python scripts/analyze_eos_probabilities.py \
    --model_path Qwen/Qwen2.5-1.5B-Instruct \
    --data_file /root/data/gsm8k/test.parquet \
    --num_samples 100 \
    --temperature 0.7 \
    --output_dir ./eos_analysis_temp_0.7

# Temperature = 1.0
python scripts/analyze_eos_probabilities.py \
    --model_path Qwen/Qwen2.5-1.5B-Instruct \
    --data_file /root/data/gsm8k/test.parquet \
    --num_samples 100 \
    --temperature 1.0 \
    --output_dir ./eos_analysis_temp_1.0

# Temperature = 1.5
python scripts/analyze_eos_probabilities.py \
    --model_path Qwen/Qwen2.5-1.5B-Instruct \
    --data_file /root/data/gsm8k/test.parquet \
    --num_samples 100 \
    --temperature 1.5 \
    --output_dir ./eos_analysis_temp_1.5
```

---

## 高级用法

### 在 Python 中使用

```python
from verl.utils.eos_monitor import EOSMonitorConfig, EOSProbabilityMonitor
from verl.utils.eos_visualizer import EOSVisualizer
from vllm import LLM, SamplingParams

# 1. 初始化模型
llm = LLM(model="Qwen/Qwen2.5-1.5B-Instruct")
tokenizer = llm.get_tokenizer()

# 2. 创建 EOS 监控器
config = EOSMonitorConfig(
    enable=True,
    save_dir="./my_eos_analysis",
    save_frequency=10,
    max_positions=512,
    compute_stats=True,
    save_raw_probs=True,
)

monitor = EOSProbabilityMonitor(
    config=config,
    eos_token_id=tokenizer.eos_token_id,
    tokenizer=tokenizer,
)

# 3. 生成并监控
prompts = ["Solve: 2+2=", "What is 5*6?"]
sampling_params = SamplingParams(
    temperature=1.0,
    max_tokens=256,
    logprobs=20,  # 必须启用 logprobs
)

outputs = llm.generate(prompts, sampling_params)

# 4. 记录 EOS 概率
monitor.record_batch(outputs, step=0)

# 5. 保存结果
monitor.save()
monitor.print_summary()

# 6. 可视化
visualizer = EOSVisualizer("./my_eos_analysis")
visualizer.create_all_plots()
visualizer.print_analysis()
```

### 自定义分析

```python
from verl.utils.eos_visualizer import EOSVisualizer
import matplotlib.pyplot as plt
import numpy as np

# 加载数据
visualizer = EOSVisualizer("./eos_analysis")

# 自定义分析：找出 EOS 概率下降最快的位置
stats = visualizer.stats["0"]  # Step 0

positions = [s["position"] for s in stats]
mean_probs = [s["mean_prob"] for s in stats]

# 计算概率梯度
gradients = np.diff(mean_probs)
max_drop_idx = np.argmin(gradients)

print(f"EOS 概率下降最快的位置: {positions[max_drop_idx]}")
print(f"概率变化: {gradients[max_drop_idx]:.6f}")

# 自定义可视化
plt.figure(figsize=(12, 6))
plt.plot(positions[:-1], gradients, marker='o')
plt.axhline(y=0, color='r', linestyle='--', alpha=0.5)
plt.xlabel("Position")
plt.ylabel("EOS Probability Gradient")
plt.title("EOS Probability Change Rate")
plt.grid(True, alpha=0.3)
plt.savefig("./eos_gradient.png", dpi=300)
```

---

## 解读结果

### 正常情况

如果 EOS 概率随位置递增：
```
Position 0:  EOS prob = 0.02
Position 10: EOS prob = 0.05
Position 20: EOS prob = 0.15
Position 50: EOS prob = 0.45
Position 100: EOS prob = 0.80
```

**解释：** 模型在生成过程中逐渐"意识到"应该结束，这是正常的行为。

### 异常情况 1：EOS 概率过低

```
Position 0:  EOS prob = 0.001
Position 10: EOS prob = 0.002
Position 20: EOS prob = 0.005
Position 50: EOS prob = 0.01
Position 100: EOS prob = 0.02
```

**解释：** 模型"不愿意"结束生成，会产生很长的回复。

**可能原因：**
- 训练过程中奖励了长回复
- 模型过度优化了"详细性"
- EOS token 的 logit 被抑制

**解决方案：**
1. 在奖励函数中加入长度惩罚
2. 调整 KL 散度系数
3. 使用 length normalization

### 异常情况 2：训练后 EOS 概率下降

```
训练前 Position 50: EOS prob = 0.30
训练后 Position 50: EOS prob = 0.10
```

**解释：** 训练使模型更倾向于生成长回复。

**可能原因：**
- 奖励模型偏好长回复
- 数据集中长回复获得更高奖励
- 训练过程中的 exploration 不足

**解决方案：**
1. 检查奖励模型的偏差
2. 在奖励中加入长度正则化：`reward = base_reward - length_penalty * length`
3. 使用 GRPO 等算法，减少对长度的隐式偏好

---

## 常见问题

### Q1: 为什么需要启用 `logprobs`？

**A:** vLLM 默认只返回采样的 token，不返回所有 token 的概率。启用 `logprobs` 后，vLLM 会返回 top-k token 的概率，我们才能提取 EOS token 的概率。

### Q2: 如果 EOS token 不在 top-k 中怎么办？

**A:** 如果 EOS token 不在 top-k 中，说明其概率非常低（< 1/vocab_size）。我们将其概率记为 0，这在分析中是合理的近似。

### Q3: 分析需要多少样本？

**A:** 
- **快速验证：** 50-100 个样本
- **可靠分析：** 200-500 个样本
- **发表论文：** 1000+ 个样本

### Q4: 可以在训练过程中实时监控吗？

**A:** 目前的实现主要支持离线分析。在线监控需要修改 rollout 代码，这比较复杂。建议：
1. 定期保存 checkpoint
2. 对每个 checkpoint 运行离线分析
3. 对比不同 checkpoint 的结果

### Q5: 分析很慢怎么办？

**A:** 
- 使用 vLLM（比 HF Transformers 快 10-20 倍）
- 减少 `--num_samples`
- 增加 `--gpu_memory_utilization`（如果显存充足）
- 使用更小的模型进行初步验证

---

## 最佳实践

### 1. 建立 Baseline

在训练前，先分析基础模型：
```bash
python scripts/analyze_eos_probabilities.py \
    --model_path <your_base_model> \
    --data_file <your_data> \
    --num_samples 200 \
    --output_dir ./eos_baseline
```

### 2. 定期检查

在训练过程中，每隔一定步数保存 checkpoint 并分析：
```bash
# 训练脚本中
trainer.save_freq=500  # 每 500 步保存一次

# 分析脚本
for ckpt in checkpoints/step_*; do
    python scripts/analyze_eos_probabilities.py \
        --model_path $ckpt \
        --data_file <your_data> \
        --num_samples 100 \
        --output_dir ./eos_analysis_$(basename $ckpt)
done
```

### 3. 对比分析

使用可视化工具对比不同阶段：
```python
import matplotlib.pyplot as plt
from verl.utils.eos_visualizer import EOSVisualizer

# 加载多个分析结果
steps = [0, 500, 1000, 1500, 2000]
visualizers = [EOSVisualizer(f"./eos_analysis_step_{s}") for s in steps]

# 对比 Position 50 的 EOS 概率
fig, ax = plt.subplots(figsize=(10, 6))
for step, viz in zip(steps, visualizers):
    stats = viz.stats["0"]
    pos_50_stat = next(s for s in stats if s["position"] == 50)
    ax.scatter(step, pos_50_stat["mean_prob"], s=100)

ax.plot(steps, [viz.stats["0"][50]["mean_prob"] for viz in visualizers])
ax.set_xlabel("Training Step")
ax.set_ylabel("EOS Probability at Position 50")
ax.set_title("EOS Probability Evolution During Training")
plt.savefig("./eos_evolution.png", dpi=300)
```

---

## 参考资料

- [VERL 文档](../README.md)
- [vLLM 文档](https://docs.vllm.ai/)
- 相关论文：
  - "Training Language Models to Self-Correct via Reinforcement Learning" (2024)
  - "Understanding and Mitigating Length Bias in RLHF" (2024)

---

## 贡献

如果你有改进建议或发现 bug，欢迎提交 Issue 或 Pull Request！

## 许可证

Apache 2.0 License

