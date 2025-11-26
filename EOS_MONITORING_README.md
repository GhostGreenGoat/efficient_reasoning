# EOS Token Probability Monitoring for VERL

## 🎯 目标

监控和分析 **EOS (End-of-Sequence) token 概率**，以理解和解释：
- **为什么思维链（Chain-of-Thought）在 RL 训练过程中会越来越长？**
- **EOS token 概率如何随训练步数和序列位置变化？**

---

## 🚀 快速开始（5 分钟）

### 1. 最简单的方式

```bash
cd /root/verl

# 运行快速分析（使用默认参数）
bash scripts/quick_eos_analysis.sh

# 或指定参数
bash scripts/quick_eos_analysis.sh \
    --model Qwen/Qwen2.5-1.5B-Instruct \
    --data /root/data/gsm8k/test.parquet \
    --samples 50 \
    --output ./my_eos_analysis
```

### 2. 查看结果

```bash
# 查看生成的文件
ls -lh ./eos_analysis_*/

# 查看统计数据
cat ./eos_analysis_*/eos_stats.json | head -50

# 查看生成的回复
cat ./eos_analysis_*/generated_responses.csv | head -10
```

### 3. 可视化结果

生成的图表会自动保存在输出目录中：
- `eos_prob_by_position.png` - EOS 概率随位置变化
- `eos_prob_heatmap.png` - EOS 概率热力图
- `eos_prob_trend.png` - EOS 概率随训练变化
- `response_length_trend.png` - 回复长度趋势

---

## 📚 工具概览

### 1. 核心模块

| 文件 | 功能 | 位置 |
|------|------|------|
| `eos_monitor.py` | EOS 概率监控核心类 | `verl/utils/` |
| `eos_visualizer.py` | 可视化工具 | `verl/utils/` |
| `analyze_eos_probabilities.py` | 主分析脚本 | `scripts/` |
| `quick_eos_analysis.sh` | 快速分析脚本 | `scripts/` |

### 2. 文档

| 文件 | 内容 |
|------|------|
| `EOS_MONITORING_GUIDE.md` | 详细使用指南 | `docs/` |
| `EOS_MONITORING_README.md` | 快速参考（本文件） | 根目录 |

---

## 💡 使用场景

### 场景 1：分析基础模型

```bash
# 分析 DeepSeek-R1-Distill-Qwen-3B
export VERL_USE_MODELSCOPE=True

python scripts/analyze_eos_probabilities.py \
    --model_path deepseek-ai/DeepSeek-R1-Distill-Qwen-3B \
    --data_file /root/data/gsm8k/test.parquet \
    --num_samples 100 \
    --output_dir ./eos_deepseek_r1 \
    --max_tokens 512
```

### 场景 2：对比训练前后

```bash
# 训练前
python scripts/analyze_eos_probabilities.py \
    --model_path Qwen/Qwen2.5-1.5B-Instruct \
    --data_file /root/data/gsm8k/test.parquet \
    --num_samples 100 \
    --output_dir ./eos_before

# 训练后
python scripts/analyze_eos_probabilities.py \
    --model_path ./checkpoints/step_1000 \
    --data_file /root/data/gsm8k/test.parquet \
    --num_samples 100 \
    --output_dir ./eos_after

# 对比结果
python -c "
from verl.utils.eos_visualizer import EOSVisualizer
import matplotlib.pyplot as plt

viz_before = EOSVisualizer('./eos_before')
viz_after = EOSVisualizer('./eos_after')

# 对比 Position 50 的 EOS 概率
stats_before = viz_before.stats['0']
stats_after = viz_after.stats['0']

pos_50_before = next(s for s in stats_before if s['position'] == 50)
pos_50_after = next(s for s in stats_after if s['position'] == 50)

print(f'训练前 Position 50 EOS 概率: {pos_50_before[\"mean_prob\"]:.6f}')
print(f'训练后 Position 50 EOS 概率: {pos_50_after[\"mean_prob\"]:.6f}')
print(f'变化: {(pos_50_after[\"mean_prob\"] - pos_50_before[\"mean_prob\"]):.6f}')
"
```

### 场景 3：自定义 prompts

```bash
python scripts/analyze_eos_probabilities.py \
    --model_path Qwen/Qwen2.5-1.5B-Instruct \
    --prompts \
        "Solve step by step: What is 123 * 456?" \
        "Explain the theory of relativity in simple terms." \
        "Write a Python function to sort a list." \
    --output_dir ./eos_custom \
    --max_tokens 512
```

---

## 🔧 Python API

### 基础用法

```python
from verl.utils.eos_monitor import EOSMonitorConfig, EOSProbabilityMonitor
from verl.utils.eos_visualizer import EOSVisualizer
from vllm import LLM, SamplingParams

# 1. 初始化
llm = LLM(model="Qwen/Qwen2.5-1.5B-Instruct")
tokenizer = llm.get_tokenizer()

config = EOSMonitorConfig(
    enable=True,
    save_dir="./my_analysis",
    compute_stats=True,
)

monitor = EOSProbabilityMonitor(
    config=config,
    eos_token_id=tokenizer.eos_token_id,
    tokenizer=tokenizer,
)

# 2. 生成并监控
prompts = ["Solve: 2+2=", "What is 5*6?"]
sampling_params = SamplingParams(
    temperature=1.0,
    max_tokens=256,
    logprobs=20,  # 必须启用！
)

outputs = llm.generate(prompts, sampling_params)
monitor.record_batch(outputs, step=0)

# 3. 保存和可视化
monitor.save()
monitor.print_summary()

visualizer = EOSVisualizer("./my_analysis")
visualizer.create_all_plots()
visualizer.print_analysis()
```

### 高级用法：多步监控

```python
# 模拟训练过程中的多步监控
for step in range(0, 1000, 100):
    # 加载 checkpoint
    llm = LLM(model=f"./checkpoints/step_{step}")
    
    # 生成
    outputs = llm.generate(prompts, sampling_params)
    
    # 记录
    monitor.record_batch(outputs, step=step)
    
    # 定期保存
    if step % 500 == 0:
        monitor.save()

# 最终分析
visualizer = EOSVisualizer("./my_analysis")
visualizer.create_all_plots()
```

---

## 📊 输出解读

### 正常情况

EOS 概率应该随位置递增：

```
Position 0:   0.02  ▂
Position 10:  0.05  ▃
Position 20:  0.15  ▅
Position 50:  0.45  ▇
Position 100: 0.80  █
```

### ⚠️ 异常情况：EOS 概率过低

```
Position 0:   0.001 ▁
Position 10:  0.002 ▁
Position 20:  0.005 ▁
Position 50:  0.01  ▁
Position 100: 0.02  ▂
```

**问题：** 模型"不愿意"结束，导致回复过长。

**解决方案：**
1. 在奖励函数中加入长度惩罚
2. 调整 KL 散度系数
3. 检查奖励模型是否偏好长回复

### ⚠️ 异常情况：训练后 EOS 概率下降

```
训练前: Position 50 = 0.30
训练后: Position 50 = 0.10  ⬇️ 下降 67%
```

**问题：** 训练使模型更倾向于生成长回复。

**解决方案：**
1. 检查奖励模型的偏差
2. 使用长度正则化：`reward = base_reward - λ * length`
3. 考虑使用 GRPO 等算法

---

## 🛠️ 故障排除

### 问题 1：`ModuleNotFoundError: No module named 'vllm'`

```bash
# 确保在 verl 环境中
conda activate verl

# 检查 vLLM 是否安装
python -c "import vllm; print(vllm.__version__)"
```

### 问题 2：CUDA OOM

```bash
# 减少样本数
--num_samples 20

# 减少最大 token 数
--max_tokens 128

# 降低 GPU 内存使用
--gpu_memory_utilization 0.3
```

### 问题 3：分析很慢

```bash
# 使用 vLLM（默认）
--use_vllm

# 增加 GPU 内存使用（如果有余量）
--gpu_memory_utilization 0.6

# 减少样本数
--num_samples 50
```

### 问题 4：找不到数据文件

```bash
# 检查文件是否存在
ls -lh /root/data/gsm8k/test.parquet

# 或使用自定义 prompts
--prompts "Prompt 1" "Prompt 2" "Prompt 3"
```

---

## 📖 详细文档

查看完整文档：[EOS_MONITORING_GUIDE.md](docs/EOS_MONITORING_GUIDE.md)

包含：
- 详细参数说明
- 更多使用示例
- 高级自定义分析
- 最佳实践
- 常见问题解答

---

## 🤝 贡献

欢迎提交 Issue 和 Pull Request！

如果你有以下想法，请联系我们：
- 新的可视化方式
- 更高效的实现
- 与训练流程的集成
- 其他分析指标

---

## 📝 示例输出

### 终端输出

```
==========================================================
EOS Probability Monitor Summary
==========================================================
Total steps recorded: 1
Total samples: 100

Average EOS probability by position (across all steps):
Position   Avg Prob     Std Dev     
----------------------------------------------------------
0          0.012345     0.005678
10         0.023456     0.008901
20         0.045678     0.012345
50         0.123456     0.034567
100        0.345678     0.067890
... (212 more positions)
==========================================================

[EOS Visualizer] Creating all plots...
  1/4: EOS probability by position...
  2/4: EOS probability heatmap...
  3/4: EOS probability trends...
  4/4: Response length trend...

[EOS Visualizer] All plots saved to ./eos_analysis

==========================================================
Analysis complete!
Results saved to: ./eos_analysis
==========================================================
```

### 生成的文件

```
eos_analysis/
├── metadata.json                    # 元数据
├── eos_stats.json                   # 统计数据
├── eos_raw_probs.json              # 原始概率
├── generated_responses.csv          # 生成的回复
├── eos_prob_by_position.png        # 📊 概率-位置图
├── eos_prob_heatmap.png            # 📊 热力图
├── eos_prob_trend.png              # 📊 趋势图
└── response_length_trend.png       # 📊 长度趋势图
```

---

## 📄 许可证

Apache 2.0 License

---

**Happy Analyzing! 🎉**

如有问题，请查看 [详细文档](docs/EOS_MONITORING_GUIDE.md) 或提交 Issue。

