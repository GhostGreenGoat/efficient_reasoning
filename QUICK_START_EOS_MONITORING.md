# 🚀 EOS 监控快速开始指南

## 你的目标

监控 **EOS (End-of-Sequence) token 出现概率**，以解释和监控**思维链为何越训越长**。

---

## 最快开始（3 步）

### 1️⃣ 运行快速分析

```bash
cd /root/verl
bash scripts/quick_eos_analysis.sh --samples 20
```

### 2️⃣ 查看结果

```bash
ls -lh eos_analysis_*/
# 会看到：
#   - eos_prob_by_position.png  (EOS 概率随位置变化)
#   - eos_stats.json            (统计数据)
#   - generated_responses.csv   (生成的回复)
```

### 3️⃣ 理解结果

打开 `eos_prob_by_position.png`，看 EOS 概率曲线：
- **正常**: 概率随位置递增 (0.01 → 0.05 → 0.2 → 0.5)
- **异常**: 概率一直很低 (0.01 → 0.02 → 0.03 → 0.05) ⚠️ 回复会很长！

---

## 分析 DeepSeek-R1-Distill-Qwen-3B

```bash
export VERL_USE_MODELSCOPE=True

python scripts/analyze_eos_probabilities.py \
    --model_path deepseek-ai/DeepSeek-R1-Distill-Qwen-3B \
    --data_file /root/data/gsm8k/test.parquet \
    --num_samples 100 \
    --output_dir ./eos_deepseek_r1 \
    --max_tokens 512
```

---

## 对比训练前后

```bash
# 训练前
python scripts/analyze_eos_probabilities.py \
    --model_path Qwen/Qwen2.5-1.5B-Instruct \
    --data_file /root/data/gsm8k/test.parquet \
    --num_samples 100 \
    --output_dir ./eos_before

# 训练后（假设你有 checkpoint）
python scripts/analyze_eos_probabilities.py \
    --model_path ./checkpoints/step_1000 \
    --data_file /root/data/gsm8k/test.parquet \
    --num_samples 100 \
    --output_dir ./eos_after

# 对比 Position 50 的 EOS 概率
python -c "
import json
before = json.load(open('./eos_before/eos_stats.json'))
after = json.load(open('./eos_after/eos_stats.json'))
pos_50_before = [s for s in before['0'] if s['position'] == 50][0]
pos_50_after = [s for s in after['0'] if s['position'] == 50][0]
print(f'训练前: {pos_50_before[\"mean_prob\"]:.6f}')
print(f'训练后: {pos_50_after[\"mean_prob\"]:.6f}')
change = pos_50_after['mean_prob'] - pos_50_before['mean_prob']
print(f'变化: {change:.6f} ({change/pos_50_before[\"mean_prob\"]*100:+.1f}%)')
"
```

---

## 自定义分析

```bash
# 使用自己的 prompts
python scripts/analyze_eos_probabilities.py \
    --model_path Qwen/Qwen2.5-1.5B-Instruct \
    --prompts \
        "Solve: 123 * 456 = ?" \
        "Explain quantum physics simply." \
    --output_dir ./my_analysis \
    --max_tokens 256
```

---

## Python API

```python
from verl.utils.eos_monitor import EOSMonitorConfig, EOSProbabilityMonitor
from verl.utils.eos_visualizer import EOSVisualizer
from vllm import LLM, SamplingParams

# 1. 初始化
llm = LLM(model="Qwen/Qwen2.5-1.5B-Instruct", gpu_memory_utilization=0.3)
tokenizer = llm.get_tokenizer()

config = EOSMonitorConfig(enable=True, save_dir="./analysis")
monitor = EOSProbabilityMonitor(config, tokenizer.eos_token_id, tokenizer)

# 2. 生成并监控
prompts = ["Solve: 2+2="]
outputs = llm.generate(prompts, SamplingParams(logprobs=20, max_tokens=256))
monitor.record_batch(outputs, step=0)

# 3. 保存和可视化
monitor.save()
visualizer = EOSVisualizer("./analysis")
visualizer.create_all_plots()
visualizer.print_analysis()
```

---

## 输出文件说明

```
eos_analysis/
├── eos_stats.json                   # 📊 每个位置的统计数据
├── eos_prob_by_position.png        # 📈 概率-位置曲线
├── eos_prob_heatmap.png            # 🔥 热力图
├── eos_prob_trend.png              # 📉 趋势图
├── response_length_trend.png       # 📏 长度趋势
└── generated_responses.csv         # 📝 生成的回复
```

---

## 结果解读

### ✅ 正常情况

```
Position 0:   EOS prob = 0.02  ▂
Position 10:  EOS prob = 0.05  ▃
Position 50:  EOS prob = 0.30  ▆
Position 100: EOS prob = 0.70  █
```

模型知道何时该结束。

### ⚠️ 异常情况：EOS 概率过低

```
Position 0:   EOS prob = 0.001 ▁
Position 10:  EOS prob = 0.002 ▁
Position 50:  EOS prob = 0.010 ▁
Position 100: EOS prob = 0.020 ▂
```

**问题**: 模型"不愿意"结束，导致回复过长。

**原因**:
- 训练奖励了长回复
- EOS token 被抑制

**解决**:
1. 在奖励中加入长度惩罚: `reward = base_reward - λ * length`
2. 调整 KL 散度系数
3. 检查奖励模型偏差

### ⚠️ 训练后 EOS 概率下降

```
训练前 Position 50: 0.30
训练后 Position 50: 0.10  ⬇️ 下降 67%
```

**说明**: 训练使模型倾向于生成更长的回复。

---

## 常见问题

### Q: 分析需要多久？
A: 
- 50 样本: ~2-5 分钟
- 100 样本: ~5-10 分钟
- 使用 vLLM 会快很多

### Q: 需要多少显存？
A: 
- 1.5B 模型: ~4-6 GB
- 3B 模型: ~8-12 GB
- 可以调整 `--gpu_memory_utilization` 参数

### Q: 如何减少分析时间？
A:
```bash
# 减少样本数
--num_samples 20

# 减少最大 token 数
--max_tokens 128

# 增加 GPU 内存使用（如果有余量）
--gpu_memory_utilization 0.6
```

### Q: CUDA OOM 怎么办？
A:
```bash
# 降低 GPU 内存使用
--gpu_memory_utilization 0.2

# 减少样本数
--num_samples 10
```

---

## 📚 更多文档

- **详细指南**: [docs/EOS_MONITORING_GUIDE.md](docs/EOS_MONITORING_GUIDE.md)
- **完整参考**: [EOS_MONITORING_README.md](EOS_MONITORING_README.md)
- **实现总结**: [EOS_MONITORING_SUMMARY.md](EOS_MONITORING_SUMMARY.md)

---

## 🎯 下一步

1. **运行 demo**: `python examples/eos_monitoring_demo.py`
2. **分析你的模型**: 修改 `--model_path` 参数
3. **对比训练前后**: 分析不同 checkpoint
4. **调整训练策略**: 根据 EOS 概率调整奖励函数

---

**祝你研究顺利！🚀**

有问题请查看详细文档或提交 Issue。
