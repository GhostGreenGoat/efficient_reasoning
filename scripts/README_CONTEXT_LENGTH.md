# 上下文长度参数说明 (Context Length Parameter)

## 概述

`analyze_token_prob_by_context.py` 和 `visualize_prob_context.py` 现在支持分析目标token前的 **k个token** 而不仅仅是前1个。

---

## 🎯 核心参数

### `--context-length K`

控制在分析高/低概率位置时，提取前面多少个token。

- **默认值**: `1` (只看前1个token)
- **范围**: `1, 2, 3, ...` (任意正整数)
- **效果**: 
  - `k=1`: 分析单个前置token (如: `.\n`)
  - `k=2`: 分析前2个token组合 (如: `total .\n`)
  - `k=3`: 分析前3个token组合 (如: `in total .\n`)

---

## 📊 使用示例

### **示例1: 分析前1个token (默认)**

```bash
python3 scripts/analyze_token_prob_by_context.py \
    thinking_analysis_20251107_124156 \
    --model-path "/root/autodl-tmp/.cache/modelscope/deepseek-ai/DeepSeek-R1-Distill-Qwen-7B" \
    --context-length 1 \
    --output thinking_analysis/prob_context_k1.json
```

**结果示例**:
```
Top tokens:
1. .\n         89.05%
2. \n           4.65%
3. </think>     1.00%
```

---

### **示例2: 分析前2个token**

```bash
python3 scripts/analyze_token_prob_by_context.py \
    thinking_analysis_20251107_124156 \
    --model-path "/root/autodl-tmp/.cache/modelscope/deepseek-ai/DeepSeek-R1-Distill-Qwen-7B" \
    --context-length 2 \
    --output thinking_analysis/prob_context_k2.json
```

**结果示例**:
```
Top token combinations (前2个):
1. 0 .\n         11.68%
2. total .\n      2.22%
3. 2 .\n          2.22%
4. hours .\n      1.78%
```

---

### **示例3: 分析前3个token**

```bash
python3 scripts/analyze_token_prob_by_context.py \
    thinking_analysis_20251107_124156 \
    --model-path "/root/autodl-tmp/.cache/modelscope/deepseek-ai/DeepSeek-R1-Distill-Qwen-7B" \
    --context-length 3 \
    --output thinking_analysis/prob_context_k3.json
```

**结果示例**:
```
Top token combinations (前3个):
1. 0 0 .\n           6.01%
2. in total .\n       1.78%
3. 6 0 .\n            1.34%
4. years old .\n      1.34%
```

---

## 🎨 可视化结果

可视化脚本 **自动适配** 任意k值的结果：

```bash
# 可视化k=2的结果
python3 scripts/visualize_prob_context.py \
    thinking_analysis/prob_context_k2.json \
    --output-dir thinking_analysis/k2_viz
```

**生成的图表**:
- `token_comparison.png` - 高低概率对比
- `high_prob_tokens.png` - 高概率token分布
- `low_prob_tokens.png` - 低概率token分布
- `distinctive_tokens.png` - 特征token富集分析
- `probability_distribution.png` - 概率分布直方图
- `summary.png` - 文字总结

---

## 🔍 不同k值的适用场景

| k值 | 适用场景 | 示例 | 信息量 |
|-----|---------|------|--------|
| **1** | 快速找出最直接的trigger token | `.\n` | ⭐ 简洁 |
| **2** | 分析简单的上下文模式 | `total .\n` | ⭐⭐ 适中 |
| **3** | 理解更完整的短语结构 | `in total .\n` | ⭐⭐⭐ 详细 |
| **4+** | 深入分析完整句子模式 | `are in total .\n` | ⭐⭐⭐⭐ 非常详细 |

---

## 💡 关键发现

### **k=1 分析**:
- ✅ **`.\n` (句号+换行) 占89%** - 最强信号
- 模型倾向在句子结束后输出 `</think>`

### **k=2 分析**:
- ✅ **数字 + `.\n`** 非常常见 (如: `0 .\n`, `2 .\n`)
- ✅ **结论词 + `.\n`** 也很常见 (如: `total .\n`, `hours .\n`)
- 模型在给出**数值结论**后更倾向结束思考

### **k=3 分析**:
- ✅ **完整数值短语** (如: `0 0 .\n`, `years old .\n`)
- ✅ **总结性短语** (如: `in total .\n`)
- 展示了模型的**完整推理终止模式**

---

## 🚀 快速开始

### 一键运行所有k值分析：

```bash
cd /root/verl

# k=1
bash -c 'python3 scripts/analyze_token_prob_by_context.py \
    thinking_analysis_20251107_124156 \
    --model-path "/root/autodl-tmp/.cache/modelscope/deepseek-ai/DeepSeek-R1-Distill-Qwen-7B" \
    --context-length 1 \
    --output thinking_analysis_20251107_124156/prob_k1.json'

# k=2
bash -c 'python3 scripts/analyze_token_prob_by_context.py \
    thinking_analysis_20251107_124156 \
    --model-path "/root/autodl-tmp/.cache/modelscope/deepseek-ai/DeepSeek-R1-Distill-Qwen-7B" \
    --context-length 2 \
    --output thinking_analysis_20251107_124156/prob_k2.json'

# k=3
bash -c 'python3 scripts/analyze_token_prob_by_context.py \
    thinking_analysis_20251107_124156 \
    --model-path "/root/autodl-tmp/.cache/modelscope/deepseek-ai/DeepSeek-R1-Distill-Qwen-7B" \
    --context-length 3 \
    --output thinking_analysis_20251107_124156/prob_k3.json'
```

---

## 📌 注意事项

1. **k值越大，统计越分散**
   - k=1: 集中在少数token
   - k=3: 分布更加均匀

2. **计算时间与k无关**
   - 所有k值的计算时间基本相同

3. **JSON序列化**
   - tuple类型的token组合会被转换为字符串
   - 格式: `"token1 token2 token3"`

4. **可视化脚本**
   - 无需修改，自动支持任意k值

---

## 🎯 推荐配置

**日常分析**: `--context-length 2`
- 平衡了简洁性和信息量
- 能看出有意义的上下文模式

**深入研究**: `--context-length 3`
- 展示完整的短语结构
- 适合论文写作和详细报告

**快速检查**: `--context-length 1`
- 最直接的结果
- 适合快速验证假设

---

## 📖 完整参数列表

```bash
python3 scripts/analyze_token_prob_by_context.py \
    <results_dir> \
    --model-path <model_path> \
    --context-length 2 \              # ⭐ 核心参数
    --high-threshold 0.7 \
    --low-threshold 0.3 \
    --top-n 30 \
    --output <output.json>
```

---

**更新日期**: 2025-11-07
**版本**: v2.0 (支持可变context length)

