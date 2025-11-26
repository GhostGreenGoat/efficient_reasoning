# 🎯 Context Length 功能总结

## ✅ 已完成的修改

### **1. 核心脚本更新**

#### `scripts/analyze_token_prob_by_context.py`
- ✅ 添加 `--context-length` 参数 (默认=1)
- ✅ 支持提取前k个token (k=1,2,3,...)
- ✅ 自动处理tuple类型的token序列
- ✅ JSON序列化支持tuple到string转换
- ✅ 打印逻辑适配k>1的情况

#### `scripts/visualize_prob_context.py`
- ✅ 无需修改，自动兼容任意k值
- ✅ 图表正常显示k>1的结果

---

## 🔧 使用方法

### **一行命令改变k值**

```bash
# k=1 (默认)
python3 scripts/analyze_token_prob_by_context.py <dir> --model-path <model> --context-length 1

# k=2
python3 scripts/analyze_token_prob_by_context.py <dir> --model-path <model> --context-length 2

# k=3
python3 scripts/analyze_token_prob_by_context.py <dir> --model-path <model> --context-length 3
```

**只需改变一个参数**: `--context-length K`

---

## 📊 测试结果

### ✅ k=1 测试
```
Context length: 1 token(s)
Top tokens:
  1. .\n         89.05%
  2. \n           4.65%
```

### ✅ k=2 测试
```
Context length: 2 token(s)
Top tokens:
  1. 0 .\n        11.68%
  2. total .\n     2.22%
  3. 2 .\n         2.22%
```

### ✅ k=3 测试
```
Context length: 3 token(s)
Top tokens:
  1. 0 0 .\n       6.01%
  2. in total .\n   1.78%
  3. 6 0 .\n        1.34%
```

---

## 🎨 可视化测试

```bash
python3 scripts/visualize_prob_context.py prob_context_k2.json --output-dir k2_viz
```

✅ 生成6张图表，全部正常工作！

---

## 💡 关键技术点

### **1. Token序列表示**
- k=1: 字符串 `".\n"`
- k>1: tuple `("total", ".\n")` → 序列化为 `"total .\n"`

### **2. JSON序列化**
```python
# Tuple keys → String keys
if isinstance(key, tuple):
    str_key = ' '.join(str(t) for t in key)
```

### **3. 打印适配**
```python
if isinstance(token, tuple):
    display = ' '.join(repr(t)[1:-1] for t in token)
else:
    display = repr(token)[1:-1]
```

---

## 📁 生成的文件

```
/root/verl/
├── scripts/
│   ├── analyze_token_prob_by_context.py  ⭐ 已更新
│   ├── visualize_prob_context.py         ✅ 兼容
│   └── README_CONTEXT_LENGTH.md          📖 新文档
├── thinking_analysis_20251107_124156/
│   ├── prob_context_k1.json              📊 k=1结果
│   ├── prob_context_k2.json              📊 k=2结果
│   ├── prob_context_k3.json              📊 k=3结果
│   └── k2_viz/                           🎨 k=2可视化
│       ├── token_comparison.png
│       ├── high_prob_tokens.png
│       ├── low_prob_tokens.png
│       ├── probability_distribution.png
│       ├── distinctive_tokens.png
│       └── summary.png
└── CONTEXT_LENGTH_SUMMARY.md             📝 本文件
```

---

## 🎯 改进效果

| 指标 | 改进前 | 改进后 |
|------|--------|--------|
| **灵活性** | 固定分析1个token | ✅ 任意k值 |
| **信息量** | 单一token信息 | ✅ 完整上下文模式 |
| **使用难度** | N/A | ✅ 只改1个参数 |
| **兼容性** | N/A | ✅ 向后兼容k=1 |

---

## 🚀 快速测试命令

```bash
cd /root/verl

# 测试k=2并可视化
python3 scripts/analyze_token_prob_by_context.py \
    thinking_analysis_20251107_124156 \
    --model-path "/root/autodl-tmp/.cache/modelscope/deepseek-ai/DeepSeek-R1-Distill-Qwen-7B" \
    --context-length 2 \
    --top-n 15 \
    --output thinking_analysis_20251107_124156/test_k2.json

python3 scripts/visualize_prob_context.py \
    thinking_analysis_20251107_124156/test_k2.json
```

---

## ✨ 特性总结

✅ **单参数控制**: 只需 `--context-length K`
✅ **向后兼容**: 默认k=1保持原有行为
✅ **自动适配**: 打印、序列化、可视化全自动
✅ **灵活可扩展**: 支持任意k值 (1, 2, 3, ...)
✅ **文档完善**: 详细使用说明和示例

---

**最后更新**: 2025-11-07 13:50
**状态**: ✅ 测试通过，可投入使用
