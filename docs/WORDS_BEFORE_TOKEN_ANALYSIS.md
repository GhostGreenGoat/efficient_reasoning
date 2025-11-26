# Words Before Token Analysis

## 📊 新增功能：分析思维链结束前的词

这个功能可以统计和分析在 `</think>` token（或其他目标token）之前出现的词，帮助理解模型在结束思维链时的行为模式。

---

## 🚀 快速使用

### 1. 运行分析

```bash
python scripts/analyze_words_before_thinking_end.py <结果目录>
```

**示例**：
```bash
python scripts/analyze_words_before_thinking_end.py ./thinking_analysis_20251106_231126
```

### 2. 生成可视化

```bash
python scripts/visualize_words_before_token.py <结果目录>/words_before_token.json
```

---

## 📋 输出内容

### 1. **终端输出**

显示：
- 包含/不包含目标token的样本数量
- Top N 高频词及其出现次数
- 示例上下文（目标token前5个词）
- 完整样本示例

### 2. **JSON 文件** (`words_before_token.json`)

包含：
```json
{
  "target_token": "</think>",
  "total_responses": 50,
  "responses_with_token": 33,
  "responses_without_token": 17,
  "word_frequencies": {
    "week.": 2,
    "total.": 2,
    ...
  },
  "sample_contexts": [
    "answer is $18 per day.",
    ...
  ],
  "examples": [...]
}
```

### 3. **可视化图表**

#### a) 词频柱状图 (`words_before_token_frequency.png`)
- 横向柱状图显示Top N词的出现频率
- 适合查看具体词的分布

#### b) 类别饼图 (`words_before_token_categories.png`)
- 将词分类为：标点、数字、数学符号、金额、普通词
- 适合宏观理解词的类型分布

---

## ⚙️ 高级用法

### 指定不同的目标token

```bash
python scripts/analyze_words_before_thinking_end.py \
  ./results_dir \
  --target-token "<think>"
```

### 调整显示数量

```bash
python scripts/analyze_words_before_thinking_end.py \
  ./results_dir \
  --top-n 50  # 显示前50个高频词
```

### 自定义输出位置

```bash
python scripts/analyze_words_before_thinking_end.py \
  ./results_dir \
  --output ./custom_analysis.json
```

---

## 📊 分析示例

### 示例1：DeepSeek-R1 GSM8K数据集

**发现**：
- 66%的回答包含 `</think>` token
- 最常见的词是**句号结尾的词**（`week.`, `total.`, `correct.`）
- 说明模型倾向在**陈述结论后**结束思维链

**典型模式**：
```
"So the answer is $18 per day." </think>
"Therefore, the total is 3." </think>
"Yes, that's correct." </think>
```

### 示例2：不同prompt风格对比

可以对比不同prompt风格下，模型结束思维链的模式是否不同：

```bash
# 标准prompt
python scripts/analyze_words_before_thinking_end.py ./results_standard

# 明确要求格式的prompt  
python scripts/analyze_words_before_thinking_end.py ./results_explicit
```

---

## 🔬 研究价值

### 1. **理解模型行为**
- 模型在什么情况下决定结束思考？
- 是否有固定的语言模式？

### 2. **改进训练数据**
- 如果发现模式过于单一，可能需要更多样化的训练数据
- 如果模式混乱，可能需要更清晰的标注

### 3. **优化推理策略**
- 如果某些词高频出现，可以用它们作为提前终止的信号
- 节省计算资源

### 4. **对比不同模型**
- 不同模型在结束思维链时的行为差异
- 帮助模型选型

---

## 🛠️ 集成到分析流程

### 在主分析后自动运行

编辑 `quick_eos_analysis.sh`，在末尾添加：

```bash
echo ""
echo "Analyzing words before token..."
python3 /root/verl/scripts/analyze_words_before_thinking_end.py "$OUTPUT_DIR"
python3 /root/verl/scripts/visualize_words_before_token.py "$OUTPUT_DIR/words_before_token.json"
```

---

## 📚 API参考

### `analyze_words_before_thinking_end.py`

```python
def extract_word_before_token(text: str, target_token: str) -> str | None:
    """提取目标token前的最后一个词"""

def extract_context_before_token(text: str, target_token: str, n_words: int) -> str | None:
    """提取目标token前N个词的上下文"""

def analyze_responses(csv_file: str, target_token: str) -> Dict:
    """分析所有回答并返回统计结果"""
```

### `visualize_words_before_token.py`

```python
def create_word_frequency_plot(word_freq_dict: dict, output_file: str, ...):
    """创建词频柱状图"""

def create_category_plot(word_freq_dict: dict, output_file: str):
    """创建类别饼图"""
```

---

## ❓ FAQ

**Q: 为什么有些样本没有目标token？**

A: 模型可能：
1. 直接给出答案，不使用思维链
2. 使用了其他格式的思维链标记
3. 达到max_tokens限制，思维链被截断

**Q: 词频分布很分散是正常的吗？**

A: 是的！这说明：
1. 模型的输出多样化（好事）
2. 没有固定的"套话"模式（好事）
3. 但也可能说明模型不稳定（需要进一步分析）

**Q: 如何分析多个词的组合？**

A: 可以修改 `extract_context_before_token` 的 `n_words` 参数，然后分析整个短语而不是单个词。

---

## 🔮 未来扩展

可能的扩展方向：

1. **N-gram分析**：分析2-3个词的组合模式
2. **情感分析**：分析词的情感倾向（确定性 vs 不确定性）
3. **时序分析**：分析词在整个回答中的位置分布
4. **跨模型对比**：对比不同模型的词分布差异
5. **因果分析**：某些词是否预示更高的正确率？

---

## 📝 引用

如果在研究中使用此功能，请引用：

```
VERL Token Analysis Framework
DeepSeek-R1 Thinking Token Analysis
https://github.com/volcengine/verl
```

---

**作者**: VERL团队  
**更新时间**: 2025-11-06  
**版本**: 1.0

