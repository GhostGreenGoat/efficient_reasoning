#!/bin/bash
# 快捷脚本：使用本地DeepSeek-R1模型运行分析
# 用法: bash run_analysis.sh [样本数]

SAMPLES=${1:-50}  # 默认50个样本

echo "🚀 运行思维链概率分析"
echo "   模型: DeepSeek-R1-Distill-Qwen-7B (本地)"
echo "   样本数: $SAMPLES"
echo ""

bash scripts/quick_eos_analysis.sh \
  --model /root/autodl-tmp/.cache/modelscope/deepseek-ai/DeepSeek-R1-Distill-Qwen-7B \
  --samples $SAMPLES \
  --max-tokens 512

