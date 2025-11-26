#!/bin/bash
# Quick Token Probability Analysis Script
# This script provides a simple way to analyze token probabilities (EOS, thinking tokens, etc.)

set -e

# Setup cache directories on larger disk
source /root/verl/scripts/setup_cache_env.sh

# Disable hf_transfer for more stable downloads
export HF_HUB_ENABLE_HF_TRANSFER=0

# Use ModelScope for model download (accessible in mainland China)
export VERL_USE_MODELSCOPE=True

echo "=========================================="
echo "VERL Token Probability Analysis"
echo "=========================================="
echo ""

# Default parameters
MODEL_PATH="/root/autodl-tmp/.cache/modelscope/deepseek-ai/DeepSeek-R1-Distill-Qwen-7B"
DATA_FILE="/root/data/gsm8k/test.parquet"
NUM_SAMPLES=50
OUTPUT_DIR="./thinking_analysis_$(date +%Y%m%d_%H%M%S)"
MAX_TOKENS=512
TEMPERATURE=1.0
TARGET_TOKEN="</think>"  # Monitor end-of-thinking token by default

# Parse arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --model)
            MODEL_PATH="$2"
            shift 2
            ;;
        --data)
            DATA_FILE="$2"
            shift 2
            ;;
        --samples)
            NUM_SAMPLES="$2"
            shift 2
            ;;
        --output)
            OUTPUT_DIR="$2"
            shift 2
            ;;
        --max-tokens)
            MAX_TOKENS="$2"
            shift 2
            ;;
        --temperature)
            TEMPERATURE="$2"
            shift 2
            ;;
        --target-token)
            TARGET_TOKEN="$2"
            shift 2
            ;;
        --eos)
            # Monitor EOS token instead of thinking token
            TARGET_TOKEN=""
            shift 1
            ;;
        --help)
            echo "Usage: $0 [OPTIONS]"
            echo ""
            echo "Options:"
            echo "  --model PATH          Model path (default: deepseek-ai/DeepSeek-R1-Distill-Qwen-7B)"
            echo "  --data FILE           Data file (default: /root/data/gsm8k/test.parquet)"
            echo "  --samples N           Number of samples (default: 50)"
            echo "  --output DIR          Output directory (default: ./thinking_analysis_<timestamp>)"
            echo "  --max-tokens N        Max tokens to generate (default: 512)"
            echo "  --temperature T       Sampling temperature (default: 1.0)"
            echo "  --target-token TOKEN  Target token to monitor (default: </think>)"
            echo "  --eos                 Monitor EOS token instead of thinking token"
            echo "  --help                Show this help message"
            exit 0
            ;;
        *)
            echo "Unknown option: $1"
            echo "Use --help for usage information"
            exit 1
            ;;
    esac
done

echo "Configuration:"
echo "  Model: $MODEL_PATH"
echo "  Data: $DATA_FILE"
echo "  Samples: $NUM_SAMPLES"
echo "  Output: $OUTPUT_DIR"
echo "  Max tokens: $MAX_TOKENS"
echo "  Temperature: $TEMPERATURE"
if [ -n "$TARGET_TOKEN" ]; then
    echo "  Target token: '$TARGET_TOKEN'"
else
    echo "  Target token: EOS (default)"
fi
echo ""

# Check if data file exists
if [ ! -f "$DATA_FILE" ]; then
    echo "Error: Data file not found: $DATA_FILE"
    echo "Please provide a valid data file with --data"
    exit 1
fi

# Run analysis
echo "Starting analysis..."
echo ""

# Build command
CMD="python3 /root/verl/scripts/analyze_eos_probabilities.py \
    --model_path \"$MODEL_PATH\" \
    --data_file \"$DATA_FILE\" \
    --num_samples $NUM_SAMPLES \
    --output_dir \"$OUTPUT_DIR\" \
    --max_tokens $MAX_TOKENS \
    --temperature $TEMPERATURE \
    --use_vllm \
    --gpu_memory_utilization 0.9 \
    --create_plots"

# Add target token if specified
if [ -n "$TARGET_TOKEN" ]; then
    CMD="$CMD --target_token \"$TARGET_TOKEN\""
fi

# Execute
eval $CMD

echo ""
echo "=========================================="
echo "Analysis complete!"
echo "=========================================="
echo ""
echo "Results saved to: $OUTPUT_DIR"
echo ""
echo "Generated files:"
ls -lh "$OUTPUT_DIR"
echo ""
if [ -n "$TARGET_TOKEN" ]; then
    echo "View plots (monitoring '$TARGET_TOKEN' token):"
else
    echo "View plots (monitoring EOS token):"
fi
echo "  - Token probability by position: $OUTPUT_DIR/eos_prob_by_position.png"
echo "  - Token probability heatmap: $OUTPUT_DIR/eos_prob_heatmap.png"
echo "  - Token probability trends: $OUTPUT_DIR/eos_prob_trend.png"
echo "  - Response length trend: $OUTPUT_DIR/response_length_trend.png"
echo ""
echo "View data:"
echo "  - Metadata: $OUTPUT_DIR/metadata.json"
echo "  - Statistics: $OUTPUT_DIR/token_stats.json (also: eos_stats.json)"
echo "  - Generated responses: $OUTPUT_DIR/generated_responses.csv"
echo ""

