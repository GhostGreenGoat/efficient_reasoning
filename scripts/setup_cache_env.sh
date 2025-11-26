#!/bin/bash
# Setup cache environment to use larger disk (/root/autodl-tmp)
# This script sets environment variables to redirect caches to the 50GB disk

# Colors for output
GREEN='\033[0;32m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

echo -e "${BLUE}=========================================="
echo "VERL Cache Environment Setup"
echo -e "==========================================${NC}"
echo ""

# Create cache directories if they don't exist
echo "Creating cache directories on /root/autodl-tmp..."
mkdir -p /root/autodl-tmp/.cache/modelscope
mkdir -p /root/autodl-tmp/.cache/huggingface
mkdir -p /root/autodl-tmp/.cache/pip
mkdir -p /root/autodl-tmp/ray_tmp
mkdir -p /root/autodl-tmp/data

echo -e "${GREEN}✓ Cache directories created${NC}"
echo ""

# Export environment variables
export MODELSCOPE_CACHE=/root/autodl-tmp/.cache/modelscope
export HF_HOME=/root/autodl-tmp/.cache/huggingface
export TRANSFORMERS_CACHE=/root/autodl-tmp/.cache/huggingface/transformers
export HF_DATASETS_CACHE=/root/autodl-tmp/.cache/huggingface/datasets
export PIP_CACHE_DIR=/root/autodl-tmp/.cache/pip
export RAY_TMPDIR=/root/autodl-tmp/ray_tmp

echo "Environment variables set:"
echo "  MODELSCOPE_CACHE=$MODELSCOPE_CACHE"
echo "  HF_HOME=$HF_HOME"
echo "  TRANSFORMERS_CACHE=$TRANSFORMERS_CACHE"
echo "  HF_DATASETS_CACHE=$HF_DATASETS_CACHE"
echo "  PIP_CACHE_DIR=$PIP_CACHE_DIR"
echo "  RAY_TMPDIR=$RAY_TMPDIR"
echo ""

# Show disk space
echo "Disk space on cache disk:"
df -h /root/autodl-tmp | grep -v Filesystem
echo ""
echo "Disk space on root disk:"
df -h / | grep -v Filesystem
echo ""

echo -e "${GREEN}=========================================="
echo "Setup complete!"
echo "==========================================${NC}"
echo ""
echo "To use these settings, run:"
echo "  source /root/verl/scripts/setup_cache_env.sh"
echo ""
echo "Or add to your ~/.bashrc for permanent effect:"
echo "  echo 'source /root/verl/scripts/setup_cache_env.sh' >> ~/.bashrc"

