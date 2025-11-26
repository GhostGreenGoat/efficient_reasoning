#!/bin/bash
# VERL Training Startup Script with tmux
# This script creates a persistent tmux session for training

set -e

echo "=========================================="
echo "VERL GRPO Training - Tmux Session Setup"
echo "=========================================="
echo ""

# Check if tmux is installed
if ! command -v tmux &> /dev/null; then
    echo "❌ tmux not found. Installing..."
    apt-get update -qq && apt-get install -y tmux
    echo "✅ tmux installed successfully"
else
    echo "✅ tmux is already installed"
fi

# Session name
SESSION_NAME="verl_training"

# Check if session already exists
if tmux has-session -t $SESSION_NAME 2>/dev/null; then
    echo ""
    echo "⚠️  Session '$SESSION_NAME' already exists!"
    echo ""
    echo "Options:"
    echo "  1. Attach to existing session: tmux attach -t $SESSION_NAME"
    echo "  2. Kill and recreate: tmux kill-session -t $SESSION_NAME && bash $0"
    echo ""
    exit 1
fi

# Create new tmux session
echo ""
echo "Creating tmux session: $SESSION_NAME"
tmux new-session -d -s $SESSION_NAME

# Send commands to the session
echo "Setting up training environment..."
tmux send-keys -t $SESSION_NAME "cd /root/verl/examples/grpo_trainer" C-m
tmux send-keys -t $SESSION_NAME "conda activate verl" C-m
tmux send-keys -t $SESSION_NAME "echo '========================================'" C-m
tmux send-keys -t $SESSION_NAME "echo 'VERL GRPO Training - Qwen2.5-1.5B'" C-m
tmux send-keys -t $SESSION_NAME "echo '========================================'" C-m
tmux send-keys -t $SESSION_NAME "echo 'Configuration:'" C-m
tmux send-keys -t $SESSION_NAME "echo '  - Model: Qwen/Qwen2.5-1.5B-Instruct'" C-m
tmux send-keys -t $SESSION_NAME "echo '  - Algorithm: GRPO'" C-m
tmux send-keys -t $SESSION_NAME "echo '  - Batch size: 4'" C-m
tmux send-keys -t $SESSION_NAME "echo '  - Candidates per prompt: 5'" C-m
tmux send-keys -t $SESSION_NAME "echo '  - Training steps: 100'" C-m
tmux send-keys -t $SESSION_NAME "echo '  - Estimated time: ~1.2 hours'" C-m
tmux send-keys -t $SESSION_NAME "echo '========================================'" C-m
tmux send-keys -t $SESSION_NAME "echo ''" C-m
tmux send-keys -t $SESSION_NAME "echo 'Starting training in 3 seconds...'" C-m
tmux send-keys -t $SESSION_NAME "sleep 3" C-m
tmux send-keys -t $SESSION_NAME "bash run_qwen2.5_1.5b_single_gpu_smoke.sh" C-m

echo ""
echo "✅ Tmux session created successfully!"
echo ""
echo "=========================================="
echo "How to use:"
echo "=========================================="
echo ""
echo "1️⃣  Attach to the session:"
echo "   tmux attach -t $SESSION_NAME"
echo ""
echo "2️⃣  Detach from session (keep it running):"
echo "   Press: Ctrl+B, then D"
echo ""
echo "3️⃣  List all sessions:"
echo "   tmux ls"
echo ""
echo "4️⃣  Kill the session:"
echo "   tmux kill-session -t $SESSION_NAME"
echo ""
echo "5️⃣  View training logs in real-time:"
echo "   tmux attach -t $SESSION_NAME"
echo ""
echo "=========================================="
echo "Training will start automatically in the session!"
echo "Attach to see progress: tmux attach -t $SESSION_NAME"
echo "=========================================="

