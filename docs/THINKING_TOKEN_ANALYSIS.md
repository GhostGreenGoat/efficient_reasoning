# Thinking Token Probability Analysis Guide

## Overview

This guide explains how to use VERL's token probability monitoring tools to analyze the "end of thinking" token (`</think>`) in DeepSeek-R1 models. These tools help understand why chain-of-thought responses grow longer during RL training.

## Quick Start

### Monitor End-of-Thinking Token for DeepSeek-R1

The simplest way to analyze thinking token probabilities is using the quick analysis script:

```bash
cd /root/verl
bash scripts/quick_eos_analysis.sh
```

By default, this will:
- Use **DeepSeek-R1-Distill-Qwen-7B** model
- Monitor the **`</think>`** token (end of thinking)
- Analyze 50 samples from GSM8K dataset
- Generate visualizations and statistics

### Custom Options

```bash
# Use a different model
bash scripts/quick_eos_analysis.sh --model deepseek-ai/DeepSeek-R1-Distill-Qwen-14B

# Use different data
bash scripts/quick_eos_analysis.sh --data /path/to/your/data.parquet

# Monitor EOS token instead of thinking token
bash scripts/quick_eos_analysis.sh --eos

# Analyze more samples with longer generation
bash scripts/quick_eos_analysis.sh --samples 100 --max-tokens 1024

# Custom thinking token
bash scripts/quick_eos_analysis.sh --target-token "<|endofthinking|>"
```

## Advanced Usage

### Python Script

For more control, use the Python script directly:

```bash
# Monitor end-of-thinking token
python scripts/analyze_eos_probabilities.py \
    --model_path deepseek-ai/DeepSeek-R1-Distill-Qwen-7B \
    --data_file /root/data/gsm8k/test.parquet \
    --target_token "</think>" \
    --output_dir ./thinking_analysis \
    --num_samples 100 \
    --max_tokens 512

# Monitor EOS token (default)
python scripts/analyze_eos_probabilities.py \
    --model_path Qwen/Qwen2.5-1.5B-Instruct \
    --data_file /root/data/gsm8k/test.parquet \
    --output_dir ./eos_analysis \
    --num_samples 100
```

### Using Custom Prompts

Instead of loading from a data file, you can provide prompts directly:

```bash
python scripts/analyze_eos_probabilities.py \
    --model_path deepseek-ai/DeepSeek-R1-Distill-Qwen-7B \
    --prompts "Solve: 2+2=" "What is the capital of France?" "Explain quantum computing" \
    --target_token "</think>" \
    --output_dir ./custom_analysis
```

## Understanding the Results

After running the analysis, you'll find these files in the output directory:

### Visualizations

1. **`eos_prob_by_position.png`**: Shows how token probability changes with sequence position
   - X-axis: Position in the generated sequence
   - Y-axis: Probability of the target token
   - Lower probability = model is less likely to emit the token at that position

2. **`eos_prob_heatmap.png`**: Heatmap showing probability across positions and training steps
   - Useful for comparing multiple training checkpoints
   - Darker colors = higher probability

3. **`eos_prob_trend.png`**: How probability at specific positions changes over training
   - Tracks positions 0, 10, 20, 50, 100
   - Shows if model is learning to delay token emission

4. **`response_length_trend.png`**: Estimated response length over training
   - Higher values = longer responses/thinking

### Data Files

1. **`metadata.json`**: Configuration and target token information
   ```json
   {
     "target_token_id": 151669,
     "target_token_str": "</think>",
     "total_samples_recorded": 100
   }
   ```

2. **`token_stats.json`**: Statistics for each position
   ```json
   {
     "0": [
       {
         "position": 0,
         "mean_prob": 0.0234,
         "std_prob": 0.0156,
         "min_prob": 0.0012,
         "max_prob": 0.0891
       }
     ]
   }
   ```

3. **`generated_responses.csv`**: All generated text samples

## Interpreting Results

### For Thinking Tokens (`</think>`)

**If probability DECREASES during training:**
- ⚠️ Model is learning to think longer
- Thinking blocks are growing
- This might be desired (more reasoning) or problematic (excessive verbosity)

**If probability INCREASES during training:**
- ✓ Model is learning to think more concisely
- Thinking blocks are getting shorter
- More efficient reasoning

### Example Analysis Output

```
Token Probability Analysis (</think>)
================================================================================

Target token: '</think>' (ID: 151669)
Dataset: 1 training steps
Total samples: 100

</think> token probability at position 0:
  Step 0: 0.023456
  
Position where </think> prob < 0.1:
  Step 0: position 45

This indicates the model typically emits </think> around position 45.
```

## Integration with Training

### Online Monitoring During Training

To monitor during actual RL training, integrate the monitor into your rollout:

```python
from verl.utils.eos_monitor import EOSMonitorConfig, EOSProbabilityMonitor

# In your rollout code
monitor_config = EOSMonitorConfig(
    enable=True,
    save_dir="./training_monitor",
    save_frequency=10,  # Save every 10 batches
    target_token_str="</think>",  # Monitor thinking token
)

monitor = EOSProbabilityMonitor(
    config=monitor_config,
    tokenizer=tokenizer,
)

# During generation
outputs = vllm_engine.generate(prompts, sampling_params)
monitor.record_batch(outputs, step=global_step)

# Periodic save
if step % 100 == 0:
    monitor.save()
    monitor.print_summary()
```

## Cache Environment

The scripts automatically use the cache environment setup. Models and datasets are cached in `/root/autodl-tmp/` to save space on the system disk.

To check cache settings:
```bash
source /root/verl/scripts/setup_cache_env.sh
```

This sets:
- `MODELSCOPE_CACHE`: `/root/autodl-tmp/.cache/modelscope`
- `HF_HOME`: `/root/autodl-tmp/.cache/huggingface`
- `TRANSFORMERS_CACHE`: `/root/autodl-tmp/.cache/huggingface/transformers`

## Troubleshooting

### Token Not Found Error

If you get an error like "Could not find token ID for '</think>'":

1. **Verify the token exists**: Check the tokenizer vocabulary
   ```python
   from transformers import AutoTokenizer
   tokenizer = AutoTokenizer.from_pretrained("deepseek-ai/DeepSeek-R1-Distill-Qwen-7B")
   token_ids = tokenizer.encode("</think>", add_special_tokens=False)
   print(f"Token IDs: {token_ids}")
   ```

2. **Try different token format**: Some models use `<|endofthinking|>` or other formats

3. **Check model documentation**: Refer to the model card for special token definitions

### Out of Memory

If you run out of GPU memory:

```bash
# Reduce GPU memory utilization
bash scripts/quick_eos_analysis.sh --samples 20

# Or in Python:
python scripts/analyze_eos_probabilities.py \
    --model_path MODEL \
    --data_file DATA \
    --gpu_memory_utilization 0.3 \
    --num_samples 20
```

### Data File Not Found

Ensure your data file exists and is in parquet format:

```bash
ls -lh /root/data/gsm8k/test.parquet
```

The data file should have a column with prompts. The script will try common column names:
- `prompt`
- `question`
- `input`
- `text`
- `data_source`

## Related Documentation

- [EOS Monitoring Guide](./EOS_MONITORING_GUIDE.md) - Original EOS token monitoring
- [Quick Start](../QUICK_START_EOS_MONITORING.md) - General EOS monitoring quick start
- [Agent Loop Documentation](./advance/agent_loop.rst) - For integrating with agent workflows

## Citation

If you use these tools in your research, please cite:

```bibtex
@software{verl_token_monitoring,
  title = {VERL Token Probability Monitoring Tools},
  author = {VERL Team},
  year = {2025},
  url = {https://github.com/volcengine/verl}
}
```

