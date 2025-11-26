# Quick Guide: Thinking Token Analysis

## TL;DR

```bash
cd /root/verl
bash scripts/quick_eos_analysis.sh
```

This will analyze the `</think>` token probability in DeepSeek-R1-Distill-Qwen-7B.

## What This Does

Monitors how often the model wants to emit the "end of thinking" token (`</think>`) at each position during generation. This helps understand:

- **If probability decreases during training** → Model is learning to think longer
- **If probability increases during training** → Model is learning to think more concisely

## Common Use Cases

### 1. Check Thinking Token Exists

Before running analysis, verify the token exists:

```bash
python scripts/check_thinking_token.py
```

Output should show:
```
✓ Single token found!
Token ID: 151669
Decoded: '</think>'
```

### 2. Quick Analysis (Default Settings)

Analyze 50 samples with DeepSeek-R1-Distill-Qwen-7B:

```bash
bash scripts/quick_eos_analysis.sh
```

Results saved to: `./thinking_analysis_<timestamp>/`

### 3. Analyze More Samples

```bash
bash scripts/quick_eos_analysis.sh --samples 100 --max-tokens 1024
```

### 4. Use Different Model

```bash
bash scripts/quick_eos_analysis.sh --model deepseek-ai/DeepSeek-R1-Distill-Qwen-14B
```

### 5. Monitor EOS Token Instead

```bash
bash scripts/quick_eos_analysis.sh --eos
```

### 6. Use Custom Data

```bash
bash scripts/quick_eos_analysis.sh --data /path/to/your/data.parquet
```

## Understanding Results

After running, check these visualizations in the output directory:

1. **`eos_prob_by_position.png`**
   - Shows token probability at each sequence position
   - Lower = model less likely to emit token there

2. **`eos_prob_heatmap.png`**
   - Overview of probability patterns
   - Useful for comparing multiple training steps

3. **`eos_prob_trend.png`**
   - How probability changes over training
   - Downward trend = longer thinking

4. **`response_length_trend.png`**
   - Estimated thinking length over training

## Files Generated

```
thinking_analysis_<timestamp>/
├── metadata.json              # Token ID and config
├── token_stats.json          # Probability statistics
├── generated_responses.csv   # All generated text
└── *.png                     # 4 visualization plots
```

## Quick Interpretation

### Terminal Output

```
</think> token probability at position 0:
  Step 0: 0.023456

Position where </think> prob < 0.1:
  Step 0: position 45
```

This means:
- At position 0, there's only 2.3% chance of ending thinking immediately
- Probability stays above 10% until around position 45
- Model typically thinks for ~45 tokens before ending

### Trend Interpretation

**Decreasing Probability = Longer Thinking:**
```
⚠️  </think> token probability is DECREASING during training!
    This explains why thinking is getting LONGER.
```

**Increasing Probability = Shorter Thinking:**
```
✓  </think> token probability is INCREASING during training.
    Thinking is getting SHORTER.
```

## Troubleshooting

### "Token not found" Error

The thinking token might have a different format. Check model documentation:

```bash
python scripts/check_thinking_token.py YOUR_MODEL_PATH
```

### Out of Memory

Reduce samples or GPU usage:

```bash
bash scripts/quick_eos_analysis.sh --samples 20
```

### Data File Error

Ensure your data file:
- Exists: `ls -lh /root/data/gsm8k/test.parquet`
- Has a prompt column: `prompt`, `question`, `input`, `text`, or `data_source`

## Advanced: Python API

For programmatic use:

```python
from verl.utils.eos_monitor import EOSMonitorConfig, EOSProbabilityMonitor

# Configure monitor
config = EOSMonitorConfig(
    enable=True,
    save_dir="./my_analysis",
    target_token_str="</think>",
)

# Create monitor
monitor = EOSProbabilityMonitor(config=config, tokenizer=tokenizer)

# During generation
outputs = llm.generate(prompts, sampling_params)
monitor.record_batch(outputs, step=0)

# Save results
monitor.save()
monitor.print_summary()
```

## Full Documentation

For comprehensive guide, see: `/root/verl/docs/THINKING_TOKEN_ANALYSIS.md`

## Quick Links

- Test token: `python scripts/check_thinking_token.py`
- Quick analysis: `bash scripts/quick_eos_analysis.sh`
- Full help: `bash scripts/quick_eos_analysis.sh --help`
- Python help: `python scripts/analyze_eos_probabilities.py --help`

## Examples

```bash
# Basic usage
bash scripts/quick_eos_analysis.sh

# More samples, longer generation
bash scripts/quick_eos_analysis.sh --samples 100 --max-tokens 1024

# Different model
bash scripts/quick_eos_analysis.sh --model deepseek-ai/DeepSeek-R1-Distill-Qwen-14B

# Monitor EOS instead
bash scripts/quick_eos_analysis.sh --eos

# Custom everything
bash scripts/quick_eos_analysis.sh \
    --model YOUR_MODEL \
    --data YOUR_DATA.parquet \
    --target-token "</think>" \
    --samples 50 \
    --max-tokens 512 \
    --output ./my_results
```

## Cache Info

Models and data are automatically cached to `/root/autodl-tmp/` to save system disk space.

To check cache:
```bash
du -sh /root/autodl-tmp/.cache/*
```

## Support

For issues:
1. Check token exists: `python scripts/check_thinking_token.py`
2. Try smaller samples: `--samples 5 --max-tokens 128`
3. Check GPU memory: `nvidia-smi`
4. Review logs in terminal output

---

**Happy Analyzing! 🔍**

