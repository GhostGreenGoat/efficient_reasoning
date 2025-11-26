# Modifications Summary: Thinking Token Monitoring for DeepSeek-R1

## Overview

Modified the EOS token monitoring system to support monitoring arbitrary tokens, specifically the "end of thinking" token (`</think>`) for DeepSeek-R1 models.

## Modified Files

### 1. `/root/verl/verl/utils/eos_monitor.py`

**Changes:**
- Renamed `EOSProbStats` to `TokenProbStats` (kept alias for backward compatibility)
- Added `target_token_str` and `target_token_id` fields to `EOSMonitorConfig`
- Modified `EOSProbabilityMonitor.__init__()` to support:
  - Custom token monitoring via `target_token_str` parameter
  - Automatic token ID lookup from tokenizer
  - Fallback to EOS token if no custom token specified
- Updated all methods to use `target_token_id` instead of hardcoded `eos_token_id`
- Updated log messages to use "Token Monitor" and display target token name
- Modified `save()` to write both `token_stats.json` and `eos_stats.json` (compatibility)

**Key Features:**
```python
# Monitor custom token
config = EOSMonitorConfig(
    enable=True,
    target_token_str="</think>",  # Monitor thinking token
)
monitor = EOSProbabilityMonitor(config=config, tokenizer=tokenizer)

# Monitor EOS token (default)
monitor = EOSProbabilityMonitor(config=config, tokenizer=tokenizer)
```

### 2. `/root/verl/scripts/analyze_eos_probabilities.py`

**Changes:**
- Updated docstring to mention thinking token monitoring
- Added `--target_token` argument to specify custom token
- Modified `generate_with_eos_monitoring_vllm()`:
  - Added `target_token` parameter
  - Passes `target_token_str` to monitor config
- Modified `generate_with_eos_monitoring_hf()`:
  - Added `target_token` parameter  
  - Uses `monitor.target_token_id` instead of hardcoded EOS
- Updated usage examples in help text

**Usage:**
```bash
# Monitor thinking token
python analyze_eos_probabilities.py \
    --model_path deepseek-ai/DeepSeek-R1-Distill-Qwen-7B \
    --data_file data.parquet \
    --target_token "</think>"

# Monitor EOS token (default)
python analyze_eos_probabilities.py \
    --model_path Qwen/Qwen2.5-1.5B-Instruct \
    --data_file data.parquet
```

### 3. `/root/verl/scripts/quick_eos_analysis.sh`

**Changes:**
- Changed default model to `DeepSeek-R1-Distill-Qwen-7B`
- Changed default output directory to `./thinking_analysis_<timestamp>`
- Added `TARGET_TOKEN="</think>"` as default parameter
- Added `--target-token TOKEN` argument for custom token
- Added `--eos` flag to monitor EOS token instead
- Updated max tokens default from 256 to 512 (for longer thinking)
- Modified command building to conditionally add `--target_token`
- Updated help text and output messages

**Usage:**
```bash
# Monitor thinking token (default)
bash quick_eos_analysis.sh

# Monitor EOS token
bash quick_eos_analysis.sh --eos

# Custom token
bash quick_eos_analysis.sh --target-token "<|endofthinking|>"
```

### 4. `/root/verl/verl/utils/eos_visualizer.py`

**Changes:**
- Updated docstring to mention token probabilities (not just EOS)
- Modified `__init__()` to:
  - Load `token_stats.json` first, fallback to `eos_stats.json`
  - Extract `target_token_str` and `target_token_id` from metadata
  - Display target token info in logs
- Updated all plot titles and labels to use `self.target_token_str` dynamically:
  - `plot_eos_prob_by_position()`: Title shows target token name
  - `plot_eos_prob_heatmap()`: Title and colorbar label use target token
  - `plot_eos_prob_trend_at_positions()`: Title uses target token
  - `plot_average_response_length()`: Title uses target token
- Modified `print_analysis()`:
  - Show target token info in header
  - Use target token name in all messages
  - Contextual interpretation for `</think>` and `EOS` tokens

**Key Features:**
- Automatically detects monitored token from metadata
- All visualizations dynamically labeled
- Provides context-specific interpretation

### 5. `/root/verl/scripts/setup_cache_env.sh`

**No changes required** - Already correctly sets cache environment variables:
- `MODELSCOPE_CACHE=/root/autodl-tmp/.cache/modelscope`
- `HF_HOME=/root/autodl-tmp/.cache/huggingface`
- `TRANSFORMERS_CACHE=/root/autodl-tmp/.cache/huggingface/transformers`
- `HF_DATASETS_CACHE=/root/autodl-tmp/.cache/huggingface/datasets`

These are properly sourced by `quick_eos_analysis.sh`.

## New Files

### 6. `/root/verl/docs/THINKING_TOKEN_ANALYSIS.md`

Complete documentation for thinking token analysis including:
- Quick start guide
- Advanced usage examples
- Result interpretation
- Integration with training
- Troubleshooting

### 7. `/root/verl/scripts/check_thinking_token.py`

Utility script to verify token existence in tokenizer:
```bash
python scripts/check_thinking_token.py deepseek-ai/DeepSeek-R1-Distill-Qwen-7B
```

Checks if thinking tokens (`<think>`, `</think>`) exist and displays their IDs.

## Backward Compatibility

All changes maintain backward compatibility:
- `EOSProbStats` is aliased to `TokenProbStats`
- Default behavior monitors EOS token if no custom token specified
- Both `token_stats.json` and `eos_stats.json` are saved
- Existing code using EOS monitoring continues to work unchanged

## Testing Recommendations

1. **Verify token existence:**
   ```bash
   python scripts/check_thinking_token.py
   ```

2. **Test with small sample:**
   ```bash
   bash scripts/quick_eos_analysis.sh --samples 5 --max-tokens 128
   ```

3. **Check output files:**
   ```bash
   ls -lh thinking_analysis_*/
   cat thinking_analysis_*/metadata.json
   ```

4. **Verify token ID in metadata:**
   ```json
   {
     "target_token_id": 151669,
     "target_token_str": "</think>"
   }
   ```

## Expected Output Structure

```
thinking_analysis_20250106_123456/
├── metadata.json                 # Config and token info
├── token_stats.json             # Statistics by position
├── eos_stats.json               # Backward compatibility copy
├── token_raw_probs.json         # Raw probabilities (if enabled)
├── eos_raw_probs.json           # Backward compatibility copy
├── generated_responses.csv       # Generated text samples
├── eos_prob_by_position.png     # Probability vs position
├── eos_prob_heatmap.png         # Heatmap visualization
├── eos_prob_trend.png           # Trends over training
└── response_length_trend.png    # Length estimation
```

## Usage Example

```bash
# Quick analysis of DeepSeek-R1 thinking token
cd /root/verl
source scripts/setup_cache_env.sh
bash scripts/quick_eos_analysis.sh

# View results
cd thinking_analysis_*/
cat metadata.json
python -m http.server 8000  # View PNGs in browser
```

## Implementation Notes

1. **Token Lookup**: The system tries multiple methods to find token ID:
   - Direct encoding: `tokenizer.encode(token_str)`
   - Token-to-ID conversion: `tokenizer.convert_tokens_to_ids(token_str)`
   - Falls back to EOS if both fail

2. **Multi-token Handling**: If token_str encodes to multiple tokens, an error is raised

3. **Cache Strategy**: All models and data cached to `/root/autodl-tmp/` to save space

4. **GPU Memory**: Default utilization is 40% to allow concurrent processes

## Future Enhancements

Potential improvements:
- Support monitoring multiple tokens simultaneously
- Add token co-occurrence analysis (e.g., `<think>` vs `</think>`)
- Integration with training hooks for automatic monitoring
- Support for token sequences (not just single tokens)
- Web dashboard for real-time monitoring

## Questions to Test

After modifications, verify:
- ✓ Can load DeepSeek-R1-Distill-Qwen-7B model
- ✓ Can find `</think>` token in tokenizer
- ✓ Can extract token probabilities from vLLM outputs
- ✓ Can generate visualizations with correct labels
- ✓ Can interpret results (probability trends)
- ✓ Cache directories are used correctly

## Contact

For issues or questions about these modifications, refer to:
- Documentation: `/root/verl/docs/THINKING_TOKEN_ANALYSIS.md`
- Test script: `/root/verl/scripts/check_thinking_token.py`
- Original EOS guide: `/root/verl/docs/EOS_MONITORING_GUIDE.md`

