#!/usr/bin/env python3
"""
Analyze Token Probabilities from VERL Training

This script analyzes specific token probabilities (EOS, thinking tokens, etc.) from model 
generations to understand why chain-of-thought responses grow longer during RL training.

Supported modes:
1. EOS token monitoring (default)
2. End-of-thinking token monitoring (</think> for DeepSeek-R1 models)
3. Custom token monitoring

Usage:
    # Monitor EOS token (default)
    python analyze_eos_probabilities.py \
        --model_path Qwen/Qwen2.5-1.5B-Instruct \
        --data_file /root/data/gsm8k/test.parquet \
        --output_dir ./eos_analysis \
        --num_samples 100

    # Monitor end-of-thinking token for DeepSeek-R1
    python analyze_eos_probabilities.py \
        --model_path deepseek-ai/DeepSeek-R1-Distill-Qwen-7B \
        --data_file /root/data/gsm8k/test.parquet \
        --output_dir ./thinking_analysis \
        --target_token "</think>" \
        --num_samples 100

    # With custom prompts
    python analyze_eos_probabilities.py \
        --model_path deepseek-ai/DeepSeek-R1-Distill-Qwen-7B \
        --prompts "Solve: 2+2=" "What is 5*6?" \
        --target_token "</think>" \
        --output_dir ./thinking_analysis

Author: VERL Team
"""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer
from vllm import LLM, SamplingParams

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from verl.utils.eos_monitor import EOSMonitorConfig, EOSProbabilityMonitor
from verl.utils.eos_visualizer import EOSVisualizer


def load_prompts_from_parquet(
    data_file: str,
    num_samples: int = 100,
    prompt_column: str = "prompt",
) -> List[str]:
    """Load prompts from a parquet file."""
    df = pd.read_parquet(data_file)
    
    # Try to find the prompt column
    if prompt_column not in df.columns:
        # Try common column names
        for col in ['prompt', 'question', 'input', 'text', 'data_source']:
            if col in df.columns:
                prompt_column = col
                break
        else:
            raise ValueError(f"Could not find prompt column. Available columns: {df.columns.tolist()}")
    
    # Extract prompts - handle both string and list[dict] formats
    raw_prompts = df[prompt_column].tolist()[:num_samples]
    prompts = []
    
    for item in raw_prompts:
        if isinstance(item, str):
            prompts.append(item)
        elif hasattr(item, '__len__') and len(item) > 0 and not isinstance(item, str):
            # Handle list/array of message dicts (e.g., [{'role': 'user', 'content': '...'}])
            # Convert to list if it's a numpy array
            if hasattr(item, 'tolist'):
                item = item.tolist()
            if isinstance(item[0], dict) and 'content' in item[0]:
                prompts.append(item[0]['content'])
            else:
                prompts.append(str(item))
        else:
            prompts.append(str(item))
    
    print(f"Loaded {len(prompts)} prompts from {data_file}")
    print(f"First prompt preview: {prompts[0][:100]}...")
    
    return prompts


def generate_with_eos_monitoring_vllm(
    model_path: str,
    prompts: List[str],
    output_dir: str,
    max_tokens: int = 512,
    temperature: float = 1.0,
    top_p: float = 1.0,
    gpu_memory_utilization: float = 0.4,
    target_token: Optional[str] = None,
):
    """
    Generate responses using vLLM and monitor token probabilities.
    
    This is the recommended approach for token monitoring as vLLM provides
    efficient logprobs computation.
    
    Args:
        model_path: Path to model
        prompts: List of prompts to generate from
        output_dir: Directory to save results
        max_tokens: Max tokens to generate
        temperature: Sampling temperature
        top_p: Top-p sampling
        gpu_memory_utilization: GPU memory utilization
        target_token: Target token string (e.g., "</think>"), None for EOS token
    """
    print("\n" + "=" * 80)
    if target_token:
        print(f"Generating with vLLM and monitoring '{target_token}' token probabilities")
    else:
        print("Generating with vLLM and monitoring EOS token probabilities")
    print("=" * 80)
    
    # Initialize vLLM
    print(f"\nLoading model: {model_path}")
    llm = LLM(
        model=model_path,
        tensor_parallel_size=1,
        gpu_memory_utilization=gpu_memory_utilization,
        trust_remote_code=True,
        enforce_eager=True,
        max_model_len=4096,  # Reduce max sequence length to save memory
    )
    
    tokenizer = llm.get_tokenizer()
    
    # Create monitor config
    monitor_config = EOSMonitorConfig(
        enable=True,
        save_dir=output_dir,
        save_frequency=1,
        max_positions=max_tokens,
        compute_stats=True,
        save_raw_probs=True,
        sample_rate=1.0,
        target_token_str=target_token,
    )
    
    # Create monitor
    monitor = EOSProbabilityMonitor(
        config=monitor_config,
        tokenizer=tokenizer,
    )
    
    # Sampling parameters - enable logprobs for EOS monitoring
    sampling_params = SamplingParams(
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        logprobs=20,  # Get top-20 token probabilities (should include EOS)
    )
    
    print(f"\nGenerating {len(prompts)} responses...")
    print(f"Sampling params: temperature={temperature}, top_p={top_p}, max_tokens={max_tokens}")
    
    # Generate
    outputs = llm.generate(prompts, sampling_params, use_tqdm=True)
    
    # Monitor EOS probabilities
    print("\nRecording EOS probabilities...")
    monitor.record_batch(outputs, step=0)
    
    # Save results
    print("\nSaving results...")
    monitor.save()
    monitor.print_summary()
    
    # Save generated texts
    results = []
    for i, output in enumerate(outputs):
        prompt = prompts[i]
        generated_text = output.outputs[0].text
        response_length = len(output.outputs[0].token_ids)
        
        results.append({
            "prompt": prompt,
            "generated_text": generated_text,
            "response_length": response_length,
        })
    
    results_df = pd.DataFrame(results)
    results_path = Path(output_dir) / "generated_responses.csv"
    results_df.to_csv(results_path, index=False)
    print(f"Saved generated responses to {results_path}")
    
    return monitor


def generate_with_eos_monitoring_hf(
    model_path: str,
    prompts: List[str],
    output_dir: str,
    max_tokens: int = 512,
    temperature: float = 1.0,
    top_p: float = 1.0,
    target_token: Optional[str] = None,
):
    """
    Generate responses using Hugging Face Transformers and monitor token probabilities.
    
    This is slower than vLLM but provides more fine-grained control.
    
    Args:
        model_path: Path to model
        prompts: List of prompts to generate from
        output_dir: Directory to save results
        max_tokens: Max tokens to generate
        temperature: Sampling temperature
        top_p: Top-p sampling
        target_token: Target token string (e.g., "</think>"), None for EOS token
    """
    print("\n" + "=" * 80)
    if target_token:
        print(f"Generating with HF Transformers and monitoring '{target_token}' token probabilities")
    else:
        print("Generating with HF Transformers and monitoring EOS token probabilities")
    print("=" * 80)
    
    # Load model and tokenizer
    print(f"\nLoading model: {model_path}")
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    model.eval()
    
    # Create monitor config
    monitor_config = EOSMonitorConfig(
        enable=True,
        save_dir=output_dir,
        save_frequency=1,
        max_positions=max_tokens,
        compute_stats=True,
        save_raw_probs=True,
        target_token_str=target_token,
    )
    
    # Create monitor
    monitor = EOSProbabilityMonitor(
        config=monitor_config,
        tokenizer=tokenizer,
    )
    
    # Get target token ID
    target_token_id = monitor.target_token_id
    
    # Storage for token probabilities
    all_eos_probs = []
    results = []
    
    print(f"\nGenerating {len(prompts)} responses...")
    
    for i, prompt in enumerate(tqdm(prompts)):
        # Tokenize
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        prompt_length = inputs.input_ids.shape[1]
        
        # Generate with output_scores=True to get logits
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                do_sample=True,
                return_dict_in_generate=True,
                output_scores=True,
            )
        
        # Extract target token probabilities from scores
        # outputs.scores is a tuple of tensors, one per generated token
        # Each tensor has shape (batch_size, vocab_size)
        eos_probs_for_sample = []
        
        for step_scores in outputs.scores:
            # step_scores: (1, vocab_size)
            probs = torch.softmax(step_scores[0], dim=-1)
            token_prob = probs[target_token_id].item()
            eos_probs_for_sample.append(token_prob)
        
        all_eos_probs.append(eos_probs_for_sample)
        
        # Decode generated text
        generated_ids = outputs.sequences[0, prompt_length:]
        generated_text = tokenizer.decode(generated_ids, skip_special_tokens=True)
        
        results.append({
            "prompt": prompt,
            "generated_text": generated_text,
            "response_length": len(generated_ids),
        })
    
    # Since we're using HF, we need to manually create a structure similar to vLLM outputs
    # For simplicity, we'll directly store the EOS probabilities
    print("\nRecording EOS probabilities...")
    
    # Store in monitor's internal format
    for sample_idx, eos_probs in enumerate(all_eos_probs):
        monitor.eos_probs_by_step[0][sample_idx] = eos_probs
    
    # Compute statistics
    monitor.stats_by_step[0] = monitor._compute_stats(all_eos_probs)
    monitor.metadata["num_batches_recorded"] = 1
    monitor.metadata["total_samples_recorded"] = len(all_eos_probs)
    
    # Save results
    print("\nSaving results...")
    monitor.save()
    monitor.print_summary()
    
    # Save generated texts
    results_df = pd.DataFrame(results)
    results_path = Path(output_dir) / "generated_responses.csv"
    results_df.to_csv(results_path, index=False)
    print(f"Saved generated responses to {results_path}")
    
    return monitor


def main():
    parser = argparse.ArgumentParser(
        description="Analyze token probabilities (EOS, thinking tokens, etc.)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Monitor EOS token (default):
  python analyze_eos_probabilities.py --model_path Qwen/Qwen2.5-1.5B-Instruct --data_file data.parquet
  
  # Monitor end-of-thinking token for DeepSeek-R1:
  python analyze_eos_probabilities.py --model_path deepseek-ai/DeepSeek-R1-Distill-Qwen-7B \\
      --data_file data.parquet --target_token "</think>"
        """
    )
    
    # Model arguments
    parser.add_argument("--model_path", type=str, required=True,
                        help="Path to model (HuggingFace or ModelScope)")
    parser.add_argument("--use_modelscope", action="store_true",
                        help="Use ModelScope for model download")
    
    # Data arguments
    parser.add_argument("--data_file", type=str,
                        help="Path to parquet file with prompts")
    parser.add_argument("--prompts", nargs="+",
                        help="List of prompts to use (alternative to data_file)")
    parser.add_argument("--num_samples", type=int, default=100,
                        help="Number of samples to analyze")
    parser.add_argument("--prompt_column", type=str, default="prompt",
                        help="Column name for prompts in parquet file")
    
    # Token monitoring arguments
    parser.add_argument("--target_token", type=str, default=None,
                        help="Target token to monitor (e.g., '</think>' for DeepSeek-R1). "
                             "If not specified, monitors EOS token.")
    
    # Generation arguments
    parser.add_argument("--max_tokens", type=int, default=512,
                        help="Maximum number of tokens to generate")
    parser.add_argument("--temperature", type=float, default=1.0,
                        help="Sampling temperature")
    parser.add_argument("--top_p", type=float, default=1.0,
                        help="Top-p sampling parameter")
    parser.add_argument("--use_vllm", action="store_true", default=True,
                        help="Use vLLM for generation (default: True)")
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.4,
                        help="GPU memory utilization for vLLM")
    
    # Output arguments
    parser.add_argument("--output_dir", type=str, default="./token_analysis",
                        help="Directory to save results")
    parser.add_argument("--create_plots", action="store_true", default=True,
                        help="Create visualization plots")
    
    args = parser.parse_args()
    
    # Set ModelScope environment variable
    if args.use_modelscope:
        os.environ["VERL_USE_MODELSCOPE"] = "True"
    
    # Load prompts
    if args.prompts:
        prompts = args.prompts
    elif args.data_file:
        prompts = load_prompts_from_parquet(
            args.data_file,
            num_samples=args.num_samples,
            prompt_column=args.prompt_column,
        )
    else:
        raise ValueError("Must provide either --data_file or --prompts")
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Generate and monitor
    if args.use_vllm:
        monitor = generate_with_eos_monitoring_vllm(
            model_path=args.model_path,
            prompts=prompts,
            output_dir=args.output_dir,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            gpu_memory_utilization=args.gpu_memory_utilization,
            target_token=args.target_token,
        )
    else:
        monitor = generate_with_eos_monitoring_hf(
            model_path=args.model_path,
            prompts=prompts,
            output_dir=args.output_dir,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            target_token=args.target_token,
        )
    
    # Create visualizations
    if args.create_plots:
        print("\nCreating visualizations...")
        visualizer = EOSVisualizer(args.output_dir)
        visualizer.create_all_plots(max_position=args.max_tokens)
        visualizer.print_analysis()
    
    print("\n" + "=" * 80)
    print("Analysis complete!")
    print(f"Results saved to: {args.output_dir}")
    print("=" * 80)


if __name__ == "__main__":
    main()

