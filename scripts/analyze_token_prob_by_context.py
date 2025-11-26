#!/usr/bin/env python3
"""
Analyze the tokens/words that appear before positions where target token (e.g., </think>)
has high vs low probability.

This script reads the raw probability data and generated responses to understand
what context leads to high probability of the target token.
"""

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd
from transformers import AutoTokenizer


def load_analysis_data(results_dir: Path) -> Tuple[Dict, pd.DataFrame, Dict]:
    """
    Load all necessary data files.
    
    Returns:
        (raw_probs, responses_df, metadata)
    """
    # Load raw probabilities
    raw_probs_file = results_dir / 'token_raw_probs.json'
    if not raw_probs_file.exists():
        raw_probs_file = results_dir / 'eos_raw_probs.json'
    
    print(f"Loading probabilities from {raw_probs_file.name}...")
    with open(raw_probs_file, 'r') as f:
        raw_probs = json.load(f)
    
    # Load responses
    csv_file = results_dir / 'generated_responses.csv'
    print(f"Loading responses from {csv_file.name}...")
    responses_df = pd.read_csv(csv_file)
    
    # Load metadata
    metadata_file = results_dir / 'metadata.json'
    with open(metadata_file, 'r') as f:
        metadata = json.load(f)
    
    return raw_probs, responses_df, metadata


def analyze_prob_by_context(
    raw_probs: Dict,
    responses_df: pd.DataFrame,
    tokenizer,
    high_prob_threshold: float = 0.7,
    low_prob_threshold: float = 0.3,
    target_token_str: str = "</think>",
    context_length: int = 1
) -> Dict:
    """
    Analyze what tokens appear before positions with high vs low target token probability.
    
    Args:
        raw_probs: Raw probability data
        responses_df: DataFrame with generated responses
        tokenizer: Tokenizer for the model
        high_prob_threshold: Threshold for "high probability" positions
        low_prob_threshold: Upper threshold for "low probability" positions
        target_token_str: The target token being analyzed
        context_length: Number of tokens to extract before the position (default: 1)
    
    Returns:
        Dictionary with analysis results
    """
    results = {
        'high_prob_positions': [],  # List of (sample_idx, position, prob, prev_token)
        'low_prob_positions': [],   # List of (sample_idx, position, prob, prev_token)
        'high_prob_tokens': Counter(),
        'low_prob_tokens': Counter(),
        'high_prob_words': Counter(),  # Decoded words
        'low_prob_words': Counter(),
        'stats': {
            'total_positions': 0,
            'high_prob_count': 0,
            'low_prob_count': 0,
        }
    }
    
    # Get step data (assume step 0)
    step_data = raw_probs.get('0', {})
    
    print(f"\nAnalyzing {len(step_data)} samples...")
    print(f"Context length: {context_length} token(s)")
    print(f"High probability threshold: > {high_prob_threshold}")
    print(f"Low probability threshold: < {low_prob_threshold}")
    print()
    
    for sample_idx_str, probs_list in step_data.items():
        sample_idx = int(sample_idx_str)
        
        if sample_idx >= len(responses_df):
            continue
        
        # Get the generated text
        generated_text = responses_df.iloc[sample_idx]['generated_text']
        
        # Tokenize the text
        try:
            tokens = tokenizer.encode(generated_text, add_special_tokens=False)
            tokens_decoded = [tokenizer.decode([t]) for t in tokens]
        except Exception as e:
            print(f"Warning: Failed to tokenize sample {sample_idx}: {e}")
            continue
        
        # Analyze each position
        for position, prob in enumerate(probs_list):
            results['stats']['total_positions'] += 1
            
            # Skip if not enough context
            if position < context_length:
                continue
            
            # Check if position is valid
            if position >= len(tokens):
                continue
            
            # Extract k previous tokens
            start_pos = position - context_length
            prev_token_ids = tokens[start_pos:position]
            prev_token_strs = tokens_decoded[start_pos:position]
            
            # Create a key for the context (tuple of tokens or single token)
            if context_length == 1:
                context_key = prev_token_strs[0]
                prev_token_id = prev_token_ids[0]
            else:
                context_key = tuple(prev_token_strs)
                prev_token_id = tuple(prev_token_ids)
            
            current_token_str = tokens_decoded[position] if position < len(tokens_decoded) else "N/A"
            
            # High probability positions
            if prob > high_prob_threshold:
                results['stats']['high_prob_count'] += 1
                results['high_prob_positions'].append({
                    'sample_idx': sample_idx,
                    'position': position,
                    'prob': prob,
                    'prev_token_id': prev_token_id,
                    'prev_token_str': context_key,
                    'current_token_str': current_token_str,
                })
                results['high_prob_tokens'][prev_token_id] += 1
                results['high_prob_words'][context_key] += 1
            
            # Low probability positions (but not zero)
            elif prob > 0 and prob < low_prob_threshold:
                results['stats']['low_prob_count'] += 1
                results['low_prob_positions'].append({
                    'sample_idx': sample_idx,
                    'position': position,
                    'prob': prob,
                    'prev_token_id': prev_token_id,
                    'prev_token_str': context_key,
                    'current_token_str': current_token_str,
                })
                results['low_prob_tokens'][prev_token_id] += 1
                results['low_prob_words'][context_key] += 1
    
    return results


def print_analysis(results: Dict, target_token_str: str, top_n: int = 30):
    """Print the analysis results."""
    
    print("=" * 80)
    print(f"Token Probability Context Analysis: '{target_token_str}'")
    print("=" * 80)
    print()
    
    stats = results['stats']
    print(f"Total positions analyzed: {stats['total_positions']:,}")
    print(f"  - High probability positions (>{results.get('high_threshold', 0.7)}): {stats['high_prob_count']:,}")
    print(f"  - Low probability positions (<{results.get('low_threshold', 0.3)}): {stats['low_prob_count']:,}")
    print()
    
    # High probability analysis
    if stats['high_prob_count'] > 0:
        print("=" * 80)
        print(f"TOP {top_n} TOKENS BEFORE HIGH PROBABILITY POSITIONS")
        print("=" * 80)
        print(f"{'Rank':<6} {'Token':<40} {'Count':<10} {'Percentage'}")
        print("-" * 80)
        
        for rank, (token, count) in enumerate(results['high_prob_words'].most_common(top_n), 1):
            percentage = count / stats['high_prob_count'] * 100
            # Escape special characters for display
            if isinstance(token, tuple):
                token_display = ' '.join(repr(t)[1:-1] for t in token)
            else:
                token_display = repr(token)[1:-1]  # Remove quotes from repr
            print(f"{rank:<6} {token_display:<40} {count:<10} {percentage:6.2f}%")
        
        print()
        print("Sample high probability positions:")
        print("-" * 80)
        for i, pos_info in enumerate(results['high_prob_positions'][:5], 1):
            if isinstance(pos_info['prev_token_str'], tuple):
                prev_token = ' '.join(repr(t)[1:-1] for t in pos_info['prev_token_str'])
            else:
                prev_token = repr(pos_info['prev_token_str'])[1:-1]
            curr_token = repr(pos_info['current_token_str'])[1:-1]
            print(f"{i}. Sample {pos_info['sample_idx']}, Position {pos_info['position']}")
            print(f"   Probability: {pos_info['prob']:.4f}")
            print(f"   Previous token(s): '{prev_token}'")
            print(f"   Current token: '{curr_token}'")
            print()
    
    # Low probability analysis
    if stats['low_prob_count'] > 0:
        print("=" * 80)
        print(f"TOP {top_n} TOKENS BEFORE LOW PROBABILITY POSITIONS")
        print("=" * 80)
        print(f"{'Rank':<6} {'Token':<40} {'Count':<10} {'Percentage'}")
        print("-" * 80)
        
        for rank, (token, count) in enumerate(results['low_prob_words'].most_common(top_n), 1):
            percentage = count / stats['low_prob_count'] * 100
            if isinstance(token, tuple):
                token_display = ' '.join(repr(t)[1:-1] for t in token)
            else:
                token_display = repr(token)[1:-1]
            print(f"{rank:<6} {token_display:<40} {count:<10} {percentage:6.2f}%")
        
        print()
        print("Sample low probability positions:")
        print("-" * 80)
        for i, pos_info in enumerate(results['low_prob_positions'][:5], 1):
            if isinstance(pos_info['prev_token_str'], tuple):
                prev_token = ' '.join(repr(t)[1:-1] for t in pos_info['prev_token_str'])
            else:
                prev_token = repr(pos_info['prev_token_str'])[1:-1]
            curr_token = repr(pos_info['current_token_str'])[1:-1]
            print(f"{i}. Sample {pos_info['sample_idx']}, Position {pos_info['position']}")
            print(f"   Probability: {pos_info['prob']:.4f}")
            print(f"   Previous token(s): '{prev_token}'")
            print(f"   Current token: '{curr_token}'")
            print()
    
    # Comparison
    print("=" * 80)
    print("KEY DIFFERENCES")
    print("=" * 80)
    
    # Find tokens that are much more common in high prob positions
    high_words = results['high_prob_words']
    low_words = results['low_prob_words']
    
    high_total = stats['high_prob_count'] or 1
    low_total = stats['low_prob_count'] or 1
    
    distinctive_high = []
    for word, count in high_words.most_common(50):
        high_freq = count / high_total
        low_freq = low_words.get(word, 0) / low_total
        if high_freq > 0.01:  # At least 1%
            ratio = high_freq / (low_freq + 0.0001)  # Avoid division by zero
            if ratio > 2:  # At least 2x more common in high prob
                distinctive_high.append((word, high_freq, low_freq, ratio))
    
    if distinctive_high:
        print("\nTokens MORE common before HIGH probability positions:")
        print(f"{'Token':<30} {'High %':<12} {'Low %':<12} {'Ratio'}")
        print("-" * 80)
        for word, high_freq, low_freq, ratio in sorted(distinctive_high, key=lambda x: x[3], reverse=True)[:15]:
            if isinstance(word, tuple):
                token_display = (' '.join(repr(t)[1:-1] for t in word))[:28]
            else:
                token_display = repr(word)[1:-1][:28]
            print(f"{token_display:<30} {high_freq*100:>10.2f}% {low_freq*100:>10.2f}% {ratio:>10.1f}x")
    
    print("\n" + "=" * 80)


def save_results(results: Dict, output_file: str):
    """Save analysis results to JSON."""
    
    # Convert tuple keys to string representations for JSON serialization
    def serialize_tokens(counter):
        result = {}
        for key, value in counter.most_common(100):
            if isinstance(key, tuple):
                # Join tuple elements for JSON key
                str_key = ' '.join(str(t) for t in key)
            else:
                str_key = str(key)
            result[str_key] = value
        return result
    
    # Prepare output (convert Counters to dicts)
    output = {
        'stats': results['stats'],
        'high_prob_tokens': serialize_tokens(results['high_prob_words']),
        'low_prob_tokens': serialize_tokens(results['low_prob_words']),
        'high_prob_examples': results['high_prob_positions'][:20],
        'low_prob_examples': results['low_prob_positions'][:20],
    }
    
    # Convert tuple values in examples to lists for JSON serialization
    for example in output['high_prob_examples'] + output['low_prob_examples']:
        if isinstance(example.get('prev_token_id'), tuple):
            example['prev_token_id'] = list(example['prev_token_id'])
        if isinstance(example.get('prev_token_str'), tuple):
            example['prev_token_str'] = ' '.join(example['prev_token_str'])
    
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    
    print(f"\nDetailed results saved to: {output_file}")


def main():
    parser = argparse.ArgumentParser(
        description="Analyze tokens before high/low probability positions"
    )
    parser.add_argument(
        'results_dir',
        type=str,
        help='Directory containing analysis results'
    )
    parser.add_argument(
        '--model-path',
        type=str,
        required=True,
        help='Path to the model (for tokenizer)'
    )
    parser.add_argument(
        '--high-threshold',
        type=float,
        default=0.7,
        help='High probability threshold (default: 0.7)'
    )
    parser.add_argument(
        '--low-threshold',
        type=float,
        default=0.3,
        help='Low probability threshold (default: 0.3)'
    )
    parser.add_argument(
        '--top-n',
        type=int,
        default=30,
        help='Number of top tokens to display (default: 30)'
    )
    parser.add_argument(
        '--context-length',
        type=int,
        default=1,
        help='Number of tokens to extract before the target position (default: 1)'
    )
    parser.add_argument(
        '--output',
        type=str,
        help='Output JSON file (default: <results_dir>/prob_context_analysis.json)'
    )
    
    args = parser.parse_args()
    
    results_dir = Path(args.results_dir)
    
    # Load data
    try:
        raw_probs, responses_df, metadata = load_analysis_data(results_dir)
    except Exception as e:
        print(f"Error loading data: {e}")
        return 1
    
    target_token_str = metadata.get('target_token_str', '</think>')
    print(f"Target token: '{target_token_str}'")
    print(f"Model path: {args.model_path}")
    
    # Load tokenizer
    print(f"\nLoading tokenizer from {args.model_path}...")
    try:
        tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    except Exception as e:
        print(f"Error loading tokenizer: {e}")
        return 1
    
    # Analyze
    results = analyze_prob_by_context(
        raw_probs,
        responses_df,
        tokenizer,
        high_prob_threshold=args.high_threshold,
        low_prob_threshold=args.low_threshold,
        target_token_str=target_token_str,
        context_length=args.context_length
    )
    
    # Store thresholds in results for display
    results['high_threshold'] = args.high_threshold
    results['low_threshold'] = args.low_threshold
    
    # Print analysis
    print_analysis(results, target_token_str, args.top_n)
    
    # Save results
    output_file = args.output or str(results_dir / 'prob_context_analysis.json')
    save_results(results, output_file)
    
    return 0


if __name__ == '__main__':
    sys.exit(main())

