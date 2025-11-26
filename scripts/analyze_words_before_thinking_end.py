#!/usr/bin/env python3
"""
Analyze the words that appear before </think> token.

This script analyzes the generated responses and extracts statistics about
what words/tokens appear immediately before the </think> token.
"""

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import List, Dict, Tuple
import pandas as pd


def extract_word_before_token(text: str, target_token: str = "</think>") -> str | None:
    """
    Extract the word/token that appears immediately before the target token.
    
    Args:
        text: The generated text
        target_token: The token to search for (default: "</think>")
    
    Returns:
        The word before the target token, or None if not found
    """
    # Find the position of target token
    pos = text.find(target_token)
    if pos == -1:
        return None
    
    # Get the text before the target token
    text_before = text[:pos].rstrip()
    
    if not text_before:
        return None
    
    # Extract the last word (split by whitespace and punctuation)
    # Keep punctuation attached to words for better analysis
    words = re.findall(r'\S+', text_before)
    
    if not words:
        return None
    
    return words[-1]


def extract_context_before_token(
    text: str, 
    target_token: str = "</think>",
    n_words: int = 5
) -> str | None:
    """
    Extract N words before the target token for context.
    
    Args:
        text: The generated text
        target_token: The token to search for
        n_words: Number of words to extract
    
    Returns:
        Context string, or None if not found
    """
    pos = text.find(target_token)
    if pos == -1:
        return None
    
    text_before = text[:pos].rstrip()
    words = re.findall(r'\S+', text_before)
    
    if not words:
        return None
    
    # Get last N words
    context_words = words[-n_words:] if len(words) >= n_words else words
    return ' '.join(context_words)


def analyze_responses(csv_file: str, target_token: str = "</think>") -> Dict:
    """
    Analyze all responses and collect statistics.
    
    Args:
        csv_file: Path to the generated_responses.csv file
        target_token: The token to analyze (default: "</think>")
    
    Returns:
        Dictionary with analysis results
    """
    df = pd.read_csv(csv_file)
    
    results = {
        'total_responses': len(df),
        'responses_with_token': 0,
        'responses_without_token': 0,
        'words_before_token': Counter(),
        'context_before_token': [],  # Store contexts for manual inspection
        'examples': []  # Store examples with full text
    }
    
    for idx, row in df.iterrows():
        text = row['generated_text']
        
        if target_token in text:
            results['responses_with_token'] += 1
            
            # Extract word before token
            word_before = extract_word_before_token(text, target_token)
            if word_before:
                results['words_before_token'][word_before] += 1
            
            # Extract context
            context = extract_context_before_token(text, target_token, n_words=5)
            if context:
                results['context_before_token'].append(context)
            
            # Store example (first 5)
            if len(results['examples']) < 5:
                results['examples'].append({
                    'sample_id': idx,
                    'prompt': row['prompt'][:100] + '...',
                    'word_before': word_before,
                    'context': context,
                    'full_text_snippet': text[:200] + '...' if len(text) > 200 else text
                })
        else:
            results['responses_without_token'] += 1
    
    return results


def print_analysis(results: Dict, target_token: str, top_n: int = 20):
    """Print the analysis results in a readable format."""
    
    print("=" * 80)
    print(f"Analysis: Words Before '{target_token}' Token")
    print("=" * 80)
    print()
    
    print(f"Total responses analyzed: {results['total_responses']}")
    print(f"  - Responses with '{target_token}': {results['responses_with_token']} "
          f"({results['responses_with_token']/results['total_responses']*100:.1f}%)")
    print(f"  - Responses without '{target_token}': {results['responses_without_token']} "
          f"({results['responses_without_token']/results['total_responses']*100:.1f}%)")
    print()
    
    if results['responses_with_token'] > 0:
        print(f"Top {top_n} words appearing before '{target_token}':")
        print("-" * 80)
        print(f"{'Rank':<6} {'Word':<30} {'Count':<10} {'Percentage'}")
        print("-" * 80)
        
        total_occurrences = sum(results['words_before_token'].values())
        for rank, (word, count) in enumerate(results['words_before_token'].most_common(top_n), 1):
            percentage = count / results['responses_with_token'] * 100
            print(f"{rank:<6} {word:<30} {count:<10} {percentage:6.2f}%")
        
        print()
        print("=" * 80)
        print("Sample Contexts (5 words before token):")
        print("=" * 80)
        for i, context in enumerate(results['context_before_token'][:10], 1):
            print(f"{i:2d}. ...{context} {target_token}")
        
        if len(results['context_before_token']) > 10:
            print(f"\n(... and {len(results['context_before_token']) - 10} more)")
        
        print()
        print("=" * 80)
        print("Example Responses:")
        print("=" * 80)
        for example in results['examples']:
            print(f"\nSample {example['sample_id']}:")
            print(f"  Prompt: {example['prompt']}")
            print(f"  Word before token: '{example['word_before']}'")
            print(f"  Context: ...{example['context']} {target_token}")
            print()
    else:
        print(f"No occurrences of '{target_token}' found in any response.")
    
    print("=" * 80)


def save_analysis(results: Dict, output_file: str, target_token: str):
    """Save the analysis results to a JSON file."""
    
    # Convert Counter to dict for JSON serialization
    output = {
        'target_token': target_token,
        'total_responses': results['total_responses'],
        'responses_with_token': results['responses_with_token'],
        'responses_without_token': results['responses_without_token'],
        'word_frequencies': dict(results['words_before_token'].most_common()),
        'sample_contexts': results['context_before_token'][:20],  # Save top 20
        'examples': results['examples']
    }
    
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    
    print(f"\nAnalysis saved to: {output_file}")


def main():
    parser = argparse.ArgumentParser(
        description="Analyze words that appear before a target token (e.g., </think>)"
    )
    parser.add_argument(
        'results_dir',
        type=str,
        help='Directory containing the analysis results (with generated_responses.csv)'
    )
    parser.add_argument(
        '--target-token',
        type=str,
        default='</think>',
        help='Target token to analyze (default: </think>)'
    )
    parser.add_argument(
        '--top-n',
        type=int,
        default=30,
        help='Number of top words to display (default: 30)'
    )
    parser.add_argument(
        '--output',
        type=str,
        help='Output JSON file for detailed analysis (default: <results_dir>/words_before_token.json)'
    )
    
    args = parser.parse_args()
    
    # Find CSV file
    results_dir = Path(args.results_dir)
    csv_file = results_dir / 'generated_responses.csv'
    
    if not csv_file.exists():
        print(f"Error: {csv_file} not found!")
        return 1
    
    print(f"Analyzing: {csv_file}")
    print(f"Target token: '{args.target_token}'")
    print()
    
    # Analyze
    results = analyze_responses(str(csv_file), args.target_token)
    
    # Print results
    print_analysis(results, args.target_token, args.top_n)
    
    # Save to JSON
    output_file = args.output or str(results_dir / 'words_before_token.json')
    save_analysis(results, output_file, args.target_token)
    
    return 0


if __name__ == '__main__':
    import sys
    sys.exit(main())

