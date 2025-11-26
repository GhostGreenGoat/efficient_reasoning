#!/usr/bin/env python3
"""
Quick script to check thinking token IDs for DeepSeek-R1 models.

This helps verify that the thinking tokens exist in the tokenizer vocabulary
before running the full analysis.

Usage:
    python check_thinking_token.py deepseek-ai/DeepSeek-R1-Distill-Qwen-7B
"""

import argparse
import sys
from transformers import AutoTokenizer


def check_token(model_path: str, token_str: str):
    """Check if a token exists in the tokenizer vocabulary."""
    print(f"\nLoading tokenizer from: {model_path}")
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    except Exception as e:
        print(f"Error loading tokenizer: {e}")
        return False
    
    print(f"\nChecking token: '{token_str}'")
    
    # Method 1: Direct encoding
    token_ids = tokenizer.encode(token_str, add_special_tokens=False)
    print(f"  Encoded token IDs: {token_ids}")
    
    if len(token_ids) == 1:
        token_id = token_ids[0]
        decoded = tokenizer.decode([token_id])
        print(f"  ✓ Single token found!")
        print(f"  Token ID: {token_id}")
        print(f"  Decoded: {decoded!r}")
        return True
    elif len(token_ids) > 1:
        print(f"  ⚠️  Token is split into {len(token_ids)} sub-tokens")
        print(f"  This may not work well for monitoring")
        for i, tid in enumerate(token_ids):
            decoded = tokenizer.decode([tid])
            print(f"    Sub-token {i}: ID={tid}, decoded={decoded!r}")
        return False
    else:
        print(f"  ❌ Token not found or empty")
        return False


def main():
    parser = argparse.ArgumentParser(
        description="Check thinking token IDs in model tokenizer"
    )
    parser.add_argument(
        "model_path",
        type=str,
        nargs="?",
        default="deepseek-ai/DeepSeek-R1-Distill-Qwen-7B",
        help="Model path (default: deepseek-ai/DeepSeek-R1-Distill-Qwen-7B)"
    )
    parser.add_argument(
        "--tokens",
        nargs="+",
        default=["</think>", "<think>"],
        help="Tokens to check (default: </think> <think>)"
    )
    
    args = parser.parse_args()
    
    print("=" * 70)
    print("Thinking Token Checker for DeepSeek-R1 Models")
    print("=" * 70)
    
    all_found = True
    for token_str in args.tokens:
        found = check_token(args.model_path, token_str)
        all_found = all_found and found
        print()
    
    print("=" * 70)
    if all_found:
        print("✓ All tokens found successfully!")
        print("\nYou can now run the analysis with:")
        print(f"  bash scripts/quick_eos_analysis.sh --model {args.model_path}")
    else:
        print("⚠️  Some tokens were not found or are multi-token")
        print("\nCheck the model documentation for the correct token format.")
    print("=" * 70)
    
    return 0 if all_found else 1


if __name__ == "__main__":
    sys.exit(main())

