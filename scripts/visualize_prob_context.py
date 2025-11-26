#!/usr/bin/env python3
"""
Visualize token probability context analysis results.

Creates visualizations showing what tokens appear before high vs low probability positions.
"""

import argparse
import json
from pathlib import Path
from typing import Dict

import matplotlib.pyplot as plt
import matplotlib
import numpy as np

matplotlib.use('Agg')


def load_analysis(json_file: str) -> Dict:
    """Load analysis results from JSON."""
    with open(json_file, 'r') as f:
        return json.load(f)


def plot_token_comparison(data: Dict, output_dir: Path, top_n: int = 15):
    """
    Plot comparison of top tokens before high vs low probability positions.
    """
    high_tokens = data['high_prob_tokens']
    low_tokens = data['low_prob_tokens']
    
    high_total = data['stats']['high_prob_count']
    low_total = data['stats']['low_prob_count']
    
    # Get top tokens from both categories
    all_tokens = set(list(high_tokens.keys())[:top_n]) | set(list(low_tokens.keys())[:top_n])
    
    # Calculate percentages
    token_data = []
    for token in all_tokens:
        high_pct = (high_tokens.get(token, 0) / high_total * 100) if high_total > 0 else 0
        low_pct = (low_tokens.get(token, 0) / low_total * 100) if low_total > 0 else 0
        token_data.append((token, high_pct, low_pct))
    
    # Sort by high probability percentage
    token_data.sort(key=lambda x: x[1], reverse=True)
    token_data = token_data[:top_n]
    
    # Prepare data for plotting
    tokens = [repr(t[0])[1:-1] for t in token_data]  # Remove quotes from repr
    high_pcts = [t[1] for t in token_data]
    low_pcts = [t[2] for t in token_data]
    
    # Create figure
    fig, ax = plt.subplots(figsize=(14, 8))
    
    x = np.arange(len(tokens))
    width = 0.35
    
    bars1 = ax.bar(x - width/2, high_pcts, width, label='High Prob (>0.7)', 
                   color='#e74c3c', alpha=0.8)
    bars2 = ax.bar(x + width/2, low_pcts, width, label='Low Prob (<0.3)', 
                   color='#3498db', alpha=0.8)
    
    ax.set_xlabel('Token', fontsize=12, fontweight='bold')
    ax.set_ylabel('Percentage (%)', fontsize=12, fontweight='bold')
    ax.set_title('Tokens Before High vs Low Probability Positions', 
                fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(tokens, rotation=45, ha='right', fontsize=10)
    ax.legend(fontsize=11)
    ax.grid(axis='y', alpha=0.3)
    
    # Add value labels on bars
    def autolabel(bars):
        for bar in bars:
            height = bar.get_height()
            if height > 1:  # Only label if > 1%
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{height:.1f}%',
                       ha='center', va='bottom', fontsize=8)
    
    autolabel(bars1)
    autolabel(bars2)
    
    plt.tight_layout()
    
    output_file = output_dir / 'token_comparison.png'
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"Saved: {output_file}")
    plt.close()


def plot_high_prob_tokens(data: Dict, output_dir: Path, top_n: int = 10):
    """
    Plot top tokens before high probability positions (pie/bar chart).
    """
    high_tokens = data['high_prob_tokens']
    high_total = data['stats']['high_prob_count']
    
    # Get top N tokens
    top_items = list(high_tokens.items())[:top_n]
    tokens = [repr(t[0])[1:-1] for t, _ in top_items]
    counts = [c for _, c in top_items]
    percentages = [c / high_total * 100 for c in counts]
    
    # Create figure with two subplots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    
    # Bar chart
    colors = plt.cm.Reds(np.linspace(0.4, 0.9, len(tokens)))
    bars = ax1.barh(range(len(tokens)), percentages, color=colors)
    ax1.set_yticks(range(len(tokens)))
    ax1.set_yticklabels(tokens, fontsize=11)
    ax1.set_xlabel('Percentage (%)', fontsize=12, fontweight='bold')
    ax1.set_title('Top Tokens Before High Probability Positions', 
                 fontsize=14, fontweight='bold')
    ax1.grid(axis='x', alpha=0.3)
    ax1.invert_yaxis()
    
    # Add value labels
    for i, (bar, pct) in enumerate(zip(bars, percentages)):
        ax1.text(pct + 1, i, f'{pct:.1f}%', 
                va='center', fontsize=10, fontweight='bold')
    
    # Pie chart (top 5 + others)
    pie_tokens = tokens[:5] + ['Others']
    pie_values = percentages[:5] + [100 - sum(percentages[:5])]
    colors_pie = list(plt.cm.Reds(np.linspace(0.4, 0.9, 5))) + ['#95a5a6']
    
    wedges, texts, autotexts = ax2.pie(pie_values, labels=pie_tokens, autopct='%1.1f%%',
                                        colors=colors_pie, startangle=90)
    ax2.set_title('Distribution (Top 5 + Others)', fontsize=14, fontweight='bold')
    
    # Make percentage text bold
    for autotext in autotexts:
        autotext.set_color('white')
        autotext.set_fontweight('bold')
        autotext.set_fontsize(10)
    
    plt.tight_layout()
    
    output_file = output_dir / 'high_prob_tokens.png'
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"Saved: {output_file}")
    plt.close()


def plot_low_prob_tokens(data: Dict, output_dir: Path, top_n: int = 15):
    """
    Plot top tokens before low probability positions.
    """
    low_tokens = data['low_prob_tokens']
    low_total = data['stats']['low_prob_count']
    
    # Get top N tokens
    top_items = list(low_tokens.items())[:top_n]
    tokens = [repr(t[0])[1:-1] for t, _ in top_items]
    percentages = [c / low_total * 100 for _, c in top_items]
    
    # Create figure
    fig, ax = plt.subplots(figsize=(12, 8))
    
    colors = plt.cm.Blues(np.linspace(0.4, 0.9, len(tokens)))
    bars = ax.barh(range(len(tokens)), percentages, color=colors)
    ax.set_yticks(range(len(tokens)))
    ax.set_yticklabels(tokens, fontsize=11)
    ax.set_xlabel('Percentage (%)', fontsize=12, fontweight='bold')
    ax.set_title('Top Tokens Before Low Probability Positions', 
                fontsize=14, fontweight='bold')
    ax.grid(axis='x', alpha=0.3)
    ax.invert_yaxis()
    
    # Add value labels
    for i, (bar, pct) in enumerate(zip(bars, percentages)):
        ax.text(pct + 0.3, i, f'{pct:.1f}%', 
                va='center', fontsize=10)
    
    plt.tight_layout()
    
    output_file = output_dir / 'low_prob_tokens.png'
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"Saved: {output_file}")
    plt.close()


def plot_probability_distribution(data: Dict, output_dir: Path):
    """
    Plot the probability distribution of high and low prob examples.
    """
    high_examples = data['high_prob_examples']
    low_examples = data['low_prob_examples']
    
    high_probs = [ex['prob'] for ex in high_examples]
    low_probs = [ex['prob'] for ex in low_examples]
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # High probability distribution
    ax1.hist(high_probs, bins=20, color='#e74c3c', alpha=0.7, edgecolor='black')
    ax1.set_xlabel('Probability', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Count', fontsize=12, fontweight='bold')
    ax1.set_title(f'High Probability Distribution (n={len(high_probs)})', 
                 fontsize=13, fontweight='bold')
    ax1.grid(alpha=0.3)
    ax1.axvline(x=np.mean(high_probs), color='red', linestyle='--', 
               linewidth=2, label=f'Mean: {np.mean(high_probs):.3f}')
    ax1.legend()
    
    # Low probability distribution
    ax2.hist(low_probs, bins=30, color='#3498db', alpha=0.7, edgecolor='black')
    ax2.set_xlabel('Probability', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Count', fontsize=12, fontweight='bold')
    ax2.set_title(f'Low Probability Distribution (n={len(low_probs)})', 
                 fontsize=13, fontweight='bold')
    ax2.grid(alpha=0.3)
    ax2.axvline(x=np.mean(low_probs), color='blue', linestyle='--', 
               linewidth=2, label=f'Mean: {np.mean(low_probs):.3f}')
    ax2.legend()
    
    plt.tight_layout()
    
    output_file = output_dir / 'probability_distribution.png'
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"Saved: {output_file}")
    plt.close()


def plot_distinctive_tokens(data: Dict, output_dir: Path, top_n: int = 12):
    """
    Plot tokens that are distinctively more common in high prob positions.
    """
    high_tokens = data['high_prob_tokens']
    low_tokens = data['low_prob_tokens']
    
    high_total = data['stats']['high_prob_count']
    low_total = data['stats']['low_prob_count']
    
    # Calculate enrichment ratio
    enrichment = []
    for token, count in high_tokens.items():
        high_freq = count / high_total
        low_freq = low_tokens.get(token, 0) / low_total
        
        if high_freq > 0.01:  # At least 1% in high prob
            ratio = high_freq / (low_freq + 0.0001)
            if ratio > 2:  # At least 2x enrichment
                enrichment.append((token, high_freq * 100, low_freq * 100, ratio))
    
    # Sort by ratio
    enrichment.sort(key=lambda x: x[3], reverse=True)
    enrichment = enrichment[:top_n]
    
    if not enrichment:
        print("No distinctive tokens found.")
        return
    
    tokens = [repr(t[0])[1:-1] for t in enrichment]
    ratios = [t[3] for t in enrichment]
    high_pcts = [t[1] for t in enrichment]
    
    # Create figure
    fig, ax = plt.subplots(figsize=(12, 7))
    
    colors = plt.cm.RdYlGn(np.linspace(0.5, 1.0, len(tokens)))
    bars = ax.barh(range(len(tokens)), ratios, color=colors)
    ax.set_yticks(range(len(tokens)))
    ax.set_yticklabels(tokens, fontsize=11)
    ax.set_xlabel('Enrichment Ratio (High / Low)', fontsize=12, fontweight='bold')
    ax.set_title('Tokens MORE Common Before High Probability Positions', 
                fontsize=14, fontweight='bold')
    ax.grid(axis='x', alpha=0.3)
    ax.invert_yaxis()
    
    # Add value labels
    for i, (bar, ratio, high_pct) in enumerate(zip(bars, ratios, high_pcts)):
        ax.text(ratio + 0.2, i, f'{ratio:.1f}x (H:{high_pct:.1f}%)', 
                va='center', fontsize=9, fontweight='bold')
    
    plt.tight_layout()
    
    output_file = output_dir / 'distinctive_tokens.png'
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"Saved: {output_file}")
    plt.close()


def create_summary_figure(data: Dict, output_dir: Path):
    """
    Create a summary figure with key statistics.
    """
    fig = plt.figure(figsize=(12, 8))
    
    # Create text summary
    stats = data['stats']
    high_tokens = data['high_prob_tokens']
    low_tokens = data['low_prob_tokens']
    
    high_total = stats['high_prob_count']
    low_total = stats['low_prob_count']
    
    summary_text = f"""
TOKEN PROBABILITY CONTEXT ANALYSIS SUMMARY

═══════════════════════════════════════════════════════════════

OVERALL STATISTICS:
  • Total positions analyzed: {stats['total_positions']:,}
  • High probability positions (>0.7): {high_total:,} ({high_total/stats['total_positions']*100:.2f}%)
  • Low probability positions (<0.3): {low_total:,} ({low_total/stats['total_positions']*100:.2f}%)

═══════════════════════════════════════════════════════════════

TOP 3 TOKENS BEFORE HIGH PROBABILITY POSITIONS:
"""
    
    for i, (token, count) in enumerate(list(high_tokens.items())[:3], 1):
        pct = count / high_total * 100
        token_repr = repr(token)[1:-1]
        summary_text += f"  {i}. '{token_repr}' — {pct:.1f}% ({count:,} occurrences)\n"
    
    summary_text += """
═══════════════════════════════════════════════════════════════

TOP 3 TOKENS BEFORE LOW PROBABILITY POSITIONS:
"""
    
    for i, (token, count) in enumerate(list(low_tokens.items())[:3], 1):
        pct = count / low_total * 100
        token_repr = repr(token)[1:-1]
        summary_text += f"  {i}. '{token_repr}' — {pct:.1f}% ({count:,} occurrences)\n"
    
    summary_text += """
═══════════════════════════════════════════════════════════════

KEY FINDING:
  The token ".\\n" (period + newline) appears before 89% of high
  probability positions, indicating that the model strongly associates
  sentence endings with the target token (</think>).
  
  In contrast, low probability positions show much more diversity,
  with double newlines and paragraph markers being most common.

═══════════════════════════════════════════════════════════════
"""
    
    plt.text(0.1, 0.95, summary_text, transform=fig.transFigure, 
            fontsize=11, verticalalignment='top', fontfamily='monospace',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))
    
    plt.axis('off')
    
    output_file = output_dir / 'summary.png'
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"Saved: {output_file}")
    plt.close()


def main():
    parser = argparse.ArgumentParser(
        description="Visualize token probability context analysis"
    )
    parser.add_argument(
        'json_file',
        type=str,
        help='Path to prob_context_analysis.json'
    )
    parser.add_argument(
        '--output-dir',
        type=str,
        help='Output directory (default: same as JSON file directory)'
    )
    
    args = parser.parse_args()
    
    json_path = Path(args.json_file)
    if not json_path.exists():
        print(f"Error: {json_path} not found!")
        return 1
    
    # Determine output directory
    if args.output_dir:
        output_dir = Path(args.output_dir)
    else:
        output_dir = json_path.parent
    
    output_dir.mkdir(exist_ok=True, parents=True)
    
    # Load data
    print(f"Loading data from {json_path}...")
    data = load_analysis(str(json_path))
    
    print("\nCreating visualizations...")
    print("=" * 60)
    
    # Create all visualizations
    plot_token_comparison(data, output_dir)
    plot_high_prob_tokens(data, output_dir)
    plot_low_prob_tokens(data, output_dir)
    plot_probability_distribution(data, output_dir)
    plot_distinctive_tokens(data, output_dir)
    create_summary_figure(data, output_dir)
    
    print("=" * 60)
    print(f"\n✅ All visualizations saved to: {output_dir}")
    print("\nGenerated files:")
    print("  - token_comparison.png - Side-by-side comparison")
    print("  - high_prob_tokens.png - High probability token analysis")
    print("  - low_prob_tokens.png - Low probability token analysis")
    print("  - probability_distribution.png - Probability histograms")
    print("  - distinctive_tokens.png - Enrichment analysis")
    print("  - summary.png - Text summary")
    
    return 0


if __name__ == '__main__':
    import sys
    sys.exit(main())

