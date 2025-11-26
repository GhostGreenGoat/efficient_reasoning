#!/usr/bin/env python3
"""
Visualize the words that appear before </think> token.
"""

import argparse
import json
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend


def create_word_frequency_plot(word_freq_dict: dict, output_file: str, target_token: str, top_n: int = 20):
    """Create a bar plot of word frequencies."""
    
    # Get top N words
    items = list(word_freq_dict.items())[:top_n]
    words = [item[0] for item in items]
    counts = [item[1] for item in items]
    
    # Create figure
    fig, ax = plt.subplots(figsize=(12, 8))
    
    # Create horizontal bar plot
    y_pos = range(len(words))
    bars = ax.barh(y_pos, counts, color='steelblue', alpha=0.8)
    
    # Customize
    ax.set_yticks(y_pos)
    ax.set_yticklabels(words, fontsize=10)
    ax.invert_yaxis()  # Top word at top
    ax.set_xlabel('Frequency', fontsize=12, fontweight='bold')
    ax.set_title(f'Top {len(words)} Words Before "{target_token}" Token', 
                 fontsize=14, fontweight='bold', pad=20)
    
    # Add value labels on bars
    for i, (bar, count) in enumerate(zip(bars, counts)):
        width = bar.get_width()
        ax.text(width + 0.1, bar.get_y() + bar.get_height()/2, 
                f'{count}', ha='left', va='center', fontsize=9)
    
    # Add grid
    ax.grid(axis='x', alpha=0.3, linestyle='--')
    ax.set_axisbelow(True)
    
    plt.tight_layout()
    plt.savefig(output_file, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"Saved plot to: {output_file}")


def create_category_plot(word_freq_dict: dict, output_file: str):
    """Create a pie chart categorizing the types of words."""
    
    # Categorize words
    categories = {
        'Punctuation (.)': 0,
        'Numbers': 0,
        'Math symbols': 0,
        'Money ($)': 0,
        'Words': 0
    }
    
    for word, count in word_freq_dict.items():
        if word.endswith('.') and not any(c.isalpha() for c in word[:-1]):
            categories['Numbers'] += count
        elif word.endswith('.'):
            categories['Punctuation (.)'] += count
        elif word.startswith('$'):
            categories['Money ($)'] += count
        elif any(c in word for c in ['\\]', '\\(', '=']):
            categories['Math symbols'] += count
        elif word.replace(',', '').replace('.', '').isdigit():
            categories['Numbers'] += count
        else:
            categories['Words'] += count
    
    # Filter out zero categories
    categories = {k: v for k, v in categories.items() if v > 0}
    
    # Create pie chart
    fig, ax = plt.subplots(figsize=(10, 8))
    
    colors = ['#ff9999', '#66b3ff', '#99ff99', '#ffcc99', '#ff99cc']
    wedges, texts, autotexts = ax.pie(
        categories.values(), 
        labels=categories.keys(),
        autopct='%1.1f%%',
        colors=colors[:len(categories)],
        startangle=90,
        textprops={'fontsize': 11}
    )
    
    # Make percentage text bold
    for autotext in autotexts:
        autotext.set_color('white')
        autotext.set_fontweight('bold')
        autotext.set_fontsize(12)
    
    ax.set_title('Categories of Words Before </think> Token', 
                 fontsize=14, fontweight='bold', pad=20)
    
    plt.tight_layout()
    plt.savefig(output_file, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"Saved category plot to: {output_file}")


def main():
    parser = argparse.ArgumentParser(
        description="Visualize words before </think> token"
    )
    parser.add_argument(
        'json_file',
        type=str,
        help='Path to words_before_token.json file'
    )
    parser.add_argument(
        '--top-n',
        type=int,
        default=20,
        help='Number of top words to display (default: 20)'
    )
    
    args = parser.parse_args()
    
    # Load data
    with open(args.json_file, 'r') as f:
        data = json.load(f)
    
    word_freq = data['word_frequencies']
    target_token = data['target_token']
    
    # Create output directory
    output_dir = Path(args.json_file).parent
    
    # Create plots
    freq_plot = output_dir / 'words_before_token_frequency.png'
    create_word_frequency_plot(word_freq, str(freq_plot), target_token, args.top_n)
    
    category_plot = output_dir / 'words_before_token_categories.png'
    create_category_plot(word_freq, str(category_plot))
    
    print()
    print("=" * 80)
    print("Visualizations created successfully!")
    print("=" * 80)
    print(f"1. Frequency plot: {freq_plot}")
    print(f"2. Category plot: {category_plot}")
    print("=" * 80)


if __name__ == '__main__':
    import sys
    sys.exit(main())

