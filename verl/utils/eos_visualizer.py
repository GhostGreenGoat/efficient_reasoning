"""
Token Probability Visualization Tools

This module provides visualization utilities for analyzing token probabilities
(EOS, thinking tokens, etc.) collected during RL training.

Author: VERL Team
"""

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

# Use non-interactive backend for server environments
matplotlib.use('Agg')


class EOSVisualizer:
    """
    Visualize token probability trends.
    
    This class provides various plotting functions to analyze how token probabilities
    change during training and across sequence positions.
    """
    
    def __init__(self, monitor_dir: str):
        """
        Initialize visualizer from a monitor directory.
        
        Args:
            monitor_dir: Directory containing token monitor data
        """
        self.monitor_dir = Path(monitor_dir)
        
        # Load data
        self.metadata = self._load_json("metadata.json")
        # Try to load token_stats.json first, fallback to eos_stats.json
        self.stats = self._load_json("token_stats.json")
        if not self.stats:
            self.stats = self._load_json("eos_stats.json")
        self.raw_probs = None  # Load on demand
        
        # Get target token info from metadata
        self.target_token_str = self.metadata.get('target_token_str', 'EOS')
        self.target_token_id = self.metadata.get('target_token_id', 
                                                  self.metadata.get('eos_token_id', 'N/A'))
        
        print(f"[Token Visualizer] Loaded data from {monitor_dir}")
        print(f"  - Target token: '{self.target_token_str}' (ID: {self.target_token_id})")
        print(f"  - Steps: {len(self.stats)}")
        print(f"  - Total samples: {self.metadata.get('total_samples_recorded', 'N/A')}")
    
    def _load_json(self, filename: str) -> Dict:
        """Load JSON file."""
        filepath = self.monitor_dir / filename
        if not filepath.exists():
            print(f"Warning: {filename} not found")
            return {}
        
        with open(filepath, "r") as f:
            return json.load(f)
    
    def load_raw_probs(self):
        """Load raw probabilities (can be large)."""
        if self.raw_probs is None:
            self.raw_probs = self._load_json("eos_raw_probs.json")
        return self.raw_probs
    
    def plot_eos_prob_by_position(
        self,
        steps: Optional[List[int]] = None,
        max_position: int = 512,
        save_path: Optional[str] = None,
        show_confidence: bool = True,
    ):
        """
        Plot EOS probability as a function of sequence position.
        
        Args:
            steps: List of steps to plot (None = all steps)
            max_position: Maximum position to plot
            save_path: Path to save figure
            show_confidence: Whether to show confidence intervals
        """
        if not self.stats:
            print("No statistics available")
            return
        
        # Select steps
        if steps is None:
            steps = sorted([int(s) for s in self.stats.keys()])
        
        # Create figure
        fig, ax = plt.subplots(figsize=(12, 6))
        
        # Track all probabilities for adaptive y-axis
        all_probs = []
        
        # Plot each step
        for step in steps:
            step_str = str(step)
            if step_str not in self.stats:
                continue
            
            stats_list = self.stats[step_str]
            
            positions = [s["position"] for s in stats_list if s["position"] < max_position]
            mean_probs = [s["mean_prob"] for s in stats_list if s["position"] < max_position]
            
            if not positions:
                continue
            
            all_probs.extend(mean_probs)
            
            # Plot mean
            ax.plot(positions, mean_probs, label=f"Step {step}", marker='o', markersize=3, alpha=0.7)
            
            # Plot confidence interval
            if show_confidence and len(steps) <= 5:  # Only show for few steps
                std_probs = [s["std_prob"] for s in stats_list if s["position"] < max_position]
                mean_probs_array = np.array(mean_probs)
                std_probs_array = np.array(std_probs)
                
                upper_bound = mean_probs_array + std_probs_array
                all_probs.extend(upper_bound.tolist())
                
                ax.fill_between(
                    positions,
                    mean_probs_array - std_probs_array,
                    mean_probs_array + std_probs_array,
                    alpha=0.2,
                )
        
        ax.set_xlabel("Sequence Position", fontsize=12)
        ax.set_ylabel(f"{self.target_token_str} Token Probability", fontsize=12)
        ax.set_title(f"{self.target_token_str} Token Probability by Sequence Position", 
                    fontsize=14, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Adaptive y-axis: set based on actual data range with some padding
        if all_probs:
            max_prob = max(all_probs)
            # Use appropriate upper limit: if max_prob < 0.1, zoom in; otherwise use 1.0
            if max_prob < 0.1:
                y_upper = max_prob * 1.2  # 20% padding above max
            elif max_prob < 0.5:
                y_upper = max_prob
            else:
                y_upper = max_prob
            ax.set_ylim(0, y_upper)
        else:
            ax.set_ylim(0, 1)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Saved plot to {save_path}")
        else:
            save_path = self.monitor_dir / "eos_prob_by_position.png"
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Saved plot to {save_path}")
        
        plt.close()
    
    def plot_eos_prob_heatmap(
        self,
        max_position: int = 512,
        save_path: Optional[str] = None,
    ):
        """
        Plot a heatmap of EOS probabilities (steps vs positions).
        
        Args:
            max_position: Maximum position to plot
            save_path: Path to save figure
        """
        if not self.stats:
            print("No statistics available")
            return
        
        # Prepare data matrix
        steps = sorted([int(s) for s in self.stats.keys()])
        
        # Create matrix: rows = steps, cols = positions
        max_pos = min(max_position, max(
            max(s["position"] for s in self.stats[str(step)])
            for step in steps
        ))
        
        matrix = np.zeros((len(steps), max_pos))
        
        for i, step in enumerate(steps):
            stats_list = self.stats[str(step)]
            for stat in stats_list:
                pos = stat["position"]
                if pos < max_pos:
                    matrix[i, pos] = stat["mean_prob"]
        
        # Create heatmap
        fig, ax = plt.subplots(figsize=(14, 8))
        
        im = ax.imshow(matrix, aspect='auto', cmap='viridis', interpolation='nearest')
        
        # Set ticks
        ax.set_xlabel("Sequence Position", fontsize=12)
        ax.set_ylabel("Training Step", fontsize=12)
        ax.set_title(f"{self.target_token_str} Token Probability Heatmap (Steps vs Positions)", 
                    fontsize=14, fontweight='bold')
        
        # Set y-axis labels to show actual steps
        if len(steps) <= 20:
            ax.set_yticks(range(len(steps)))
            ax.set_yticklabels(steps)
        else:
            # Show subset of steps
            tick_indices = np.linspace(0, len(steps) - 1, 10, dtype=int)
            ax.set_yticks(tick_indices)
            ax.set_yticklabels([steps[i] for i in tick_indices])
        
        # Colorbar
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label(f"{self.target_token_str} Token Probability", fontsize=12)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Saved heatmap to {save_path}")
        else:
            save_path = self.monitor_dir / "eos_prob_heatmap.png"
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Saved heatmap to {save_path}")
        
        plt.close()
    
    def plot_eos_prob_trend_at_positions(
        self,
        positions: List[int] = [0, 10, 20, 50, 100],
        save_path: Optional[str] = None,
    ):
        """
        Plot how EOS probability at specific positions changes across training steps.
        
        Args:
            positions: List of positions to track
            save_path: Path to save figure
        """
        if not self.stats:
            print("No statistics available")
            return
        
        steps = sorted([int(s) for s in self.stats.keys()])
        
        # Create figure
        fig, ax = plt.subplots(figsize=(12, 6))
        
        for pos in positions:
            probs_over_time = []
            valid_steps = []
            
            for step in steps:
                stats_list = self.stats[str(step)]
                for stat in stats_list:
                    if stat["position"] == pos:
                        probs_over_time.append(stat["mean_prob"])
                        valid_steps.append(step)
                        break
            
            if probs_over_time:
                ax.plot(valid_steps, probs_over_time, label=f"Position {pos}", marker='o', markersize=4)
        
        ax.set_xlabel("Training Step", fontsize=12)
        ax.set_ylabel(f"{self.target_token_str} Token Probability", fontsize=12)
        ax.set_title(f"{self.target_token_str} Token Probability Trend at Different Positions", 
                    fontsize=14, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.set_ylim(0, 1)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Saved trend plot to {save_path}")
        else:
            save_path = self.monitor_dir / "eos_prob_trend.png"
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Saved trend plot to {save_path}")
        
        plt.close()
    
    def plot_average_response_length(
        self,
        eos_threshold: float = 0.5,
        save_path: Optional[str] = None,
    ):
        """
        Estimate and plot average response length based on token probabilities.
        
        The "effective length" is estimated as the position where target token probability
        exceeds a threshold.
        
        Args:
            eos_threshold: Probability threshold for considering sequence ended
            save_path: Path to save figure
        """
        if not self.stats:
            print("No statistics available")
            return
        
        steps = sorted([int(s) for s in self.stats.keys()])
        
        avg_lengths = []
        
        for step in steps:
            stats_list = self.stats[str(step)]
            
            # Find first position where EOS prob > threshold
            lengths = []
            for sample_idx in range(100):  # Estimate from first 100 samples
                for stat in stats_list:
                    if stat["mean_prob"] > eos_threshold:
                        lengths.append(stat["position"])
                        break
                else:
                    # Never exceeded threshold, use max length
                    if stats_list:
                        lengths.append(stats_list[-1]["position"])
            
            if lengths:
                avg_lengths.append(np.mean(lengths))
            else:
                avg_lengths.append(0)
        
        # Create figure
        fig, ax = plt.subplots(figsize=(12, 6))
        
        ax.plot(steps, avg_lengths, marker='o', linewidth=2, markersize=6, color='#2E86AB')
        ax.fill_between(steps, 0, avg_lengths, alpha=0.3, color='#2E86AB')
        
        ax.set_xlabel("Training Step", fontsize=12)
        ax.set_ylabel("Estimated Average Response Length", fontsize=12)
        ax.set_title(f"Response Length Trend ({self.target_token_str} threshold = {eos_threshold})", 
                    fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Saved length trend to {save_path}")
        else:
            save_path = self.monitor_dir / "response_length_trend.png"
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Saved length trend to {save_path}")
        
        plt.close()
    
    def create_all_plots(self, max_position: int = 512):
        """
        Create all standard plots.
        
        Args:
            max_position: Maximum position to plot
        """
        print("\n[EOS Visualizer] Creating all plots...")
        
        # 1. EOS prob by position
        print("  1/4: EOS probability by position...")
        self.plot_eos_prob_by_position(max_position=max_position)
        
        # 2. Heatmap
        print("  2/4: EOS probability heatmap...")
        self.plot_eos_prob_heatmap(max_position=max_position)
        
        # 3. Trend at specific positions
        print("  3/4: EOS probability trends...")
        self.plot_eos_prob_trend_at_positions()
        
        # 4. Response length trend
        print("  4/4: Response length trend...")
        self.plot_average_response_length()
        
        print(f"\n[EOS Visualizer] All plots saved to {self.monitor_dir}")
    
    def print_analysis(self):
        """Print a detailed analysis of token probabilities."""
        if not self.stats:
            print("No statistics available")
            return
        
        steps = sorted([int(s) for s in self.stats.keys()])
        
        print("\n" + "=" * 80)
        print(f"Token Probability Analysis ({self.target_token_str})")
        print("=" * 80)
        
        print(f"\nTarget token: '{self.target_token_str}' (ID: {self.target_token_id})")
        print(f"Dataset: {len(steps)} training steps")
        print(f"Total samples: {self.metadata.get('total_samples_recorded', 'N/A')}")
        
        # Analyze first and last step
        first_step = steps[0]
        last_step = steps[-1]
        
        first_stats = self.stats[str(first_step)]
        last_stats = self.stats[str(last_step)]
        
        print(f"\n--- Comparison: Step {first_step} vs Step {last_step} ---")
        
        # Compare EOS prob at position 0 (first token)
        first_pos0 = next((s for s in first_stats if s["position"] == 0), None)
        last_pos0 = next((s for s in last_stats if s["position"] == 0), None)
        
        if first_pos0 and last_pos0:
            print(f"\n{self.target_token_str} token probability at position 0:")
            print(f"  Step {first_step}: {first_pos0['mean_prob']:.6f}")
            print(f"  Step {last_step}: {last_pos0['mean_prob']:.6f}")
            print(f"  Change: {(last_pos0['mean_prob'] - first_pos0['mean_prob']):.6f}")
        
        # Find position where token prob drops below 0.1
        def find_threshold_position(stats_list, threshold=0.1):
            for stat in stats_list:
                if stat["mean_prob"] < threshold:
                    return stat["position"]
            return len(stats_list)
        
        first_threshold_pos = find_threshold_position(first_stats)
        last_threshold_pos = find_threshold_position(last_stats)
        
        print(f"\nPosition where {self.target_token_str} prob < 0.1:")
        print(f"  Step {first_step}: position {first_threshold_pos}")
        print(f"  Step {last_step}: position {last_threshold_pos}")
        print(f"  Change: +{last_threshold_pos - first_threshold_pos} positions")
        
        if last_threshold_pos > first_threshold_pos:
            print(f"\n⚠️  {self.target_token_str} token probability is DECREASING during training!")
            if self.target_token_str in ['</think>', 'EOS']:
                print("    This explains why responses/thinking are getting LONGER.")
        elif last_threshold_pos < first_threshold_pos:
            print(f"\n✓  {self.target_token_str} token probability is INCREASING during training.")
            if self.target_token_str in ['</think>', 'EOS']:
                print("    Responses/thinking are getting SHORTER.")
        else:
            print(f"\n→  {self.target_token_str} token probability remains stable.")
        
        print("=" * 80 + "\n")


def visualize_eos_monitor(monitor_dir: str, max_position: int = 512):
    """
    Convenience function to create all visualizations.
    
    Args:
        monitor_dir: Directory containing EOS monitor data
        max_position: Maximum position to plot
    """
    visualizer = EOSVisualizer(monitor_dir)
    visualizer.print_analysis()
    visualizer.create_all_plots(max_position=max_position)


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python eos_visualizer.py <monitor_dir> [max_position]")
        sys.exit(1)
    
    monitor_dir = sys.argv[1]
    max_position = int(sys.argv[2]) if len(sys.argv) > 2 else 512
    
    visualize_eos_monitor(monitor_dir, max_position)

