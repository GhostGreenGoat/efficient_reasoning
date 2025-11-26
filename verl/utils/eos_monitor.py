"""
Token Probability Monitor for VERL

This module provides utilities to monitor specific token probabilities (EOS, thinking tokens, etc.)
during RL training, which can help explain why chain-of-thought responses grow longer
during training.

Key Features:
- Extract target token probabilities from vLLM logprobs
- Support for EOS tokens, thinking tokens (</think>), and custom tokens
- Save probabilities for analysis
- Compute statistics (mean, min, max, percentiles)
- Visualize token probability trends

Author: VERL Team
"""

import json
import os
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch


@dataclass
class TokenProbStats:
    """Statistics for target token probabilities at a specific position."""
    
    position: int  # Token position in the sequence
    mean_prob: float  # Mean token probability
    std_prob: float  # Standard deviation
    min_prob: float  # Minimum probability
    max_prob: float  # Maximum probability
    median_prob: float  # Median probability
    p25_prob: float  # 25th percentile
    p75_prob: float  # 75th percentile
    num_samples: int  # Number of samples
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

# Backwards compatibility
EOSProbStats = TokenProbStats


@dataclass
class EOSMonitorConfig:
    """Configuration for token probability monitoring."""
    
    enable: bool = False  # Whether to enable token monitoring
    save_dir: str = "./token_monitor"  # Directory to save results
    save_frequency: int = 10  # Save every N batches
    max_positions: int = 512  # Maximum sequence length to monitor
    compute_stats: bool = True  # Whether to compute statistics
    save_raw_probs: bool = False  # Whether to save raw probabilities (can be large)
    log_to_wandb: bool = False  # Whether to log to wandb
    
    # Target token configuration
    target_token_str: Optional[str] = None  # Target token string (e.g., "</think>", None for EOS)
    target_token_id: Optional[int] = None  # Target token ID (if known, overrides target_token_str)
    
    # Sampling: only save a subset of samples to reduce storage
    sample_rate: float = 1.0  # Fraction of samples to save (0.0-1.0)
    max_samples_per_batch: Optional[int] = None  # Max samples to save per batch
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class EOSProbabilityMonitor:
    """
    Monitor specific token probabilities during generation.
    
    This class extracts target token probabilities from vLLM outputs and provides
    utilities for analysis and visualization. Can monitor EOS tokens, thinking tokens,
    or any custom token.
    
    Usage:
        # Monitor EOS token:
        monitor = EOSProbabilityMonitor(config, target_token_id=tokenizer.eos_token_id)
        
        # Monitor </think> token (for DeepSeek-R1):
        config.target_token_str = "</think>"
        monitor = EOSProbabilityMonitor(config, tokenizer=tokenizer)
        
        # During rollout:
        monitor.record_batch(outputs, step=global_step)
        
        # After training:
        monitor.save()
    """
    
    def __init__(
        self,
        config: EOSMonitorConfig,
        target_token_id: Optional[int] = None,
        tokenizer=None,
        eos_token_id: Optional[int] = None,  # For backward compatibility
    ):
        self.config = config
        self.tokenizer = tokenizer
        
        # Determine target token ID
        if config.target_token_id is not None:
            self.target_token_id = config.target_token_id
            self.target_token_str = config.target_token_str or "custom"
        elif config.target_token_str is not None:
            if tokenizer is None:
                raise ValueError("tokenizer must be provided when using target_token_str")
            # Try to encode the target token string
            token_ids = tokenizer.encode(config.target_token_str, add_special_tokens=False)
            if len(token_ids) != 1:
                # Try alternative: check if it's in the tokenizer's vocabulary
                self.target_token_id = tokenizer.convert_tokens_to_ids(config.target_token_str)
                if self.target_token_id == tokenizer.unk_token_id:
                    raise ValueError(f"Could not find token ID for '{config.target_token_str}'. Token IDs: {token_ids}")
            else:
                self.target_token_id = token_ids[0]
            self.target_token_str = config.target_token_str
        elif target_token_id is not None:
            self.target_token_id = target_token_id
            self.target_token_str = "custom"
        elif eos_token_id is not None:
            # Backward compatibility
            self.target_token_id = eos_token_id
            self.target_token_str = "EOS"
        else:
            # Default to EOS token
            if tokenizer is None:
                raise ValueError("Must provide either target_token_id, target_token_str (with tokenizer), or tokenizer for EOS")
            self.target_token_id = tokenizer.eos_token_id
            self.target_token_str = "EOS"
        
        # Backward compatibility: also set eos_token_id
        self.eos_token_id = self.target_token_id
        
        # Storage for probabilities
        # Format: {step: {sample_idx: [prob_at_pos_0, prob_at_pos_1, ...]}}
        self.eos_probs_by_step: Dict[int, Dict[int, List[float]]] = defaultdict(lambda: defaultdict(list))
        
        # Storage for statistics
        # Format: {step: [TokenProbStats for each position]}
        self.stats_by_step: Dict[int, List[TokenProbStats]] = {}
        
        # Metadata
        self.metadata = {
            "target_token_id": self.target_token_id,
            "target_token_str": self.target_token_str,
            "eos_token_id": self.target_token_id,  # For backwards compatibility
            "config": config.to_dict(),
            "num_batches_recorded": 0,
            "total_samples_recorded": 0,
        }
        
        # Create save directory
        if config.enable:
            os.makedirs(config.save_dir, exist_ok=True)
            print(f"[Token Monitor] Initialized. Saving to: {config.save_dir}")
            print(f"[Token Monitor] Target token: '{self.target_token_str}' (ID: {self.target_token_id})")
            if tokenizer:
                decoded = tokenizer.decode([self.target_token_id])
                print(f"[Token Monitor] Token decoded: {decoded!r}")
    
    def extract_eos_probs_from_vllm_output(
        self,
        vllm_outputs: List[Any],
    ) -> List[List[float]]:
        """
        Extract target token probabilities from vLLM RequestOutput objects.
        
        Args:
            vllm_outputs: List of vLLM RequestOutput objects
            
        Returns:
            List of lists, where each inner list contains target token probabilities
            for each position in the generated sequence.
        """
        all_eos_probs = []
        
        for output in vllm_outputs:
            for sample_output in output.outputs:
                # sample_output.logprobs is a list of dicts
                # Each dict maps token_id -> Logprob object
                eos_probs_for_sample = []
                
                if sample_output.logprobs is not None:
                    for position_logprobs in sample_output.logprobs:
                        # position_logprobs is a dict: {token_id: Logprob}
                        if self.target_token_id in position_logprobs:
                            # Get the logprob and convert to probability
                            token_logprob = position_logprobs[self.target_token_id].logprob
                            token_prob = np.exp(token_logprob)
                        else:
                            # Target token not in top-k, probability is very low
                            # We can estimate it as 0 or a very small value
                            token_prob = 0.0
                        
                        eos_probs_for_sample.append(float(token_prob))
                
                all_eos_probs.append(eos_probs_for_sample)
        
        return all_eos_probs
    
    def record_batch(
        self,
        vllm_outputs: List[Any],
        step: int,
        batch_idx: Optional[int] = None,
    ):
        """
        Record target token probabilities for a batch of generations.
        
        Args:
            vllm_outputs: vLLM RequestOutput objects
            step: Global training step
            batch_idx: Optional batch index within the step
        """
        if not self.config.enable:
            return
        
        # Extract target token probabilities
        all_eos_probs = self.extract_eos_probs_from_vllm_output(vllm_outputs)
        
        # Apply sampling if configured
        if self.config.sample_rate < 1.0 or self.config.max_samples_per_batch is not None:
            all_eos_probs = self._sample_probs(all_eos_probs)
        
        # Store probabilities
        for sample_idx, eos_probs in enumerate(all_eos_probs):
            self.eos_probs_by_step[step][sample_idx] = eos_probs
        
        # Update metadata
        self.metadata["num_batches_recorded"] += 1
        self.metadata["total_samples_recorded"] += len(all_eos_probs)
        
        # Compute and store statistics
        if self.config.compute_stats:
            self.stats_by_step[step] = self._compute_stats(all_eos_probs)
        
        # Periodic save
        if self.metadata["num_batches_recorded"] % self.config.save_frequency == 0:
            self.save()
            print(f"[Token Monitor] Saved at step {step} ({self.metadata['num_batches_recorded']} batches)")
    
    def _sample_probs(self, all_eos_probs: List[List[float]]) -> List[List[float]]:
        """Apply sampling to reduce storage."""
        num_samples = len(all_eos_probs)
        
        # Determine how many samples to keep
        if self.config.max_samples_per_batch is not None:
            num_to_keep = min(self.config.max_samples_per_batch, num_samples)
        else:
            num_to_keep = int(num_samples * self.config.sample_rate)
        
        if num_to_keep >= num_samples:
            return all_eos_probs
        
        # Random sampling
        indices = np.random.choice(num_samples, size=num_to_keep, replace=False)
        return [all_eos_probs[i] for i in indices]
    
    def _compute_stats(self, all_eos_probs: List[List[float]]) -> List[TokenProbStats]:
        """Compute statistics for each position."""
        if not all_eos_probs:
            return []
        
        # Find max length
        max_len = max(len(probs) for probs in all_eos_probs)
        max_len = min(max_len, self.config.max_positions)
        
        stats = []
        for pos in range(max_len):
            # Collect probabilities at this position
            probs_at_pos = [
                probs[pos] for probs in all_eos_probs if pos < len(probs)
            ]
            
            if not probs_at_pos:
                continue
            
            probs_array = np.array(probs_at_pos)
            
            stats.append(TokenProbStats(
                position=pos,
                mean_prob=float(np.mean(probs_array)),
                std_prob=float(np.std(probs_array)),
                min_prob=float(np.min(probs_array)),
                max_prob=float(np.max(probs_array)),
                median_prob=float(np.median(probs_array)),
                p25_prob=float(np.percentile(probs_array, 25)),
                p75_prob=float(np.percentile(probs_array, 75)),
                num_samples=len(probs_at_pos),
            ))
        
        return stats
    
    def save(self):
        """Save collected data to disk."""
        if not self.config.enable:
            return
        
        save_dir = Path(self.config.save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        
        # Save metadata
        with open(save_dir / "metadata.json", "w") as f:
            json.dump(self.metadata, f, indent=2)
        
        # Save statistics
        if self.config.compute_stats and self.stats_by_step:
            stats_dict = {
                step: [stat.to_dict() for stat in stats_list]
                for step, stats_list in self.stats_by_step.items()
            }
            with open(save_dir / "token_stats.json", "w") as f:
                json.dump(stats_dict, f, indent=2)
            # Also save as eos_stats.json for backwards compatibility
            with open(save_dir / "eos_stats.json", "w") as f:
                json.dump(stats_dict, f, indent=2)
        
        # Save raw probabilities (optional, can be large)
        if self.config.save_raw_probs:
            raw_probs_dict = {
                step: {sample_idx: probs for sample_idx, probs in samples.items()}
                for step, samples in self.eos_probs_by_step.items()
            }
            with open(save_dir / "token_raw_probs.json", "w") as f:
                json.dump(raw_probs_dict, f, indent=2)
            # Also save as eos_raw_probs.json for backwards compatibility
            with open(save_dir / "eos_raw_probs.json", "w") as f:
                json.dump(raw_probs_dict, f, indent=2)
        
        print(f"[Token Monitor] Saved data to {save_dir}")
    
    def get_summary(self) -> Dict[str, Any]:
        """Get a summary of collected data."""
        if not self.stats_by_step:
            return {"message": "No data collected yet"}
        
        # Compute average EOS probability at each position across all steps
        all_steps = sorted(self.stats_by_step.keys())
        
        # Find max position across all steps
        max_pos = max(
            max(stat.position for stat in stats_list)
            for stats_list in self.stats_by_step.values()
            if stats_list
        )
        
        # Average across steps
        avg_eos_prob_by_position = []
        for pos in range(max_pos + 1):
            probs_at_pos = []
            for step in all_steps:
                stats_list = self.stats_by_step[step]
                for stat in stats_list:
                    if stat.position == pos:
                        probs_at_pos.append(stat.mean_prob)
                        break
            
            if probs_at_pos:
                avg_eos_prob_by_position.append({
                    "position": pos,
                    "avg_prob": float(np.mean(probs_at_pos)),
                    "std_prob": float(np.std(probs_at_pos)),
                })
        
        return {
            "num_steps": len(all_steps),
            "steps": all_steps,
            "total_samples": self.metadata["total_samples_recorded"],
            "avg_eos_prob_by_position": avg_eos_prob_by_position,
        }
    
    def print_summary(self):
        """Print a human-readable summary."""
        summary = self.get_summary()
        
        print("\n" + "=" * 60)
        print(f"Token Probability Monitor Summary ({self.target_token_str})")
        print("=" * 60)
        
        if "message" in summary:
            print(summary["message"])
            return
        
        print(f"Target token: '{self.target_token_str}' (ID: {self.target_token_id})")
        print(f"Total steps recorded: {summary['num_steps']}")
        print(f"Total samples: {summary['total_samples']}")
        print(f"\nAverage token probability by position (across all steps):")
        print(f"{'Position':<10} {'Avg Prob':<12} {'Std Dev':<12}")
        print("-" * 60)
        
        for item in summary["avg_eos_prob_by_position"][:20]:  # Show first 20 positions
            print(f"{item['position']:<10} {item['avg_prob']:<12.6f} {item['std_prob']:<12.6f}")
        
        if len(summary["avg_eos_prob_by_position"]) > 20:
            print(f"... ({len(summary['avg_eos_prob_by_position']) - 20} more positions)")
        
        print("=" * 60 + "\n")


def create_eos_monitor_from_config(
    config_dict: Dict[str, Any],
    eos_token_id: int,
    tokenizer=None,
) -> EOSProbabilityMonitor:
    """
    Create an EOS monitor from a configuration dictionary.
    
    Args:
        config_dict: Configuration dictionary
        eos_token_id: EOS token ID
        tokenizer: Optional tokenizer
        
    Returns:
        EOSProbabilityMonitor instance
    """
    config = EOSMonitorConfig(**config_dict)
    return EOSProbabilityMonitor(config, eos_token_id=eos_token_id, tokenizer=tokenizer)
