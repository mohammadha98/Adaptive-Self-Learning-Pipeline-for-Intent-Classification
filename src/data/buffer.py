"""
Dynamic Training Buffer for Online Learning.

This module implements the D_buffer from the paper, which manages training data
for the adaptive learning loop, including experience replay and stratified sampling.
"""

from typing import Dict, List, Tuple, Optional, Union, Any
import random
import pickle
import json
from pathlib import Path
from collections import defaultdict, deque
from dataclasses import dataclass, asdict
import numpy as np
import logging

logger = logging.getLogger(__name__)


@dataclass
class BufferSample:
    """Single sample in the training buffer."""
    utterance: str
    label: str
    confidence: float
    source: str  # "teacher" or "student" or "original"
    timestamp: float
    metadata: Dict[str, Any] = None
    
    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}


@dataclass
class BufferConfig:
    """Configuration for the dynamic training buffer."""
    max_size: int = 1000
    batch_size: int = 50
    experience_replay_ratio: float = 0.3
    stratified_sampling: bool = True
    min_samples_per_class: int = 5
    cleanup_threshold: float = 0.9
    confidence_weighting: bool = True
    temporal_weighting: bool = True
    duplicate_threshold: float = 0.95


class DynamicTrainingBuffer:
    """
    Dynamic Training Buffer for managing training samples in online learning.
    
    This buffer implements the D_buffer from Algorithm 1 in the paper, providing
    functionality for adding samples, stratified sampling, experience replay,
    and quality control.
    """
    
    def __init__(self, config: BufferConfig):
        self.config = config
        self.samples: List[BufferSample] = []
        self.label_indices: Dict[str, List[int]] = defaultdict(list)
        self.sample_hashes: set = set()  # For duplicate detection
        self._current_index = 0
        
        logger.info(f"Initialized DynamicTrainingBuffer with max_size={config.max_size}")
    
    def add(
        self, 
        utterance: str, 
        label: str, 
        confidence: float = 1.0,
        source: str = "teacher",
        metadata: Optional[Dict[str, Any]] = None
    ) -> bool:
        """
        Add a new sample to the buffer.
        
        Args:
            utterance: Input text
            label: Intent label
            confidence: Confidence score
            source: Source of the sample
            metadata: Additional metadata
            
        Returns:
            True if sample was added, False if duplicate or rejected
        """
        import time
        
        # Check for duplicates
        sample_hash = self._compute_sample_hash(utterance, label)
        if sample_hash in self.sample_hashes:
            logger.debug(f"Duplicate sample rejected: {utterance[:50]}...")
            return False
        
        # Create new sample
        sample = BufferSample(
            utterance=utterance,
            label=label,
            confidence=confidence,
            source=source,
            timestamp=time.time(),
            metadata=metadata or {}
        )
        
        # Add to buffer
        if len(self.samples) >= self.config.max_size:
            self._make_space()
        
        index = len(self.samples)
        self.samples.append(sample)
        self.label_indices[label].append(index)
        self.sample_hashes.add(sample_hash)
        
        logger.debug(f"Added sample to buffer: {label} - {utterance[:50]}...")
        return True
    
    def get_batch(
        self, 
        batch_size: Optional[int] = None, 
        include_replay: bool = True
    ) -> List[BufferSample]:
        """
        Get a batch of samples for training.
        
        Args:
            batch_size: Size of the batch (uses config default if None)
            include_replay: Whether to include experience replay samples
            
        Returns:
            List of training samples
        """
        batch_size = batch_size or self.config.batch_size
        
        if len(self.samples) == 0:
            return []
        
        if include_replay and len(self.samples) > batch_size:
            # Split between new and replay samples
            replay_size = int(batch_size * self.config.experience_replay_ratio)
            new_size = batch_size - replay_size
            
            # Get recent samples
            new_samples = self._get_recent_samples(new_size)
            
            # Get replay samples
            replay_samples = self._get_replay_samples(replay_size)
            
            batch = new_samples + replay_samples
        else:
            # Just get recent samples
            batch = self._get_recent_samples(batch_size)
        
        # Shuffle the batch
        random.shuffle(batch)
        
        logger.debug(f"Generated batch of size {len(batch)}")
        return batch
    
    def stratified_sample(self, ratio: float = 1.0) -> List[BufferSample]:
        """
        Get stratified sample from the buffer.
        
        Args:
            ratio: Ratio of samples to return (0.0 to 1.0)
            
        Returns:
            Stratified sample of the buffer
        """
        if not self.config.stratified_sampling or len(self.label_indices) == 0:
            # Fallback to random sampling
            sample_size = int(len(self.samples) * ratio)
            return random.sample(self.samples, min(sample_size, len(self.samples)))
        
        # Calculate samples per class
        num_classes = len(self.label_indices)
        total_samples = int(len(self.samples) * ratio)
        base_samples_per_class = max(1, total_samples // num_classes)
        
        stratified_samples = []
        
        for label, indices in self.label_indices.items():
            if not indices:
                continue
            
            # Get samples for this class
            class_samples = [self.samples[i] for i in indices]
            
            # Sample from this class
            num_samples = min(base_samples_per_class, len(class_samples))
            
            if self.config.confidence_weighting:
                # Weight by confidence
                weights = [s.confidence for s in class_samples]
                selected = self._weighted_sample(class_samples, weights, num_samples)
            else:
                selected = random.sample(class_samples, num_samples)
            
            stratified_samples.extend(selected)
        
        # Fill remaining slots if needed
        remaining = total_samples - len(stratified_samples)
        if remaining > 0:
            available = [s for s in self.samples if s not in stratified_samples]
            if available:
                additional = random.sample(available, min(remaining, len(available)))
                stratified_samples.extend(additional)
        
        logger.debug(f"Generated stratified sample of size {len(stratified_samples)}")
        return stratified_samples
    
    def clear(self):
        """Clear all samples from the buffer."""
        self.samples.clear()
        self.label_indices.clear()
        self.sample_hashes.clear()
        self._current_index = 0
        logger.info("Buffer cleared")
    
    def save(self, path: Union[str, Path]):
        """
        Save buffer to disk.
        
        Args:
            path: Path to save the buffer
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        # Prepare data for serialization
        buffer_data = {
            "config": asdict(self.config),
            "samples": [asdict(sample) for sample in self.samples],
            "label_indices": dict(self.label_indices),
            "sample_hashes": list(self.sample_hashes),
            "current_index": self._current_index
        }
        
        # Save as pickle for efficiency
        with open(path, 'wb') as f:
            pickle.dump(buffer_data, f)
        
        logger.info(f"Buffer saved to {path}")
    
    def load(self, path: Union[str, Path]):
        """
        Load buffer from disk.
        
        Args:
            path: Path to load the buffer from
        """
        path = Path(path)
        
        if not path.exists():
            raise FileNotFoundError(f"Buffer file not found: {path}")
        
        with open(path, 'rb') as f:
            buffer_data = pickle.load(f)
        
        # Restore configuration
        self.config = BufferConfig(**buffer_data["config"])
        
        # Restore samples
        self.samples = [BufferSample(**sample_data) for sample_data in buffer_data["samples"]]
        
        # Restore indices
        self.label_indices = defaultdict(list, buffer_data["label_indices"])
        self.sample_hashes = set(buffer_data["sample_hashes"])
        self._current_index = buffer_data["current_index"]
        
        logger.info(f"Buffer loaded from {path} with {len(self.samples)} samples")
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get buffer statistics."""
        if not self.samples:
            return {"total_samples": 0}
        
        # Basic stats
        stats = {
            "total_samples": len(self.samples),
            "unique_labels": len(self.label_indices),
            "buffer_utilization": len(self.samples) / self.config.max_size,
        }
        
        # Label distribution
        label_counts = {label: len(indices) for label, indices in self.label_indices.items()}
        stats["label_distribution"] = label_counts
        
        # Source distribution
        source_counts = defaultdict(int)
        confidence_scores = []
        
        for sample in self.samples:
            source_counts[sample.source] += 1
            confidence_scores.append(sample.confidence)
        
        stats["source_distribution"] = dict(source_counts)
        
        # Confidence statistics
        if confidence_scores:
            stats["confidence_stats"] = {
                "mean": np.mean(confidence_scores),
                "std": np.std(confidence_scores),
                "min": np.min(confidence_scores),
                "max": np.max(confidence_scores)
            }
        
        return stats
    
    def _make_space(self):
        """Make space in the buffer by removing old samples."""
        if len(self.samples) < self.config.max_size:
            return
        
        # Calculate how many samples to remove
        target_size = int(self.config.max_size * (1 - self.config.cleanup_threshold))
        samples_to_remove = len(self.samples) - target_size
        
        if samples_to_remove <= 0:
            return
        
        # Strategy: Remove oldest samples with lowest confidence
        # But maintain minimum samples per class
        
        # First, identify samples that can be safely removed
        removable_samples = []
        
        for i, sample in enumerate(self.samples):
            label_count = len(self.label_indices[sample.label])
            if label_count > self.config.min_samples_per_class:
                removable_samples.append((i, sample))
        
        if len(removable_samples) < samples_to_remove:
            # If we can't maintain min samples per class, remove oldest
            samples_by_age = sorted(enumerate(self.samples), key=lambda x: x[1].timestamp)
            removable_samples = samples_by_age[:samples_to_remove]
        else:
            # Sort by confidence and age (remove low confidence, old samples first)
            removable_samples.sort(key=lambda x: (x[1].confidence, x[1].timestamp))
            removable_samples = removable_samples[:samples_to_remove]
        
        # Remove samples
        indices_to_remove = sorted([i for i, _ in removable_samples], reverse=True)
        
        for idx in indices_to_remove:
            sample = self.samples[idx]
            
            # Remove from samples list
            del self.samples[idx]
            
            # Remove from label indices
            self.label_indices[sample.label] = [
                i - (1 if i > idx else 0) for i in self.label_indices[sample.label] if i != idx
            ]
            
            # Remove hash
            sample_hash = self._compute_sample_hash(sample.utterance, sample.label)
            self.sample_hashes.discard(sample_hash)
        
        logger.info(f"Removed {len(indices_to_remove)} samples to make space")
    
    def _get_recent_samples(self, num_samples: int) -> List[BufferSample]:
        """Get the most recent samples."""
        if num_samples >= len(self.samples):
            return self.samples.copy()
        
        # Sort by timestamp and get most recent
        sorted_samples = sorted(self.samples, key=lambda x: x.timestamp, reverse=True)
        return sorted_samples[:num_samples]
    
    def _get_replay_samples(self, num_samples: int) -> List[BufferSample]:
        """Get samples for experience replay."""
        if num_samples >= len(self.samples):
            return self.samples.copy()
        
        if self.config.stratified_sampling:
            # Use stratified sampling for replay
            ratio = num_samples / len(self.samples)
            return self.stratified_sample(ratio)
        else:
            # Random sampling
            return random.sample(self.samples, num_samples)
    
    def _weighted_sample(
        self, 
        samples: List[BufferSample], 
        weights: List[float], 
        num_samples: int
    ) -> List[BufferSample]:
        """Sample with weights."""
        if num_samples >= len(samples):
            return samples
        
        # Normalize weights
        total_weight = sum(weights)
        if total_weight == 0:
            return random.sample(samples, num_samples)
        
        normalized_weights = [w / total_weight for w in weights]
        
        # Sample with replacement, then deduplicate
        selected_indices = np.random.choice(
            len(samples), 
            size=min(num_samples * 2, len(samples)), 
            p=normalized_weights, 
            replace=False
        )
        
        selected = [samples[i] for i in selected_indices[:num_samples]]
        return selected
    
    def _compute_sample_hash(self, utterance: str, label: str) -> str:
        """Compute hash for duplicate detection."""
        import hashlib
        
        # Normalize utterance for comparison
        normalized = utterance.lower().strip()
        content = f"{normalized}|{label}"
        
        return hashlib.md5(content.encode()).hexdigest()


# TODO: Implement advanced buffer management features
# - Add support for curriculum learning (easy to hard samples)
# - Implement forgetting mechanisms for outdated samples
# - Add support for multi-modal data (text + context)
# - Implement active learning sample selection
# - Add support for federated learning scenarios
# - Implement buffer compression techniques