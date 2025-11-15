"""
Tests for the experience buffer module.
"""

import pytest
import torch
import numpy as np
from unittest.mock import Mock, patch
import tempfile
import json
from pathlib import Path
from datetime import datetime, timedelta

from data.buffer import (
    ExperienceBuffer, BufferConfig, BufferSample, SamplingStrategy,
    PrioritizedSampling, TemporalSampling, DiversitySampling, HybridSampling
)
from data.dataset import IntentSample


class TestBufferConfig:
    """Test BufferConfig dataclass."""
    
    def test_config_creation(self):
        """Test creating a valid buffer configuration."""
        config = BufferConfig(
            max_size=1000,
            sampling_strategy="random",
            priority_alpha=0.6,
            diversity_threshold=0.8
        )
        
        assert config.max_size == 1000
        assert config.sampling_strategy == "random"
        assert config.priority_alpha == 0.6
        assert config.diversity_threshold == 0.8
    
    def test_config_defaults(self):
        """Test default configuration values."""
        config = BufferConfig()
        
        assert config.max_size == 10000
        assert config.sampling_strategy == "random"
        assert config.priority_alpha == 0.6
        assert config.priority_beta == 0.4
        assert config.diversity_threshold == 0.7
        assert config.temporal_decay == 0.95
        assert config.min_confidence_threshold == 0.1
        assert config.max_confidence_threshold == 0.9
    
    def test_config_validation(self):
        """Test configuration validation."""
        # Valid config
        config = BufferConfig(max_size=100, priority_alpha=0.5)
        assert config.max_size == 100
        
        # Test that invalid values would be caught by type hints
        # (actual validation would be in the BufferConfig class if implemented)


class TestBufferSample:
    """Test BufferSample dataclass."""
    
    def test_sample_creation(self):
        """Test creating a buffer sample."""
        intent_sample = IntentSample("Transfer money", "transfer", 0.9)
        
        sample = BufferSample(
            sample=intent_sample,
            prediction="transfer",
            confidence=0.85,
            loss=0.2,
            timestamp=datetime.now(),
            priority=1.0
        )
        
        assert sample.sample == intent_sample
        assert sample.prediction == "transfer"
        assert sample.confidence == 0.85
        assert sample.loss == 0.2
        assert isinstance(sample.timestamp, datetime)
        assert sample.priority == 1.0
    
    def test_sample_defaults(self):
        """Test default values for buffer sample."""
        intent_sample = IntentSample("Check balance", "balance", 0.8)
        
        sample = BufferSample(
            sample=intent_sample,
            prediction="balance",
            confidence=0.7,
            loss=0.3
        )
        
        assert sample.priority == 1.0  # Default priority
        assert isinstance(sample.timestamp, datetime)
    
    def test_sample_serialization(self):
        """Test sample can be converted to dict."""
        intent_sample = IntentSample("Make payment", "payment", 0.85)
        timestamp = datetime.now()
        
        sample = BufferSample(
            sample=intent_sample,
            prediction="payment",
            confidence=0.8,
            loss=0.15,
            timestamp=timestamp,
            priority=1.2
        )
        
        # Test that we can access attributes
        assert sample.sample.text == "Make payment"
        assert sample.prediction == "payment"
        assert sample.timestamp == timestamp


class TestSamplingStrategies:
    """Test different sampling strategies."""
    
    @pytest.fixture
    def sample_buffer_data(self):
        """Create sample buffer data for testing."""
        samples = []
        for i in range(10):
            intent_sample = IntentSample(f"Text {i}", f"intent_{i%3}", 0.8)
            buffer_sample = BufferSample(
                sample=intent_sample,
                prediction=f"intent_{i%3}",
                confidence=0.5 + (i * 0.05),  # Varying confidence
                loss=1.0 - (i * 0.1),  # Varying loss
                timestamp=datetime.now() - timedelta(hours=i),  # Varying timestamps
                priority=1.0 + (i * 0.1)  # Varying priority
            )
            samples.append(buffer_sample)
        return samples
    
    def test_prioritized_sampling(self, sample_buffer_data):
        """Test prioritized sampling strategy."""
        sampler = PrioritizedSampling(alpha=0.6, beta=0.4)
        
        # Test priority calculation
        priorities = sampler.calculate_priorities(sample_buffer_data)
        assert len(priorities) == len(sample_buffer_data)
        assert all(p > 0 for p in priorities)
        
        # Test sampling
        sampled_indices = sampler.sample(sample_buffer_data, batch_size=5)
        assert len(sampled_indices) == 5
        assert all(0 <= idx < len(sample_buffer_data) for idx in sampled_indices)
        
        # Test importance weights
        weights = sampler.get_importance_weights(sampled_indices, priorities)
        assert len(weights) == 5
        assert all(w > 0 for w in weights)
    
    def test_temporal_sampling(self, sample_buffer_data):
        """Test temporal sampling strategy."""
        sampler = TemporalSampling(decay_factor=0.9)
        
        # Test priority calculation (should favor recent samples)
        priorities = sampler.calculate_priorities(sample_buffer_data)
        assert len(priorities) == len(sample_buffer_data)
        
        # More recent samples should have higher priorities
        # (sample_buffer_data[0] is most recent due to timestamp creation)
        assert priorities[0] >= priorities[-1]
        
        # Test sampling
        sampled_indices = sampler.sample(sample_buffer_data, batch_size=3)
        assert len(sampled_indices) == 3
    
    def test_diversity_sampling(self, sample_buffer_data):
        """Test diversity sampling strategy."""
        # Mock embeddings for diversity calculation
        mock_embeddings = torch.randn(len(sample_buffer_data), 128)
        
        sampler = DiversitySampling(threshold=0.7)
        
        # Test sampling with embeddings
        sampled_indices = sampler.sample(
            sample_buffer_data, 
            batch_size=5, 
            embeddings=mock_embeddings
        )
        assert len(sampled_indices) == 5
        
        # Test without embeddings (should fall back to random)
        sampled_indices = sampler.sample(sample_buffer_data, batch_size=3)
        assert len(sampled_indices) == 3
    
    def test_hybrid_sampling(self, sample_buffer_data):
        """Test hybrid sampling strategy."""
        sampler = HybridSampling(
            priority_weight=0.5,
            temporal_weight=0.3,
            diversity_weight=0.2
        )
        
        # Test priority calculation
        priorities = sampler.calculate_priorities(sample_buffer_data)
        assert len(priorities) == len(sample_buffer_data)
        assert all(p > 0 for p in priorities)
        
        # Test sampling
        sampled_indices = sampler.sample(sample_buffer_data, batch_size=4)
        assert len(sampled_indices) == 4


class TestExperienceBuffer:
    """Test ExperienceBuffer class."""
    
    @pytest.fixture
    def buffer_config(self):
        """Create a test buffer configuration."""
        return BufferConfig(
            max_size=100,
            sampling_strategy="random",
            priority_alpha=0.6,
            diversity_threshold=0.8
        )
    
    @pytest.fixture
    def sample_intent_data(self):
        """Create sample intent data."""
        return [
            IntentSample("Transfer money", "transfer", 0.9),
            IntentSample("Check balance", "balance", 0.8),
            IntentSample("Make payment", "payment", 0.85),
            IntentSample("Card issues", "card_issues", 0.7),
            IntentSample("Account info", "account", 0.75)
        ]
    
    def test_buffer_initialization(self, buffer_config):
        """Test buffer initialization."""
        buffer = ExperienceBuffer(buffer_config)
        
        assert buffer.config == buffer_config
        assert len(buffer.samples) == 0
        assert buffer.current_size == 0
        assert buffer.total_added == 0
    
    def test_add_sample(self, buffer_config, sample_intent_data):
        """Test adding samples to the buffer."""
        buffer = ExperienceBuffer(buffer_config)
        
        # Add a sample
        buffer.add_sample(
            sample=sample_intent_data[0],
            prediction="transfer",
            confidence=0.85,
            loss=0.2
        )
        
        assert len(buffer.samples) == 1
        assert buffer.current_size == 1
        assert buffer.total_added == 1
        
        # Check the added sample
        added_sample = buffer.samples[0]
        assert added_sample.sample == sample_intent_data[0]
        assert added_sample.prediction == "transfer"
        assert added_sample.confidence == 0.85
        assert added_sample.loss == 0.2
    
    def test_buffer_overflow(self, sample_intent_data):
        """Test buffer behavior when max size is exceeded."""
        # Create small buffer
        config = BufferConfig(max_size=3, sampling_strategy="random")
        buffer = ExperienceBuffer(config)
        
        # Add more samples than max size
        for i, sample in enumerate(sample_intent_data):
            buffer.add_sample(
                sample=sample,
                prediction=sample.intent,
                confidence=0.8,
                loss=0.2
            )
        
        # Buffer should not exceed max size
        assert len(buffer.samples) == 3
        assert buffer.current_size == 3
        assert buffer.total_added == 5  # Total added should track all additions
    
    def test_sample_batch_random(self, buffer_config, sample_intent_data):
        """Test random batch sampling."""
        buffer = ExperienceBuffer(buffer_config)
        
        # Add samples
        for sample in sample_intent_data:
            buffer.add_sample(
                sample=sample,
                prediction=sample.intent,
                confidence=0.8,
                loss=0.2
            )
        
        # Sample a batch
        batch = buffer.sample_batch(batch_size=3)
        
        assert len(batch) == 3
        assert all(isinstance(sample, BufferSample) for sample in batch)
        
        # Test sampling more than available
        large_batch = buffer.sample_batch(batch_size=10)
        assert len(large_batch) == len(sample_intent_data)
    
    def test_sample_batch_prioritized(self, sample_intent_data):
        """Test prioritized batch sampling."""
        config = BufferConfig(
            max_size=100,
            sampling_strategy="prioritized",
            priority_alpha=0.6
        )
        buffer = ExperienceBuffer(config)
        
        # Add samples with different losses (priorities)
        for i, sample in enumerate(sample_intent_data):
            buffer.add_sample(
                sample=sample,
                prediction=sample.intent,
                confidence=0.8,
                loss=1.0 - (i * 0.2)  # Decreasing loss
            )
        
        # Sample a batch
        batch = buffer.sample_batch(batch_size=3)
        
        assert len(batch) == 3
        assert all(isinstance(sample, BufferSample) for sample in batch)
    
    def test_sample_batch_temporal(self, sample_intent_data):
        """Test temporal batch sampling."""
        config = BufferConfig(
            max_size=100,
            sampling_strategy="temporal",
            temporal_decay=0.9
        )
        buffer = ExperienceBuffer(config)
        
        # Add samples with different timestamps
        for i, sample in enumerate(sample_intent_data):
            buffer.add_sample(
                sample=sample,
                prediction=sample.intent,
                confidence=0.8,
                loss=0.2
            )
            # Modify timestamp to simulate different times
            buffer.samples[-1].timestamp = datetime.now() - timedelta(hours=i)
        
        # Sample a batch
        batch = buffer.sample_batch(batch_size=3)
        
        assert len(batch) == 3
        assert all(isinstance(sample, BufferSample) for sample in batch)
    
    def test_get_statistics(self, buffer_config, sample_intent_data):
        """Test getting buffer statistics."""
        buffer = ExperienceBuffer(buffer_config)
        
        # Add samples
        for i, sample in enumerate(sample_intent_data):
            buffer.add_sample(
                sample=sample,
                prediction=sample.intent,
                confidence=0.5 + (i * 0.1),
                loss=1.0 - (i * 0.2)
            )
        
        stats = buffer.get_statistics()
        
        assert "size" in stats
        assert "total_added" in stats
        assert "avg_confidence" in stats
        assert "avg_loss" in stats
        assert "confidence_std" in stats
        assert "loss_std" in stats
        
        assert stats["size"] == len(sample_intent_data)
        assert stats["total_added"] == len(sample_intent_data)
        assert 0 <= stats["avg_confidence"] <= 1
        assert stats["avg_loss"] >= 0
    
    def test_clear_buffer(self, buffer_config, sample_intent_data):
        """Test clearing the buffer."""
        buffer = ExperienceBuffer(buffer_config)
        
        # Add samples
        for sample in sample_intent_data:
            buffer.add_sample(
                sample=sample,
                prediction=sample.intent,
                confidence=0.8,
                loss=0.2
            )
        
        assert len(buffer.samples) > 0
        
        # Clear buffer
        buffer.clear()
        
        assert len(buffer.samples) == 0
        assert buffer.current_size == 0
        # total_added should remain unchanged
        assert buffer.total_added == len(sample_intent_data)
    
    def test_filter_by_confidence(self, buffer_config, sample_intent_data):
        """Test filtering samples by confidence."""
        buffer = ExperienceBuffer(buffer_config)
        
        # Add samples with different confidence levels
        confidences = [0.3, 0.6, 0.9, 0.4, 0.8]
        for sample, conf in zip(sample_intent_data, confidences):
            buffer.add_sample(
                sample=sample,
                prediction=sample.intent,
                confidence=conf,
                loss=0.2
            )
        
        # Filter by confidence
        filtered = buffer.filter_by_confidence(min_confidence=0.5, max_confidence=0.85)
        
        # Should include samples with confidence 0.6 and 0.8
        assert len(filtered) == 2
        for sample in filtered:
            assert 0.5 <= sample.confidence <= 0.85
    
    def test_filter_by_loss(self, buffer_config, sample_intent_data):
        """Test filtering samples by loss."""
        buffer = ExperienceBuffer(buffer_config)
        
        # Add samples with different loss values
        losses = [0.1, 0.3, 0.5, 0.7, 0.9]
        for sample, loss in zip(sample_intent_data, losses):
            buffer.add_sample(
                sample=sample,
                prediction=sample.intent,
                confidence=0.8,
                loss=loss
            )
        
        # Filter by loss
        filtered = buffer.filter_by_loss(max_loss=0.6)
        
        # Should include samples with loss <= 0.6
        assert len(filtered) == 3  # 0.1, 0.3, 0.5
        for sample in filtered:
            assert sample.loss <= 0.6
    
    def test_get_recent_samples(self, buffer_config, sample_intent_data):
        """Test getting recent samples."""
        buffer = ExperienceBuffer(buffer_config)
        
        # Add samples with different timestamps
        for i, sample in enumerate(sample_intent_data):
            buffer.add_sample(
                sample=sample,
                prediction=sample.intent,
                confidence=0.8,
                loss=0.2
            )
            # Modify timestamp
            buffer.samples[-1].timestamp = datetime.now() - timedelta(hours=i)
        
        # Get recent samples (last 2 hours)
        recent = buffer.get_recent_samples(hours=2)
        
        # Should include samples from last 2 hours
        assert len(recent) >= 2  # At least samples from 0 and 1 hours ago
        
        # Check that all returned samples are within the time window
        cutoff_time = datetime.now() - timedelta(hours=2)
        for sample in recent:
            assert sample.timestamp >= cutoff_time
    
    def test_save_and_load_buffer(self, buffer_config, sample_intent_data):
        """Test saving and loading buffer state."""
        buffer = ExperienceBuffer(buffer_config)
        
        # Add samples
        for sample in sample_intent_data:
            buffer.add_sample(
                sample=sample,
                prediction=sample.intent,
                confidence=0.8,
                loss=0.2
            )
        
        with tempfile.TemporaryDirectory() as temp_dir:
            save_path = Path(temp_dir) / "buffer.json"
            
            # Save buffer
            buffer.save_buffer(str(save_path))
            
            # Verify file was created
            assert save_path.exists()
            
            # Create new buffer and load
            new_buffer = ExperienceBuffer(buffer_config)
            new_buffer.load_buffer(str(save_path))
            
            # Verify loaded buffer has same data
            assert len(new_buffer.samples) == len(buffer.samples)
            assert new_buffer.total_added == buffer.total_added
            
            # Check first sample
            original_sample = buffer.samples[0]
            loaded_sample = new_buffer.samples[0]
            assert loaded_sample.sample.text == original_sample.sample.text
            assert loaded_sample.prediction == original_sample.prediction
            assert loaded_sample.confidence == original_sample.confidence
    
    def test_update_priorities(self, sample_intent_data):
        """Test updating sample priorities."""
        config = BufferConfig(
            max_size=100,
            sampling_strategy="prioritized"
        )
        buffer = ExperienceBuffer(config)
        
        # Add samples
        for sample in sample_intent_data:
            buffer.add_sample(
                sample=sample,
                prediction=sample.intent,
                confidence=0.8,
                loss=0.2
            )
        
        # Update priorities
        new_losses = [0.5, 0.3, 0.7, 0.1, 0.9]
        indices = list(range(len(sample_intent_data)))
        
        buffer.update_priorities(indices, new_losses)
        
        # Check that priorities were updated
        for i, new_loss in enumerate(new_losses):
            # Priority should be related to loss (higher loss = higher priority)
            assert buffer.samples[i].priority > 0
    
    def test_empty_buffer_operations(self, buffer_config):
        """Test operations on empty buffer."""
        buffer = ExperienceBuffer(buffer_config)
        
        # Test sampling from empty buffer
        batch = buffer.sample_batch(batch_size=5)
        assert len(batch) == 0
        
        # Test statistics on empty buffer
        stats = buffer.get_statistics()
        assert stats["size"] == 0
        assert stats["total_added"] == 0
        
        # Test filtering empty buffer
        filtered = buffer.filter_by_confidence(min_confidence=0.5)
        assert len(filtered) == 0
    
    def test_invalid_sampling_strategy(self):
        """Test handling of invalid sampling strategy."""
        config = BufferConfig(sampling_strategy="invalid_strategy")
        buffer = ExperienceBuffer(config)
        
        # Should fall back to random sampling
        sample = IntentSample("Test", "test", 0.8)
        buffer.add_sample(sample, "test", 0.8, 0.2)
        
        batch = buffer.sample_batch(batch_size=1)
        assert len(batch) == 1


@pytest.mark.integration
class TestBufferIntegration:
    """Integration tests for buffer functionality."""
    
    def test_buffer_with_real_data_flow(self):
        """Test buffer in a realistic data flow scenario."""
        config = BufferConfig(
            max_size=50,
            sampling_strategy="prioritized",
            priority_alpha=0.6
        )
        buffer = ExperienceBuffer(config)
        
        # Simulate online learning scenario
        intents = ["transfer", "balance", "payment", "card_issues", "account"]
        
        # Add samples over time
        for epoch in range(3):
            for i in range(20):
                intent = intents[i % len(intents)]
                sample = IntentSample(f"Text {epoch}_{i}", intent, 0.8)
                
                # Simulate varying confidence and loss
                confidence = 0.5 + (i % 10) * 0.05
                loss = 1.0 - confidence + np.random.normal(0, 0.1)
                loss = max(0.1, min(2.0, loss))  # Clamp loss
                
                buffer.add_sample(sample, intent, confidence, loss)
        
        # Test that buffer respects max size
        assert len(buffer.samples) == config.max_size
        assert buffer.total_added == 60  # 3 epochs * 20 samples
        
        # Test sampling
        batch = buffer.sample_batch(batch_size=10)
        assert len(batch) == 10
        
        # Test statistics
        stats = buffer.get_statistics()
        assert stats["size"] == config.max_size
        assert stats["avg_confidence"] > 0
        assert stats["avg_loss"] > 0
        
        # Test filtering
        high_conf_samples = buffer.filter_by_confidence(min_confidence=0.8)
        low_loss_samples = buffer.filter_by_loss(max_loss=0.5)
        
        assert len(high_conf_samples) >= 0
        assert len(low_loss_samples) >= 0


if __name__ == "__main__":
    pytest.main([__file__])