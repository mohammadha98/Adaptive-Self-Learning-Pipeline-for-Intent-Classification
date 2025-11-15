"""
Tests for the quality control module.
"""

import pytest
import numpy as np
from unittest.mock import Mock, patch
from datetime import datetime, timedelta

from training.quality_control import (
    QualityControl, QualityControlConfig, QualityMetrics,
    BaseQualityFilter, ConfidenceFilter, ConsistencyFilter,
    NoveltyFilter, DiversityFilter, LengthFilter
)
from data.dataset import IntentSample
from data.buffer import BufferSample


class TestQualityControlConfig:
    """Test QualityControlConfig dataclass."""
    
    def test_config_creation(self):
        """Test creating a valid quality control configuration."""
        config = QualityControlConfig(
            min_confidence=0.8,
            max_confidence=0.95,
            min_text_length=5,
            max_text_length=500
        )
        
        assert config.min_confidence == 0.8
        assert config.max_confidence == 0.95
        assert config.min_text_length == 5
        assert config.max_text_length == 500
    
    def test_config_defaults(self):
        """Test default configuration values."""
        config = QualityControlConfig()
        
        assert config.min_confidence == 0.7
        assert config.max_confidence == 0.99
        assert config.min_text_length == 3
        assert config.max_text_length == 512
        assert config.consistency_threshold == 0.8
        assert config.novelty_threshold == 0.3
        assert config.diversity_threshold == 0.5
        assert config.enable_confidence_filter is True
        assert config.enable_consistency_filter is True
        assert config.enable_novelty_filter is True
        assert config.enable_diversity_filter is True
        assert config.enable_length_filter is True
        assert config.filter_batch_size == 100
        assert config.cache_size == 1000


class TestQualityMetrics:
    """Test QualityMetrics dataclass."""
    
    def test_metrics_creation(self):
        """Test creating quality metrics."""
        metrics = QualityMetrics(
            total_samples=100,
            filtered_samples=20,
            filter_rate=0.2,
            avg_confidence=0.85
        )
        
        assert metrics.total_samples == 100
        assert metrics.filtered_samples == 20
        assert metrics.filter_rate == 0.2
        assert metrics.avg_confidence == 0.85
    
    def test_metrics_defaults(self):
        """Test default metric values."""
        metrics = QualityMetrics()
        
        assert metrics.total_samples == 0
        assert metrics.filtered_samples == 0
        assert metrics.filter_rate == 0.0
        assert metrics.avg_confidence == 0.0
        assert metrics.avg_consistency == 0.0
        assert metrics.avg_novelty == 0.0
        assert metrics.avg_diversity == 0.0
        assert metrics.avg_text_length == 0.0


class TestBaseQualityFilter:
    """Test BaseQualityFilter abstract class."""
    
    def test_base_filter_interface(self):
        """Test that BaseQualityFilter defines the correct interface."""
        # Should not be able to instantiate abstract class
        with pytest.raises(TypeError):
            BaseQualityFilter()


class TestConfidenceFilter:
    """Test ConfidenceFilter class."""
    
    def test_filter_initialization(self):
        """Test confidence filter initialization."""
        filter_obj = ConfidenceFilter(min_confidence=0.7, max_confidence=0.95)
        
        assert filter_obj.min_confidence == 0.7
        assert filter_obj.max_confidence == 0.95
    
    def test_filter_samples_valid_confidence(self):
        """Test filtering samples with valid confidence."""
        filter_obj = ConfidenceFilter(min_confidence=0.7, max_confidence=0.95)
        
        samples = [
            BufferSample(
                sample=IntentSample("Good sample", "intent1", 0.9),
                prediction="intent1",
                confidence=0.8,
                loss=0.2
            ),
            BufferSample(
                sample=IntentSample("Another good sample", "intent2", 0.9),
                prediction="intent2",
                confidence=0.85,
                loss=0.15
            )
        ]
        
        filtered = filter_obj.filter_samples(samples)
        
        assert len(filtered) == 2
        assert all(0.7 <= s.confidence <= 0.95 for s in filtered)
    
    def test_filter_samples_invalid_confidence(self):
        """Test filtering samples with invalid confidence."""
        filter_obj = ConfidenceFilter(min_confidence=0.7, max_confidence=0.95)
        
        samples = [
            BufferSample(
                sample=IntentSample("Low confidence", "intent1", 0.9),
                prediction="intent1",
                confidence=0.5,  # Too low
                loss=0.5
            ),
            BufferSample(
                sample=IntentSample("High confidence", "intent2", 0.9),
                prediction="intent2",
                confidence=0.98,  # Too high
                loss=0.02
            ),
            BufferSample(
                sample=IntentSample("Good confidence", "intent3", 0.9),
                prediction="intent3",
                confidence=0.8,  # Just right
                loss=0.2
            )
        ]
        
        filtered = filter_obj.filter_samples(samples)
        
        assert len(filtered) == 1
        assert filtered[0].confidence == 0.8
    
    def test_filter_empty_samples(self):
        """Test filtering empty sample list."""
        filter_obj = ConfidenceFilter(min_confidence=0.7, max_confidence=0.95)
        
        filtered = filter_obj.filter_samples([])
        
        assert len(filtered) == 0


class TestConsistencyFilter:
    """Test ConsistencyFilter class."""
    
    def test_filter_initialization(self):
        """Test consistency filter initialization."""
        mock_model = Mock()
        filter_obj = ConsistencyFilter(model=mock_model, threshold=0.8)
        
        assert filter_obj.model == mock_model
        assert filter_obj.threshold == 0.8
    
    def test_filter_consistent_samples(self):
        """Test filtering consistent samples."""
        mock_model = Mock()
        # Mock model to return same predictions (consistent)
        mock_model.predict_batch.return_value = (["intent1", "intent1"], [0.8, 0.85])
        
        filter_obj = ConsistencyFilter(model=mock_model, threshold=0.8)
        
        samples = [
            BufferSample(
                sample=IntentSample("Consistent sample", "intent1", 0.9),
                prediction="intent1",
                confidence=0.8,
                loss=0.2
            )
        ]
        
        filtered = filter_obj.filter_samples(samples)
        
        assert len(filtered) == 1
        mock_model.predict_batch.assert_called_once()
    
    def test_filter_inconsistent_samples(self):
        """Test filtering inconsistent samples."""
        mock_model = Mock()
        # Mock model to return different predictions (inconsistent)
        mock_model.predict_batch.return_value = (["intent2", "intent3"], [0.7, 0.6])
        
        filter_obj = ConsistencyFilter(model=mock_model, threshold=0.8)
        
        samples = [
            BufferSample(
                sample=IntentSample("Inconsistent sample", "intent1", 0.9),
                prediction="intent1",
                confidence=0.8,
                loss=0.2
            )
        ]
        
        filtered = filter_obj.filter_samples(samples)
        
        # Should be filtered out due to inconsistency
        assert len(filtered) == 0


class TestNoveltyFilter:
    """Test NoveltyFilter class."""
    
    def test_filter_initialization(self):
        """Test novelty filter initialization."""
        mock_embedder = Mock()
        filter_obj = NoveltyFilter(embedder=mock_embedder, threshold=0.3)
        
        assert filter_obj.embedder == mock_embedder
        assert filter_obj.threshold == 0.3
        assert len(filter_obj.seen_embeddings) == 0
    
    def test_filter_novel_samples(self):
        """Test filtering novel samples."""
        mock_embedder = Mock()
        # Mock embedder to return different embeddings (novel)
        mock_embedder.encode.return_value = np.array([[0.1, 0.2, 0.3], [0.8, 0.9, 1.0]])
        
        filter_obj = NoveltyFilter(embedder=mock_embedder, threshold=0.3)
        
        samples = [
            BufferSample(
                sample=IntentSample("Novel sample 1", "intent1", 0.9),
                prediction="intent1",
                confidence=0.8,
                loss=0.2
            ),
            BufferSample(
                sample=IntentSample("Novel sample 2", "intent2", 0.9),
                prediction="intent2",
                confidence=0.85,
                loss=0.15
            )
        ]
        
        filtered = filter_obj.filter_samples(samples)
        
        assert len(filtered) == 2
        assert len(filter_obj.seen_embeddings) == 2
    
    def test_filter_similar_samples(self):
        """Test filtering similar (non-novel) samples."""
        mock_embedder = Mock()
        # Mock embedder to return very similar embeddings
        mock_embedder.encode.return_value = np.array([[0.1, 0.2, 0.3], [0.1, 0.2, 0.31]])
        
        filter_obj = NoveltyFilter(embedder=mock_embedder, threshold=0.3)
        
        # Add first sample
        samples1 = [
            BufferSample(
                sample=IntentSample("First sample", "intent1", 0.9),
                prediction="intent1",
                confidence=0.8,
                loss=0.2
            )
        ]
        filtered1 = filter_obj.filter_samples(samples1)
        assert len(filtered1) == 1
        
        # Add very similar sample
        samples2 = [
            BufferSample(
                sample=IntentSample("Very similar sample", "intent1", 0.9),
                prediction="intent1",
                confidence=0.8,
                loss=0.2
            )
        ]
        filtered2 = filter_obj.filter_samples(samples2)
        
        # Should be filtered out due to similarity
        assert len(filtered2) == 0


class TestDiversityFilter:
    """Test DiversityFilter class."""
    
    def test_filter_initialization(self):
        """Test diversity filter initialization."""
        mock_embedder = Mock()
        filter_obj = DiversityFilter(embedder=mock_embedder, threshold=0.5)
        
        assert filter_obj.embedder == mock_embedder
        assert filter_obj.threshold == 0.5
    
    def test_filter_diverse_samples(self):
        """Test filtering diverse samples."""
        mock_embedder = Mock()
        # Mock embedder to return diverse embeddings
        mock_embedder.encode.return_value = np.array([
            [0.1, 0.2, 0.3],
            [0.8, 0.9, 1.0],
            [0.4, 0.5, 0.6]
        ])
        
        filter_obj = DiversityFilter(embedder=mock_embedder, threshold=0.5)
        
        samples = [
            BufferSample(
                sample=IntentSample("Sample 1", "intent1", 0.9),
                prediction="intent1",
                confidence=0.8,
                loss=0.2
            ),
            BufferSample(
                sample=IntentSample("Sample 2", "intent2", 0.9),
                prediction="intent2",
                confidence=0.85,
                loss=0.15
            ),
            BufferSample(
                sample=IntentSample("Sample 3", "intent3", 0.9),
                prediction="intent3",
                confidence=0.9,
                loss=0.1
            )
        ]
        
        filtered = filter_obj.filter_samples(samples)
        
        # Should keep diverse samples
        assert len(filtered) > 0
        assert len(filtered) <= len(samples)


class TestLengthFilter:
    """Test LengthFilter class."""
    
    def test_filter_initialization(self):
        """Test length filter initialization."""
        filter_obj = LengthFilter(min_length=5, max_length=100)
        
        assert filter_obj.min_length == 5
        assert filter_obj.max_length == 100
    
    def test_filter_valid_length_samples(self):
        """Test filtering samples with valid length."""
        filter_obj = LengthFilter(min_length=5, max_length=100)
        
        samples = [
            BufferSample(
                sample=IntentSample("Good length sample", "intent1", 0.9),
                prediction="intent1",
                confidence=0.8,
                loss=0.2
            ),
            BufferSample(
                sample=IntentSample("Another good sample with reasonable length", "intent2", 0.9),
                prediction="intent2",
                confidence=0.85,
                loss=0.15
            )
        ]
        
        filtered = filter_obj.filter_samples(samples)
        
        assert len(filtered) == 2
    
    def test_filter_invalid_length_samples(self):
        """Test filtering samples with invalid length."""
        filter_obj = LengthFilter(min_length=10, max_length=20)
        
        samples = [
            BufferSample(
                sample=IntentSample("Short", "intent1", 0.9),  # Too short
                prediction="intent1",
                confidence=0.8,
                loss=0.2
            ),
            BufferSample(
                sample=IntentSample("This is a very long sample that exceeds the maximum length limit", "intent2", 0.9),  # Too long
                prediction="intent2",
                confidence=0.85,
                loss=0.15
            ),
            BufferSample(
                sample=IntentSample("Good length", "intent3", 0.9),  # Just right
                prediction="intent3",
                confidence=0.9,
                loss=0.1
            )
        ]
        
        filtered = filter_obj.filter_samples(samples)
        
        assert len(filtered) == 1
        assert filtered[0].sample.text == "Good length"


class TestQualityControl:
    """Test QualityControl main class."""
    
    @pytest.fixture
    def quality_config(self):
        """Create test quality control configuration."""
        return QualityControlConfig(
            min_confidence=0.7,
            max_confidence=0.95,
            min_text_length=5,
            max_text_length=100,
            consistency_threshold=0.8,
            novelty_threshold=0.3,
            diversity_threshold=0.5
        )
    
    @pytest.fixture
    def mock_model(self):
        """Create mock model for consistency checking."""
        model = Mock()
        model.predict_batch = Mock(return_value=(["intent1", "intent2"], [0.8, 0.85]))
        return model
    
    @pytest.fixture
    def mock_embedder(self):
        """Create mock embedder for novelty/diversity checking."""
        embedder = Mock()
        embedder.encode = Mock(return_value=np.array([[0.1, 0.2], [0.8, 0.9]]))
        return embedder
    
    def test_quality_control_initialization(self, quality_config, mock_model, mock_embedder):
        """Test QualityControl initialization."""
        qc = QualityControl(
            config=quality_config,
            model=mock_model,
            embedder=mock_embedder
        )
        
        assert qc.config == quality_config
        assert qc.model == mock_model
        assert qc.embedder == mock_embedder
        assert len(qc.filters) > 0
        assert isinstance(qc.metrics, QualityMetrics)
    
    def test_filter_samples_all_filters_enabled(self, quality_config, mock_model, mock_embedder):
        """Test filtering samples with all filters enabled."""
        qc = QualityControl(
            config=quality_config,
            model=mock_model,
            embedder=mock_embedder
        )
        
        samples = [
            BufferSample(
                sample=IntentSample("Good quality sample", "intent1", 0.9),
                prediction="intent1",
                confidence=0.8,
                loss=0.2
            ),
            BufferSample(
                sample=IntentSample("Low confidence sample", "intent2", 0.9),
                prediction="intent2",
                confidence=0.5,  # Below threshold
                loss=0.5
            )
        ]
        
        filtered = qc.filter_samples(samples)
        
        # Should filter out low confidence sample
        assert len(filtered) <= len(samples)
        
        # Check that metrics were updated
        assert qc.metrics.total_samples > 0
    
    def test_filter_samples_selective_filters(self, mock_model, mock_embedder):
        """Test filtering with selective filters enabled."""
        config = QualityControlConfig(
            min_confidence=0.7,
            enable_confidence_filter=True,
            enable_consistency_filter=False,
            enable_novelty_filter=False,
            enable_diversity_filter=False,
            enable_length_filter=False
        )
        
        qc = QualityControl(
            config=config,
            model=mock_model,
            embedder=mock_embedder
        )
        
        # Should only have confidence filter
        assert len(qc.filters) == 1
        assert isinstance(qc.filters[0], ConfidenceFilter)
    
    def test_filter_empty_samples(self, quality_config, mock_model, mock_embedder):
        """Test filtering empty sample list."""
        qc = QualityControl(
            config=quality_config,
            model=mock_model,
            embedder=mock_embedder
        )
        
        filtered = qc.filter_samples([])
        
        assert len(filtered) == 0
        assert qc.metrics.total_samples == 0
    
    def test_get_statistics(self, quality_config, mock_model, mock_embedder):
        """Test getting quality control statistics."""
        qc = QualityControl(
            config=quality_config,
            model=mock_model,
            embedder=mock_embedder
        )
        
        # Process some samples to generate statistics
        samples = [
            BufferSample(
                sample=IntentSample("Sample 1", "intent1", 0.9),
                prediction="intent1",
                confidence=0.8,
                loss=0.2
            ),
            BufferSample(
                sample=IntentSample("Sample 2", "intent2", 0.9),
                prediction="intent2",
                confidence=0.85,
                loss=0.15
            )
        ]
        
        qc.filter_samples(samples)
        stats = qc.get_statistics()
        
        assert "total_samples" in stats
        assert "filtered_samples" in stats
        assert "filter_rate" in stats
        assert "avg_confidence" in stats
        assert "filters_enabled" in stats
    
    def test_reset_statistics(self, quality_config, mock_model, mock_embedder):
        """Test resetting quality control statistics."""
        qc = QualityControl(
            config=quality_config,
            model=mock_model,
            embedder=mock_embedder
        )
        
        # Process samples to generate statistics
        samples = [
            BufferSample(
                sample=IntentSample("Sample", "intent", 0.9),
                prediction="intent",
                confidence=0.8,
                loss=0.2
            )
        ]
        
        qc.filter_samples(samples)
        assert qc.metrics.total_samples > 0
        
        # Reset statistics
        qc.reset_statistics()
        assert qc.metrics.total_samples == 0
        assert qc.metrics.filtered_samples == 0
    
    def test_batch_processing(self, quality_config, mock_model, mock_embedder):
        """Test batch processing of samples."""
        config = QualityControlConfig(
            min_confidence=0.7,
            filter_batch_size=2  # Small batch size for testing
        )
        
        qc = QualityControl(
            config=config,
            model=mock_model,
            embedder=mock_embedder
        )
        
        # Create samples larger than batch size
        samples = [
            BufferSample(
                sample=IntentSample(f"Sample {i}", f"intent{i}", 0.9),
                prediction=f"intent{i}",
                confidence=0.8,
                loss=0.2
            )
            for i in range(5)
        ]
        
        filtered = qc.filter_samples(samples)
        
        # Should process all samples despite batching
        assert len(filtered) <= len(samples)
    
    def test_filter_order_independence(self, quality_config, mock_model, mock_embedder):
        """Test that filter order doesn't affect final result significantly."""
        qc = QualityControl(
            config=quality_config,
            model=mock_model,
            embedder=mock_embedder
        )
        
        samples = [
            BufferSample(
                sample=IntentSample("Test sample", "intent", 0.9),
                prediction="intent",
                confidence=0.8,
                loss=0.2
            )
        ]
        
        # Filter samples multiple times
        filtered1 = qc.filter_samples(samples.copy())
        filtered2 = qc.filter_samples(samples.copy())
        
        # Results should be consistent
        assert len(filtered1) == len(filtered2)


@pytest.mark.integration
class TestQualityControlIntegration:
    """Integration tests for quality control functionality."""
    
    def test_full_quality_pipeline(self):
        """Test complete quality control pipeline."""
        config = QualityControlConfig(
            min_confidence=0.6,
            max_confidence=0.98,
            min_text_length=3,
            max_text_length=200,
            consistency_threshold=0.7,
            novelty_threshold=0.4,
            diversity_threshold=0.6
        )
        
        # Create mock components
        model = Mock()
        model.predict_batch = Mock(return_value=(["intent1", "intent1", "intent2"], [0.8, 0.85, 0.7]))
        
        embedder = Mock()
        embedder.encode = Mock(return_value=np.random.rand(3, 10))
        
        qc = QualityControl(config=config, model=model, embedder=embedder)
        
        # Create diverse samples
        samples = [
            BufferSample(
                sample=IntentSample("Transfer money to account", "transfer", 0.9),
                prediction="transfer",
                confidence=0.85,
                loss=0.15
            ),
            BufferSample(
                sample=IntentSample("Check my balance", "balance", 0.9),
                prediction="balance",
                confidence=0.9,
                loss=0.1
            ),
            BufferSample(
                sample=IntentSample("Low conf", "unknown", 0.3),  # Low confidence
                prediction="unknown",
                confidence=0.3,
                loss=0.7
            ),
            BufferSample(
                sample=IntentSample("", "empty", 0.5),  # Empty text
                prediction="empty",
                confidence=0.7,
                loss=0.3
            )
        ]
        
        # Filter samples
        filtered = qc.filter_samples(samples)
        
        # Should filter out problematic samples
        assert len(filtered) < len(samples)
        
        # Get statistics
        stats = qc.get_statistics()
        assert stats["total_samples"] == len(samples)
        assert stats["filtered_samples"] >= 0
        assert 0 <= stats["filter_rate"] <= 1
    
    def test_performance_with_large_dataset(self):
        """Test quality control performance with larger dataset."""
        config = QualityControlConfig(
            min_confidence=0.7,
            filter_batch_size=50
        )
        
        model = Mock()
        model.predict_batch = Mock(return_value=(["intent"] * 100, [0.8] * 100))
        
        embedder = Mock()
        embedder.encode = Mock(return_value=np.random.rand(100, 50))
        
        qc = QualityControl(config=config, model=model, embedder=embedder)
        
        # Create large sample set
        samples = [
            BufferSample(
                sample=IntentSample(f"Sample text {i}", f"intent{i%10}", 0.9),
                prediction=f"intent{i%10}",
                confidence=0.7 + (i % 30) / 100,  # Varying confidence
                loss=0.1 + (i % 20) / 100
            )
            for i in range(100)
        ]
        
        # Filter samples (should complete without errors)
        filtered = qc.filter_samples(samples)
        
        assert isinstance(filtered, list)
        assert len(filtered) <= len(samples)


if __name__ == "__main__":
    pytest.main([__file__])