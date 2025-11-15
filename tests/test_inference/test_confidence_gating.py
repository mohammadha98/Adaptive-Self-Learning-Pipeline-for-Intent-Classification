"""
Tests for the confidence gating module.
"""

import pytest
import numpy as np
from unittest.mock import Mock, patch
from datetime import datetime, timedelta

from inference.confidence_gating import (
    ConfidenceGating, GatingConfig, GatingStatistics,
    BaseGatingStrategy, ThresholdGating, AdaptiveGating,
    UncertaintyGating, EnsembleGating, ContextualGating
)


class TestGatingConfig:
    """Test GatingConfig dataclass."""
    
    def test_config_creation(self):
        """Test creating a valid gating configuration."""
        config = GatingConfig(
            confidence_threshold=0.8,
            uncertainty_threshold=0.3,
            adaptive_window_size=100,
            target_escalation_rate=0.2
        )
        
        assert config.confidence_threshold == 0.8
        assert config.uncertainty_threshold == 0.3
        assert config.adaptive_window_size == 100
        assert config.target_escalation_rate == 0.2
    
    def test_config_defaults(self):
        """Test default configuration values."""
        config = GatingConfig()
        
        assert config.confidence_threshold == 0.8
        assert config.uncertainty_threshold == 0.5
        assert config.adaptive_window_size == 1000
        assert config.target_escalation_rate == 0.15
        assert config.min_threshold == 0.5
        assert config.max_threshold == 0.95
        assert config.adaptation_rate == 0.01
        assert config.ensemble_weights == [0.4, 0.3, 0.3]
        assert config.context_features == []
        assert config.enable_adaptive is True
        assert config.enable_uncertainty is True
        assert config.enable_ensemble is False
        assert config.enable_contextual is False


class TestGatingStatistics:
    """Test GatingStatistics dataclass."""
    
    def test_statistics_creation(self):
        """Test creating gating statistics."""
        stats = GatingStatistics(
            total_decisions=100,
            escalations=20,
            escalation_rate=0.2,
            avg_confidence=0.85
        )
        
        assert stats.total_decisions == 100
        assert stats.escalations == 20
        assert stats.escalation_rate == 0.2
        assert stats.avg_confidence == 0.85
    
    def test_statistics_defaults(self):
        """Test default statistics values."""
        stats = GatingStatistics()
        
        assert stats.total_decisions == 0
        assert stats.escalations == 0
        assert stats.escalation_rate == 0.0
        assert stats.avg_confidence == 0.0
        assert stats.avg_uncertainty == 0.0
        assert stats.current_threshold == 0.8
        assert stats.threshold_adaptations == 0


class TestBaseGatingStrategy:
    """Test BaseGatingStrategy abstract class."""
    
    def test_base_strategy_interface(self):
        """Test that BaseGatingStrategy defines the correct interface."""
        # Should not be able to instantiate abstract class
        with pytest.raises(TypeError):
            BaseGatingStrategy()


class TestThresholdGating:
    """Test ThresholdGating strategy."""
    
    def test_strategy_initialization(self):
        """Test threshold gating initialization."""
        strategy = ThresholdGating(threshold=0.8)
        
        assert strategy.threshold == 0.8
    
    def test_should_escalate_high_confidence(self):
        """Test escalation decision with high confidence."""
        strategy = ThresholdGating(threshold=0.8)
        
        # High confidence - should not escalate
        should_escalate = strategy.should_escalate(confidence=0.9, uncertainty=0.1)
        assert should_escalate is False
    
    def test_should_escalate_low_confidence(self):
        """Test escalation decision with low confidence."""
        strategy = ThresholdGating(threshold=0.8)
        
        # Low confidence - should escalate
        should_escalate = strategy.should_escalate(confidence=0.6, uncertainty=0.4)
        assert should_escalate is True
    
    def test_should_escalate_boundary_confidence(self):
        """Test escalation decision at threshold boundary."""
        strategy = ThresholdGating(threshold=0.8)
        
        # Exactly at threshold - should not escalate
        should_escalate = strategy.should_escalate(confidence=0.8, uncertainty=0.2)
        assert should_escalate is False
        
        # Just below threshold - should escalate
        should_escalate = strategy.should_escalate(confidence=0.79, uncertainty=0.21)
        assert should_escalate is True
    
    def test_batch_escalation_decisions(self):
        """Test batch escalation decisions."""
        strategy = ThresholdGating(threshold=0.8)
        
        confidences = [0.9, 0.7, 0.85, 0.6]
        uncertainties = [0.1, 0.3, 0.15, 0.4]
        
        decisions = strategy.should_escalate_batch(confidences, uncertainties)
        
        expected = [False, True, False, True]  # Based on threshold 0.8
        assert decisions == expected


class TestAdaptiveGating:
    """Test AdaptiveGating strategy."""
    
    def test_strategy_initialization(self):
        """Test adaptive gating initialization."""
        strategy = AdaptiveGating(
            initial_threshold=0.8,
            target_rate=0.2,
            window_size=100,
            adaptation_rate=0.01
        )
        
        assert strategy.threshold == 0.8
        assert strategy.target_rate == 0.2
        assert strategy.window_size == 100
        assert strategy.adaptation_rate == 0.01
        assert len(strategy.recent_decisions) == 0
    
    def test_threshold_adaptation_high_escalation(self):
        """Test threshold adaptation when escalation rate is too high."""
        strategy = AdaptiveGating(
            initial_threshold=0.8,
            target_rate=0.2,
            window_size=10,
            adaptation_rate=0.1
        )
        
        # Simulate high escalation rate (all low confidence)
        for _ in range(10):
            strategy.should_escalate(confidence=0.6, uncertainty=0.4)
        
        # Threshold should decrease to reduce escalations
        assert strategy.threshold < 0.8
    
    def test_threshold_adaptation_low_escalation(self):
        """Test threshold adaptation when escalation rate is too low."""
        strategy = AdaptiveGating(
            initial_threshold=0.8,
            target_rate=0.2,
            window_size=10,
            adaptation_rate=0.1
        )
        
        # Simulate low escalation rate (all high confidence)
        for _ in range(10):
            strategy.should_escalate(confidence=0.9, uncertainty=0.1)
        
        # Threshold should increase to increase escalations
        assert strategy.threshold > 0.8
    
    def test_threshold_bounds(self):
        """Test that threshold stays within bounds."""
        strategy = AdaptiveGating(
            initial_threshold=0.8,
            target_rate=0.2,
            window_size=5,
            adaptation_rate=0.5,  # Large adaptation rate
            min_threshold=0.5,
            max_threshold=0.95
        )
        
        # Force many adaptations
        for _ in range(20):
            strategy.should_escalate(confidence=0.9, uncertainty=0.1)  # Low escalation
        
        # Should not exceed max threshold
        assert strategy.threshold <= 0.95
        
        # Force opposite direction
        for _ in range(20):
            strategy.should_escalate(confidence=0.3, uncertainty=0.7)  # High escalation
        
        # Should not go below min threshold
        assert strategy.threshold >= 0.5


class TestUncertaintyGating:
    """Test UncertaintyGating strategy."""
    
    def test_strategy_initialization(self):
        """Test uncertainty gating initialization."""
        strategy = UncertaintyGating(uncertainty_threshold=0.3)
        
        assert strategy.uncertainty_threshold == 0.3
    
    def test_should_escalate_low_uncertainty(self):
        """Test escalation decision with low uncertainty."""
        strategy = UncertaintyGating(uncertainty_threshold=0.3)
        
        # Low uncertainty - should not escalate
        should_escalate = strategy.should_escalate(confidence=0.8, uncertainty=0.2)
        assert should_escalate is False
    
    def test_should_escalate_high_uncertainty(self):
        """Test escalation decision with high uncertainty."""
        strategy = UncertaintyGating(uncertainty_threshold=0.3)
        
        # High uncertainty - should escalate
        should_escalate = strategy.should_escalate(confidence=0.8, uncertainty=0.5)
        assert should_escalate is True
    
    def test_uncertainty_priority_over_confidence(self):
        """Test that uncertainty takes priority over confidence."""
        strategy = UncertaintyGating(uncertainty_threshold=0.3)
        
        # High confidence but high uncertainty - should still escalate
        should_escalate = strategy.should_escalate(confidence=0.95, uncertainty=0.4)
        assert should_escalate is True


class TestEnsembleGating:
    """Test EnsembleGating strategy."""
    
    def test_strategy_initialization(self):
        """Test ensemble gating initialization."""
        strategies = [
            ThresholdGating(threshold=0.8),
            UncertaintyGating(uncertainty_threshold=0.3)
        ]
        weights = [0.6, 0.4]
        
        ensemble = EnsembleGating(strategies=strategies, weights=weights)
        
        assert len(ensemble.strategies) == 2
        assert ensemble.weights == [0.6, 0.4]
    
    def test_weighted_ensemble_decision(self):
        """Test weighted ensemble decision making."""
        strategies = [
            ThresholdGating(threshold=0.8),  # Will say False (0.9 > 0.8)
            UncertaintyGating(uncertainty_threshold=0.3)  # Will say True (0.4 > 0.3)
        ]
        weights = [0.7, 0.3]  # Favor threshold strategy
        
        ensemble = EnsembleGating(strategies=strategies, weights=weights)
        
        # Should not escalate due to higher weight on threshold strategy
        should_escalate = ensemble.should_escalate(confidence=0.9, uncertainty=0.4)
        assert should_escalate is False
    
    def test_ensemble_with_equal_weights(self):
        """Test ensemble with equal weights."""
        strategies = [
            ThresholdGating(threshold=0.8),  # Will say True (0.7 < 0.8)
            UncertaintyGating(uncertainty_threshold=0.3)  # Will say False (0.2 < 0.3)
        ]
        weights = [0.5, 0.5]
        
        ensemble = EnsembleGating(strategies=strategies, weights=weights)
        
        # With equal weights and split decision, should use threshold (0.5)
        should_escalate = ensemble.should_escalate(confidence=0.7, uncertainty=0.2)
        # Weighted score: 0.5 * 1 + 0.5 * 0 = 0.5, which equals threshold
        assert should_escalate is False  # 0.5 is not > 0.5
    
    def test_ensemble_batch_processing(self):
        """Test ensemble batch processing."""
        strategies = [
            ThresholdGating(threshold=0.8),
            UncertaintyGating(uncertainty_threshold=0.3)
        ]
        weights = [0.6, 0.4]
        
        ensemble = EnsembleGating(strategies=strategies, weights=weights)
        
        confidences = [0.9, 0.7]
        uncertainties = [0.1, 0.4]
        
        decisions = ensemble.should_escalate_batch(confidences, uncertainties)
        
        assert len(decisions) == 2
        assert isinstance(decisions[0], bool)
        assert isinstance(decisions[1], bool)


class TestContextualGating:
    """Test ContextualGating strategy."""
    
    def test_strategy_initialization(self):
        """Test contextual gating initialization."""
        mock_model = Mock()
        features = ["user_type", "time_of_day"]
        
        strategy = ContextualGating(model=mock_model, context_features=features)
        
        assert strategy.model == mock_model
        assert strategy.context_features == features
    
    def test_contextual_decision_with_context(self):
        """Test contextual decision with context features."""
        mock_model = Mock()
        mock_model.predict_proba = Mock(return_value=np.array([[0.3, 0.7]]))  # 70% escalate
        
        strategy = ContextualGating(
            model=mock_model,
            context_features=["user_type"],
            threshold=0.5
        )
        
        context = {"user_type": "premium"}
        
        should_escalate = strategy.should_escalate(
            confidence=0.8,
            uncertainty=0.2,
            context=context
        )
        
        assert should_escalate is True  # 0.7 > 0.5
        mock_model.predict_proba.assert_called_once()
    
    def test_contextual_decision_without_context(self):
        """Test contextual decision without context (fallback)."""
        mock_model = Mock()
        
        strategy = ContextualGating(
            model=mock_model,
            context_features=["user_type"],
            fallback_threshold=0.8
        )
        
        # No context provided - should use fallback
        should_escalate = strategy.should_escalate(confidence=0.7, uncertainty=0.3)
        
        assert should_escalate is True  # 0.7 < 0.8
        mock_model.predict_proba.assert_not_called()


class TestConfidenceGating:
    """Test ConfidenceGating main class."""
    
    @pytest.fixture
    def gating_config(self):
        """Create test gating configuration."""
        return GatingConfig(
            confidence_threshold=0.8,
            uncertainty_threshold=0.3,
            adaptive_window_size=50,
            target_escalation_rate=0.2
        )
    
    def test_gating_initialization_threshold_only(self, gating_config):
        """Test gating initialization with threshold strategy only."""
        gating_config.enable_adaptive = False
        gating_config.enable_uncertainty = False
        gating_config.enable_ensemble = False
        gating_config.enable_contextual = False
        
        gating = ConfidenceGating(config=gating_config)
        
        assert isinstance(gating.strategy, ThresholdGating)
        assert isinstance(gating.statistics, GatingStatistics)
    
    def test_gating_initialization_adaptive(self, gating_config):
        """Test gating initialization with adaptive strategy."""
        gating_config.enable_adaptive = True
        gating_config.enable_uncertainty = False
        gating_config.enable_ensemble = False
        gating_config.enable_contextual = False
        
        gating = ConfidenceGating(config=gating_config)
        
        assert isinstance(gating.strategy, AdaptiveGating)
    
    def test_gating_initialization_ensemble(self, gating_config):
        """Test gating initialization with ensemble strategy."""
        gating_config.enable_ensemble = True
        
        gating = ConfidenceGating(config=gating_config)
        
        assert isinstance(gating.strategy, EnsembleGating)
        assert len(gating.strategy.strategies) > 1
    
    def test_should_escalate_single(self, gating_config):
        """Test single escalation decision."""
        gating = ConfidenceGating(config=gating_config)
        
        # High confidence - should not escalate
        should_escalate = gating.should_escalate(confidence=0.9, uncertainty=0.1)
        assert should_escalate is False
        
        # Low confidence - should escalate
        should_escalate = gating.should_escalate(confidence=0.6, uncertainty=0.4)
        assert should_escalate is True
        
        # Check statistics were updated
        assert gating.statistics.total_decisions > 0
    
    def test_should_escalate_batch(self, gating_config):
        """Test batch escalation decisions."""
        gating = ConfidenceGating(config=gating_config)
        
        confidences = [0.9, 0.7, 0.85, 0.6]
        uncertainties = [0.1, 0.3, 0.15, 0.4]
        
        decisions = gating.should_escalate_batch(confidences, uncertainties)
        
        assert len(decisions) == 4
        assert all(isinstance(d, bool) for d in decisions)
        
        # Check statistics were updated
        assert gating.statistics.total_decisions == 4
    
    def test_statistics_tracking(self, gating_config):
        """Test statistics tracking."""
        gating = ConfidenceGating(config=gating_config)
        
        # Make several decisions
        decisions = [
            gating.should_escalate(0.9, 0.1),  # False
            gating.should_escalate(0.6, 0.4),  # True
            gating.should_escalate(0.8, 0.2),  # False
            gating.should_escalate(0.5, 0.5),  # True
        ]
        
        stats = gating.statistics
        assert stats.total_decisions == 4
        assert stats.escalations == 2
        assert stats.escalation_rate == 0.5
        assert stats.avg_confidence == 0.7  # (0.9 + 0.6 + 0.8 + 0.5) / 4
    
    def test_get_statistics(self, gating_config):
        """Test getting gating statistics."""
        gating = ConfidenceGating(config=gating_config)
        
        # Make some decisions
        gating.should_escalate(0.9, 0.1)
        gating.should_escalate(0.6, 0.4)
        
        stats = gating.get_statistics()
        
        assert "total_decisions" in stats
        assert "escalations" in stats
        assert "escalation_rate" in stats
        assert "avg_confidence" in stats
        assert "current_threshold" in stats
    
    def test_reset_statistics(self, gating_config):
        """Test resetting gating statistics."""
        gating = ConfidenceGating(config=gating_config)
        
        # Make some decisions
        gating.should_escalate(0.9, 0.1)
        gating.should_escalate(0.6, 0.4)
        
        assert gating.statistics.total_decisions > 0
        
        # Reset statistics
        gating.reset_statistics()
        
        assert gating.statistics.total_decisions == 0
        assert gating.statistics.escalations == 0
    
    def test_contextual_gating_with_context(self):
        """Test contextual gating with context information."""
        config = GatingConfig(enable_contextual=True, context_features=["user_type"])
        
        mock_model = Mock()
        mock_model.predict_proba = Mock(return_value=np.array([[0.2, 0.8]]))
        
        gating = ConfidenceGating(config=config, contextual_model=mock_model)
        
        context = {"user_type": "premium"}
        should_escalate = gating.should_escalate(
            confidence=0.8,
            uncertainty=0.2,
            context=context
        )
        
        assert should_escalate is True  # Based on mock model output
        mock_model.predict_proba.assert_called_once()
    
    def test_adaptive_threshold_updates(self):
        """Test adaptive threshold updates."""
        config = GatingConfig(
            enable_adaptive=True,
            adaptive_window_size=5,
            target_escalation_rate=0.2,
            adaptation_rate=0.1
        )
        
        gating = ConfidenceGating(config=config)
        initial_threshold = gating.strategy.threshold
        
        # Force high escalation rate
        for _ in range(5):
            gating.should_escalate(confidence=0.5, uncertainty=0.5)
        
        # Threshold should have adapted
        assert gating.strategy.threshold != initial_threshold


@pytest.mark.integration
class TestGatingIntegration:
    """Integration tests for gating functionality."""
    
    def test_full_gating_pipeline(self):
        """Test complete gating pipeline."""
        config = GatingConfig(
            confidence_threshold=0.8,
            uncertainty_threshold=0.3,
            enable_adaptive=True,
            enable_uncertainty=True,
            enable_ensemble=True,
            adaptive_window_size=20,
            target_escalation_rate=0.25
        )
        
        gating = ConfidenceGating(config=config)
        
        # Simulate realistic prediction scenarios
        scenarios = [
            (0.95, 0.05),  # High confidence, low uncertainty
            (0.85, 0.15),  # Good confidence, low uncertainty
            (0.75, 0.25),  # Medium confidence, medium uncertainty
            (0.65, 0.35),  # Lower confidence, higher uncertainty
            (0.55, 0.45),  # Low confidence, high uncertainty
            (0.45, 0.55),  # Very low confidence, very high uncertainty
        ]
        
        decisions = []
        for confidence, uncertainty in scenarios:
            decision = gating.should_escalate(confidence, uncertainty)
            decisions.append(decision)
        
        # Should have a mix of escalation decisions
        assert any(decisions)  # At least some escalations
        assert not all(decisions)  # Not all escalations
        
        # Check statistics
        stats = gating.get_statistics()
        assert stats["total_decisions"] == len(scenarios)
        assert 0 <= stats["escalation_rate"] <= 1
    
    def test_performance_with_large_batches(self):
        """Test gating performance with large batches."""
        config = GatingConfig(enable_ensemble=True)
        gating = ConfidenceGating(config=config)
        
        # Create large batch
        batch_size = 1000
        confidences = np.random.uniform(0.3, 0.95, batch_size).tolist()
        uncertainties = np.random.uniform(0.05, 0.6, batch_size).tolist()
        
        # Should process without errors
        decisions = gating.should_escalate_batch(confidences, uncertainties)
        
        assert len(decisions) == batch_size
        assert all(isinstance(d, bool) for d in decisions)
        
        # Statistics should be updated
        assert gating.statistics.total_decisions == batch_size
    
    def test_adaptive_behavior_over_time(self):
        """Test adaptive behavior over extended use."""
        config = GatingConfig(
            enable_adaptive=True,
            adaptive_window_size=50,
            target_escalation_rate=0.2,
            adaptation_rate=0.05
        )
        
        gating = ConfidenceGating(config=config)
        initial_threshold = gating.strategy.threshold
        
        # Simulate changing data distribution
        # Phase 1: High confidence samples (should increase threshold)
        for _ in range(100):
            gating.should_escalate(
                confidence=np.random.uniform(0.8, 0.95),
                uncertainty=np.random.uniform(0.05, 0.2)
            )
        
        phase1_threshold = gating.strategy.threshold
        
        # Phase 2: Low confidence samples (should decrease threshold)
        for _ in range(100):
            gating.should_escalate(
                confidence=np.random.uniform(0.4, 0.7),
                uncertainty=np.random.uniform(0.3, 0.6)
            )
        
        phase2_threshold = gating.strategy.threshold
        
        # Threshold should have adapted in both phases
        assert phase1_threshold != initial_threshold
        assert phase2_threshold != phase1_threshold


if __name__ == "__main__":
    pytest.main([__file__])