"""
Tests for the ConfidenceEstimator class and related functionality.
"""

import pytest
import torch
import numpy as np
from unittest.mock import Mock, patch, MagicMock
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression

from models.confidence_estimator import (
    ConfidenceEstimator, ConfidenceConfig, BaseConfidenceEstimator,
    MaxProbabilityEstimator, EntropyBasedEstimator, MonteCarloDropoutEstimator,
    TemperatureScaling, CalibratedConfidenceEstimator
)


class TestConfidenceConfig:
    """Test ConfidenceConfig dataclass."""
    
    def test_config_creation(self):
        """Test creating a valid configuration."""
        config = ConfidenceConfig(
            methods=["max_probability", "entropy"],
            confidence_threshold=0.8,
            uncertainty_threshold=0.5
        )
        
        assert config.methods == ["max_probability", "entropy"]
        assert config.confidence_threshold == 0.8
        assert config.uncertainty_threshold == 0.5
        assert config.monte_carlo_samples == 10  # Default
    
    def test_config_defaults(self):
        """Test default configuration values."""
        config = ConfidenceConfig()
        
        assert config.methods == ["max_probability", "entropy", "monte_carlo"]
        assert config.monte_carlo_samples == 10
        assert config.dropout_rate == 0.1
        assert config.temperature_scaling is True
        assert config.calibration_method == "temperature_scaling"
    
    def test_config_validation(self):
        """Test configuration validation."""
        # Valid config
        config = ConfidenceConfig(
            methods=["max_probability"],
            monte_carlo_samples=20,
            dropout_rate=0.2,
            confidence_threshold=0.9
        )
        
        assert config.monte_carlo_samples == 20
        assert config.dropout_rate == 0.2
        assert config.confidence_threshold == 0.9


class TestBaseConfidenceEstimator:
    """Test BaseConfidenceEstimator abstract class."""
    
    def test_abstract_methods(self):
        """Test that abstract methods raise NotImplementedError."""
        estimator = BaseConfidenceEstimator()
        
        with pytest.raises(NotImplementedError):
            estimator.estimate_confidence(torch.randn(5, 10))
        
        with pytest.raises(NotImplementedError):
            estimator.estimate_uncertainty(torch.randn(5, 10))


class TestMaxProbabilityEstimator:
    """Test MaxProbabilityEstimator class."""
    
    def test_confidence_estimation(self):
        """Test confidence estimation using max probability."""
        estimator = MaxProbabilityEstimator()
        
        # Create sample logits
        logits = torch.tensor([
            [2.0, 1.0, 0.5],  # High confidence
            [1.1, 1.0, 0.9],  # Low confidence
            [3.0, 0.0, 0.0]   # Very high confidence
        ])
        
        confidences = estimator.estimate_confidence(logits)
        
        assert len(confidences) == 3
        assert all(0 <= conf <= 1 for conf in confidences)
        assert confidences[0] > confidences[1]  # Higher max prob = higher confidence
        assert confidences[2] > confidences[0]  # Highest max prob = highest confidence
    
    def test_uncertainty_estimation(self):
        """Test uncertainty estimation (1 - confidence)."""
        estimator = MaxProbabilityEstimator()
        
        logits = torch.tensor([
            [2.0, 1.0, 0.5],
            [1.1, 1.0, 0.9]
        ])
        
        confidences = estimator.estimate_confidence(logits)
        uncertainties = estimator.estimate_uncertainty(logits)
        
        # Uncertainty should be 1 - confidence
        np.testing.assert_allclose(uncertainties, 1 - confidences, rtol=1e-5)
    
    def test_single_sample(self):
        """Test with single sample."""
        estimator = MaxProbabilityEstimator()
        
        logits = torch.tensor([[2.0, 1.0, 0.5]])
        confidence = estimator.estimate_confidence(logits)
        
        assert len(confidence) == 1
        assert 0 <= confidence[0] <= 1


class TestEntropyBasedEstimator:
    """Test EntropyBasedEstimator class."""
    
    def test_confidence_estimation(self):
        """Test confidence estimation using entropy."""
        estimator = EntropyBasedEstimator()
        
        # Create sample logits
        logits = torch.tensor([
            [5.0, 0.0, 0.0],  # Low entropy (high confidence)
            [1.0, 1.0, 1.0],  # High entropy (low confidence)
            [2.0, 1.0, 0.5]   # Medium entropy
        ])
        
        confidences = estimator.estimate_confidence(logits)
        
        assert len(confidences) == 3
        assert all(0 <= conf <= 1 for conf in confidences)
        assert confidences[0] > confidences[1]  # Lower entropy = higher confidence
    
    def test_uncertainty_estimation(self):
        """Test uncertainty estimation using entropy."""
        estimator = EntropyBasedEstimator()
        
        logits = torch.tensor([
            [5.0, 0.0, 0.0],  # Low entropy
            [1.0, 1.0, 1.0]   # High entropy
        ])
        
        uncertainties = estimator.estimate_uncertainty(logits)
        
        assert len(uncertainties) == 2
        assert all(unc >= 0 for unc in uncertainties)
        assert uncertainties[1] > uncertainties[0]  # Higher entropy = higher uncertainty
    
    def test_uniform_distribution(self):
        """Test with uniform distribution (maximum entropy)."""
        estimator = EntropyBasedEstimator()
        
        # Uniform distribution should have maximum entropy
        logits = torch.tensor([[0.0, 0.0, 0.0]])
        uncertainty = estimator.estimate_uncertainty(logits)
        
        # Should be close to maximum entropy for 3 classes
        max_entropy = np.log(3)
        assert abs(uncertainty[0] - max_entropy) < 0.1


class TestMonteCarloDropoutEstimator:
    """Test MonteCarloDropoutEstimator class."""
    
    @pytest.fixture
    def mock_model(self):
        """Create a mock model for testing."""
        model = Mock()
        model.eval = Mock()
        model.train = Mock()
        
        # Mock forward pass that returns different outputs for MC sampling
        def forward_side_effect(*args, **kwargs):
            # Return slightly different logits each time
            batch_size = args[0]["input_ids"].shape[0] if args else 2
            num_classes = 3
            return {
                "logits": torch.randn(batch_size, num_classes) * 0.1 + torch.tensor([[2.0, 1.0, 0.5]] * batch_size)
            }
        
        model.side_effect = forward_side_effect
        return model
    
    def test_confidence_estimation(self, mock_model):
        """Test confidence estimation using Monte Carlo dropout."""
        estimator = MonteCarloDropoutEstimator(
            model=mock_model,
            num_samples=5,
            dropout_rate=0.1
        )
        
        # Mock input batch
        batch = {
            "input_ids": torch.randint(0, 1000, (2, 10)),
            "attention_mask": torch.ones(2, 10)
        }
        
        confidences = estimator.estimate_confidence(batch)
        
        assert len(confidences) == 2
        assert all(0 <= conf <= 1 for conf in confidences)
    
    def test_uncertainty_estimation(self, mock_model):
        """Test uncertainty estimation using Monte Carlo dropout."""
        estimator = MonteCarloDropoutEstimator(
            model=mock_model,
            num_samples=5,
            dropout_rate=0.1
        )
        
        batch = {
            "input_ids": torch.randint(0, 1000, (2, 10)),
            "attention_mask": torch.ones(2, 10)
        }
        
        uncertainties = estimator.estimate_uncertainty(batch)
        
        assert len(uncertainties) == 2
        assert all(unc >= 0 for unc in uncertainties)
    
    def test_model_mode_handling(self, mock_model):
        """Test that model training mode is properly handled."""
        estimator = MonteCarloDropoutEstimator(
            model=mock_model,
            num_samples=3,
            dropout_rate=0.1
        )
        
        batch = {
            "input_ids": torch.randint(0, 1000, (1, 10)),
            "attention_mask": torch.ones(1, 10)
        }
        
        # Model should be in eval mode initially
        mock_model.eval.assert_called()
        
        estimator.estimate_confidence(batch)
        
        # Model should be set to train mode for dropout, then back to eval
        mock_model.train.assert_called()


class TestTemperatureScaling:
    """Test TemperatureScaling class."""
    
    def test_initialization(self):
        """Test temperature scaling initialization."""
        temp_scaling = TemperatureScaling()
        
        assert hasattr(temp_scaling, 'temperature')
        assert temp_scaling.temperature.requires_grad
    
    def test_forward_pass(self):
        """Test forward pass through temperature scaling."""
        temp_scaling = TemperatureScaling()
        
        logits = torch.tensor([
            [2.0, 1.0, 0.5],
            [1.5, 1.2, 0.8]
        ])
        
        scaled_logits = temp_scaling(logits)
        
        assert scaled_logits.shape == logits.shape
        assert scaled_logits.requires_grad
    
    def test_calibration_training(self):
        """Test temperature calibration training."""
        temp_scaling = TemperatureScaling()
        
        # Sample validation data
        val_logits = torch.randn(100, 5)
        val_labels = torch.randint(0, 5, (100,))
        
        # Train temperature scaling
        temp_scaling.calibrate(val_logits, val_labels, max_iter=10)
        
        # Temperature should be optimized
        assert temp_scaling.temperature.item() != 1.0  # Should change from initial value


class TestCalibratedConfidenceEstimator:
    """Test CalibratedConfidenceEstimator class."""
    
    def test_initialization(self):
        """Test calibrated confidence estimator initialization."""
        estimator = CalibratedConfidenceEstimator(method="platt")
        
        assert estimator.method == "platt"
        assert estimator.calibrator is None  # Not fitted yet
    
    def test_calibration_fitting(self):
        """Test fitting the calibration model."""
        estimator = CalibratedConfidenceEstimator(method="isotonic")
        
        # Sample data
        confidences = np.random.uniform(0, 1, 100)
        labels = np.random.randint(0, 2, 100)
        
        estimator.fit(confidences, labels)
        
        assert estimator.calibrator is not None
        assert hasattr(estimator.calibrator, 'predict_proba')
    
    def test_confidence_calibration(self):
        """Test confidence calibration after fitting."""
        estimator = CalibratedConfidenceEstimator(method="platt")
        
        # Fit with sample data
        confidences = np.random.uniform(0, 1, 100)
        labels = np.random.randint(0, 2, 100)
        estimator.fit(confidences, labels)
        
        # Test calibration
        test_confidences = np.array([0.3, 0.7, 0.9])
        calibrated = estimator.calibrate_confidence(test_confidences)
        
        assert len(calibrated) == 3
        assert all(0 <= conf <= 1 for conf in calibrated)


class TestConfidenceEstimator:
    """Test main ConfidenceEstimator class."""
    
    @pytest.fixture
    def confidence_config(self):
        """Create a test confidence configuration."""
        return ConfidenceConfig(
            methods=["max_probability", "entropy"],
            ensemble_weights=[0.6, 0.4],
            confidence_threshold=0.8,
            uncertainty_threshold=0.5,
            enable_calibration_tracking=True
        )
    
    @pytest.fixture
    def mock_model(self):
        """Create a mock model for testing."""
        model = Mock()
        model.eval = Mock()
        model.train = Mock()
        
        def forward_side_effect(*args, **kwargs):
            batch_size = 2
            num_classes = 3
            return {
                "logits": torch.tensor([[2.0, 1.0, 0.5], [1.5, 1.2, 0.8]])
            }
        
        model.side_effect = forward_side_effect
        return model
    
    def test_initialization(self, confidence_config, mock_model):
        """Test confidence estimator initialization."""
        estimator = ConfidenceEstimator(confidence_config, mock_model)
        
        assert estimator.config == confidence_config
        assert estimator.model == mock_model
        assert len(estimator.estimators) == 2  # max_probability and entropy
        assert "max_probability" in estimator.estimators
        assert "entropy" in estimator.estimators
    
    def test_estimate_confidence_single_method(self, mock_model):
        """Test confidence estimation with single method."""
        config = ConfidenceConfig(methods=["max_probability"])
        estimator = ConfidenceEstimator(config, mock_model)
        
        logits = torch.tensor([
            [2.0, 1.0, 0.5],
            [1.5, 1.2, 0.8]
        ])
        
        result = estimator.estimate_confidence(logits)
        
        assert "confidence" in result
        assert "uncertainty" in result
        assert "method_scores" in result
        assert len(result["confidence"]) == 2
        assert "max_probability" in result["method_scores"]
    
    def test_estimate_confidence_ensemble(self, confidence_config, mock_model):
        """Test confidence estimation with ensemble methods."""
        estimator = ConfidenceEstimator(confidence_config, mock_model)
        
        logits = torch.tensor([
            [2.0, 1.0, 0.5],
            [1.5, 1.2, 0.8]
        ])
        
        result = estimator.estimate_confidence(logits)
        
        assert "confidence" in result
        assert "uncertainty" in result
        assert "method_scores" in result
        assert len(result["method_scores"]) == 2
        assert "max_probability" in result["method_scores"]
        assert "entropy" in result["method_scores"]
    
    def test_should_escalate_to_teacher(self, confidence_config, mock_model):
        """Test teacher escalation decision."""
        estimator = ConfidenceEstimator(confidence_config, mock_model)
        
        # High confidence - should not escalate
        high_conf_logits = torch.tensor([[5.0, 0.0, 0.0]])
        result_high = estimator.estimate_confidence(high_conf_logits)
        should_escalate_high = estimator.should_escalate_to_teacher(result_high["confidence"])
        
        # Low confidence - should escalate
        low_conf_logits = torch.tensor([[1.1, 1.0, 0.9]])
        result_low = estimator.estimate_confidence(low_conf_logits)
        should_escalate_low = estimator.should_escalate_to_teacher(result_low["confidence"])
        
        assert not should_escalate_high[0]  # High confidence, no escalation
        assert should_escalate_low[0]       # Low confidence, escalate
    
    def test_update_calibration_stats(self, confidence_config, mock_model):
        """Test calibration statistics tracking."""
        estimator = ConfidenceEstimator(confidence_config, mock_model)
        
        confidences = np.array([0.9, 0.7, 0.8])
        predictions = np.array([1, 0, 1])
        true_labels = np.array([1, 0, 0])  # Last prediction is wrong
        
        estimator.update_calibration_stats(confidences, predictions, true_labels)
        
        stats = estimator.get_calibration_stats()
        
        assert "accuracy" in stats
        assert "avg_confidence" in stats
        assert "calibration_error" in stats
        assert "num_samples" in stats
        assert stats["num_samples"] == 3
    
    def test_get_calibration_stats(self, confidence_config, mock_model):
        """Test getting calibration statistics."""
        estimator = ConfidenceEstimator(confidence_config, mock_model)
        
        # Initially should have empty stats
        stats = estimator.get_calibration_stats()
        
        assert "accuracy" in stats
        assert "avg_confidence" in stats
        assert "calibration_error" in stats
        assert "num_samples" in stats
        assert stats["num_samples"] == 0
    
    def test_monte_carlo_estimation(self, mock_model):
        """Test Monte Carlo dropout estimation."""
        config = ConfidenceConfig(
            methods=["monte_carlo"],
            monte_carlo_samples=5,
            dropout_rate=0.1
        )
        estimator = ConfidenceEstimator(config, mock_model)
        
        # For Monte Carlo, we need to pass the input batch, not logits
        batch = {
            "input_ids": torch.randint(0, 1000, (2, 10)),
            "attention_mask": torch.ones(2, 10)
        }
        
        result = estimator.estimate_confidence(batch, use_monte_carlo=True)
        
        assert "confidence" in result
        assert "uncertainty" in result
        assert "method_scores" in result
        assert "monte_carlo" in result["method_scores"]
    
    def test_temperature_scaling_calibration(self, mock_model):
        """Test temperature scaling calibration."""
        config = ConfidenceConfig(
            methods=["max_probability"],
            temperature_scaling=True,
            calibration_method="temperature_scaling"
        )
        estimator = ConfidenceEstimator(config, mock_model)
        
        # Sample validation data for calibration
        val_logits = torch.randn(50, 3)
        val_labels = torch.randint(0, 3, (50,))
        
        estimator.calibrate_temperature(val_logits, val_labels)
        
        # Temperature scaling should be fitted
        assert estimator.temperature_scaler is not None
    
    def test_confidence_thresholding(self, confidence_config, mock_model):
        """Test confidence thresholding functionality."""
        estimator = ConfidenceEstimator(confidence_config, mock_model)
        
        confidences = np.array([0.9, 0.7, 0.6, 0.85])
        
        # Test with default threshold (0.8)
        above_threshold = estimator.filter_by_confidence_threshold(confidences)
        expected = confidences >= 0.8
        
        np.testing.assert_array_equal(above_threshold, expected)
    
    def test_uncertainty_thresholding(self, confidence_config, mock_model):
        """Test uncertainty thresholding functionality."""
        estimator = ConfidenceEstimator(confidence_config, mock_model)
        
        uncertainties = np.array([0.1, 0.6, 0.4, 0.2])
        
        # Test with default threshold (0.5)
        below_threshold = estimator.filter_by_uncertainty_threshold(uncertainties)
        expected = uncertainties <= 0.5
        
        np.testing.assert_array_equal(below_threshold, expected)
    
    def test_ensemble_weight_validation(self, mock_model):
        """Test ensemble weight validation."""
        # Weights should sum to 1
        config = ConfidenceConfig(
            methods=["max_probability", "entropy"],
            ensemble_weights=[0.7, 0.3]  # Sum = 1.0
        )
        
        estimator = ConfidenceEstimator(config, mock_model)
        assert len(estimator.config.ensemble_weights) == 2
        assert abs(sum(estimator.config.ensemble_weights) - 1.0) < 1e-6
    
    def test_method_availability(self, mock_model):
        """Test that all specified methods are available."""
        config = ConfidenceConfig(
            methods=["max_probability", "entropy", "monte_carlo"]
        )
        
        estimator = ConfidenceEstimator(config, mock_model)
        
        assert "max_probability" in estimator.estimators
        assert "entropy" in estimator.estimators
        assert "monte_carlo" in estimator.estimators
        assert len(estimator.estimators) == 3


@pytest.mark.integration
class TestConfidenceEstimatorIntegration:
    """Integration tests for ConfidenceEstimator."""
    
    @pytest.mark.slow
    def test_full_pipeline_with_real_model(self):
        """Test full confidence estimation pipeline."""
        # This would require a real model, so we'll mock it
        config = ConfidenceConfig(
            methods=["max_probability", "entropy"],
            ensemble_weights=[0.6, 0.4],
            confidence_threshold=0.8,
            temperature_scaling=True
        )
        
        # Mock model that behaves like a real transformer
        mock_model = Mock()
        mock_model.eval = Mock()
        
        def forward_side_effect(*args, **kwargs):
            return {
                "logits": torch.tensor([
                    [2.5, 1.0, 0.5, 0.2, 0.1],
                    [1.2, 1.1, 1.0, 0.9, 0.8]
                ])
            }
        
        mock_model.side_effect = forward_side_effect
        
        estimator = ConfidenceEstimator(config, mock_model)
        
        # Test confidence estimation
        logits = torch.tensor([
            [2.5, 1.0, 0.5, 0.2, 0.1],
            [1.2, 1.1, 1.0, 0.9, 0.8]
        ])
        
        result = estimator.estimate_confidence(logits)
        
        # Verify results
        assert "confidence" in result
        assert "uncertainty" in result
        assert "method_scores" in result
        assert len(result["confidence"]) == 2
        
        # Test escalation decisions
        should_escalate = estimator.should_escalate_to_teacher(result["confidence"])
        assert len(should_escalate) == 2
        assert isinstance(should_escalate[0], (bool, np.bool_))


if __name__ == "__main__":
    pytest.main([__file__])