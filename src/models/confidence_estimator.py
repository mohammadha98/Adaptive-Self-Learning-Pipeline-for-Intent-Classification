"""
Confidence Estimation Module for Intent Classification.

This module implements various confidence estimation techniques to determine
when to escalate predictions from the student model to the teacher model.
"""

from typing import Dict, List, Tuple, Optional, Union
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from scipy import stats
from scipy.stats import entropy
import logging
from dataclasses import dataclass
from abc import ABC, abstractmethod

logger = logging.getLogger(__name__)


@dataclass
class ConfidenceConfig:
    """Configuration for confidence estimation."""
    method: str = "max_probability"  # Options: max_probability, entropy, monte_carlo, ensemble
    threshold: float = 0.75
    monte_carlo_samples: int = 10
    dropout_rate: float = 0.1
    temperature_scaling: bool = True
    calibration_samples: int = 1000


class BaseConfidenceEstimator(ABC):
    """Abstract base class for confidence estimators."""
    
    def __init__(self, config: ConfidenceConfig):
        self.config = config
    
    @abstractmethod
    def estimate_confidence(
        self, 
        model: nn.Module, 
        inputs: Dict[str, torch.Tensor]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Estimate confidence for model predictions.
        
        Args:
            model: The neural network model
            inputs: Input tensors
            
        Returns:
            Tuple of (predictions, confidence_scores)
        """
        pass


class MaxProbabilityEstimator(BaseConfidenceEstimator):
    """Confidence estimation based on maximum probability."""
    
    def estimate_confidence(
        self, 
        model: nn.Module, 
        inputs: Dict[str, torch.Tensor]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Estimate confidence using maximum probability."""
        model.eval()
        
        with torch.no_grad():
            outputs = model(**inputs)
            logits = outputs.logits
            
        probabilities = F.softmax(logits, dim=-1)
        confidence, predictions = torch.max(probabilities, dim=-1)
        
        return predictions, confidence


class EntropyBasedEstimator(BaseConfidenceEstimator):
    """Confidence estimation based on prediction entropy."""
    
    def estimate_confidence(
        self, 
        model: nn.Module, 
        inputs: Dict[str, torch.Tensor]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Estimate confidence using entropy (lower entropy = higher confidence)."""
        model.eval()
        
        with torch.no_grad():
            outputs = model(**inputs)
            logits = outputs.logits
            
        probabilities = F.softmax(logits, dim=-1)
        predictions = torch.argmax(probabilities, dim=-1)
        
        # Calculate entropy (lower entropy = higher confidence)
        entropy_values = -torch.sum(probabilities * torch.log(probabilities + 1e-8), dim=-1)
        
        # Convert entropy to confidence (normalize by log(num_classes))
        num_classes = probabilities.shape[-1]
        max_entropy = np.log(num_classes)
        confidence = 1.0 - (entropy_values / max_entropy)
        
        return predictions, confidence


class MonteCarloDropoutEstimator(BaseConfidenceEstimator):
    """Confidence estimation using Monte Carlo Dropout."""
    
    def estimate_confidence(
        self, 
        model: nn.Module, 
        inputs: Dict[str, torch.Tensor]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Estimate confidence using Monte Carlo Dropout."""
        # Enable dropout during inference
        model.train()
        
        predictions_list = []
        
        # Perform multiple forward passes with dropout
        for _ in range(self.config.monte_carlo_samples):
            with torch.no_grad():
                outputs = model(**inputs)
                logits = outputs.logits
                probabilities = F.softmax(logits, dim=-1)
                predictions_list.append(probabilities)
        
        # Stack predictions
        all_predictions = torch.stack(predictions_list)  # [samples, batch, classes]
        
        # Calculate mean and variance
        mean_predictions = torch.mean(all_predictions, dim=0)
        variance_predictions = torch.var(all_predictions, dim=0)
        
        # Get final predictions
        final_predictions = torch.argmax(mean_predictions, dim=-1)
        
        # Calculate confidence based on variance (lower variance = higher confidence)
        # Use the variance of the predicted class
        predicted_class_variance = torch.gather(
            variance_predictions, 
            1, 
            final_predictions.unsqueeze(1)
        ).squeeze(1)
        
        # Convert variance to confidence
        confidence = 1.0 / (1.0 + predicted_class_variance)
        
        return final_predictions, confidence


class TemperatureScaling(nn.Module):
    """Temperature scaling for model calibration."""
    
    def __init__(self):
        super().__init__()
        self.temperature = nn.Parameter(torch.ones(1))
    
    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        """Apply temperature scaling to logits."""
        return logits / self.temperature


class CalibratedConfidenceEstimator(BaseConfidenceEstimator):
    """Confidence estimator with temperature scaling calibration."""
    
    def __init__(self, config: ConfidenceConfig):
        super().__init__(config)
        self.temperature_scaler = TemperatureScaling()
        self.is_calibrated = False
    
    def calibrate(
        self, 
        model: nn.Module, 
        calibration_loader: torch.utils.data.DataLoader
    ):
        """Calibrate the temperature parameter using validation data."""
        model.eval()
        self.temperature_scaler.train()
        
        # Collect logits and labels
        all_logits = []
        all_labels = []
        
        with torch.no_grad():
            for batch in calibration_loader:
                inputs = {k: v.to(model.device) for k, v in batch.items() if k != 'labels'}
                labels = batch['labels'].to(model.device)
                
                outputs = model(**inputs)
                all_logits.append(outputs.logits)
                all_labels.append(labels)
        
        all_logits = torch.cat(all_logits)
        all_labels = torch.cat(all_labels)
        
        # Optimize temperature
        optimizer = torch.optim.LBFGS([self.temperature_scaler.temperature], lr=0.01, max_iter=50)
        
        def eval_loss():
            optimizer.zero_grad()
            scaled_logits = self.temperature_scaler(all_logits)
            loss = F.cross_entropy(scaled_logits, all_labels)
            loss.backward()
            return loss
        
        optimizer.step(eval_loss)
        self.is_calibrated = True
        
        logger.info(f"Temperature scaling calibrated with T={self.temperature_scaler.temperature.item():.3f}")
    
    def estimate_confidence(
        self, 
        model: nn.Module, 
        inputs: Dict[str, torch.Tensor]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Estimate confidence with temperature scaling."""
        model.eval()
        
        with torch.no_grad():
            outputs = model(**inputs)
            logits = outputs.logits
            
            # Apply temperature scaling if calibrated
            if self.is_calibrated:
                logits = self.temperature_scaler(logits)
            
        probabilities = F.softmax(logits, dim=-1)
        confidence, predictions = torch.max(probabilities, dim=-1)
        
        return predictions, confidence


class ConfidenceEstimator:
    """
    Main confidence estimator that combines multiple estimation methods.
    
    This class provides a unified interface for different confidence estimation
    techniques and handles the decision logic for when to escalate to the teacher.
    """
    
    def __init__(self, config: ConfidenceConfig):
        self.config = config
        self.estimator = self._create_estimator()
        self.calibration_stats = {}
    
    def _create_estimator(self) -> BaseConfidenceEstimator:
        """Create the appropriate confidence estimator based on config."""
        if self.config.method == "max_probability":
            return MaxProbabilityEstimator(self.config)
        elif self.config.method == "entropy":
            return EntropyBasedEstimator(self.config)
        elif self.config.method == "monte_carlo":
            return MonteCarloDropoutEstimator(self.config)
        elif self.config.method == "calibrated":
            return CalibratedConfidenceEstimator(self.config)
        else:
            logger.warning(f"Unknown method {self.config.method}, using max_probability")
            return MaxProbabilityEstimator(self.config)
    
    def should_escalate(
        self, 
        model: nn.Module, 
        inputs: Dict[str, torch.Tensor]
    ) -> Tuple[List[bool], torch.Tensor, torch.Tensor]:
        """
        Determine which samples should be escalated to the teacher model.
        
        Args:
            model: Student model
            inputs: Input tensors
            
        Returns:
            Tuple of (escalation_mask, predictions, confidence_scores)
        """
        predictions, confidence_scores = self.estimator.estimate_confidence(model, inputs)
        
        # Determine which samples need escalation
        escalation_mask = (confidence_scores < self.config.threshold).cpu().tolist()
        
        return escalation_mask, predictions, confidence_scores
    
    def get_confidence_statistics(
        self, 
        confidence_scores: torch.Tensor
    ) -> Dict[str, float]:
        """Get statistical summary of confidence scores."""
        confidence_np = confidence_scores.cpu().numpy()
        
        return {
            "mean": float(np.mean(confidence_np)),
            "std": float(np.std(confidence_np)),
            "min": float(np.min(confidence_np)),
            "max": float(np.max(confidence_np)),
            "median": float(np.median(confidence_np)),
            "q25": float(np.percentile(confidence_np, 25)),
            "q75": float(np.percentile(confidence_np, 75)),
            "below_threshold": float(np.mean(confidence_np < self.config.threshold))
        }
    
    def update_calibration_stats(
        self, 
        confidence_scores: torch.Tensor, 
        correct_predictions: torch.Tensor
    ):
        """Update calibration statistics for monitoring."""
        confidence_np = confidence_scores.cpu().numpy()
        correct_np = correct_predictions.cpu().numpy().astype(float)
        
        # Bin confidence scores and calculate accuracy per bin
        bins = np.linspace(0, 1, 11)  # 10 bins
        bin_indices = np.digitize(confidence_np, bins) - 1
        bin_indices = np.clip(bin_indices, 0, len(bins) - 2)
        
        bin_stats = {}
        for i in range(len(bins) - 1):
            mask = bin_indices == i
            if np.sum(mask) > 0:
                bin_stats[f"bin_{i}"] = {
                    "count": int(np.sum(mask)),
                    "avg_confidence": float(np.mean(confidence_np[mask])),
                    "accuracy": float(np.mean(correct_np[mask])),
                    "bin_range": (float(bins[i]), float(bins[i + 1]))
                }
        
        self.calibration_stats = bin_stats
    
    def get_calibration_error(self) -> float:
        """Calculate Expected Calibration Error (ECE)."""
        if not self.calibration_stats:
            return 0.0
        
        total_samples = sum(stats["count"] for stats in self.calibration_stats.values())
        if total_samples == 0:
            return 0.0
        
        ece = 0.0
        for stats in self.calibration_stats.values():
            bin_weight = stats["count"] / total_samples
            calibration_gap = abs(stats["avg_confidence"] - stats["accuracy"])
            ece += bin_weight * calibration_gap
        
        return ece


# TODO: Implement advanced confidence estimation techniques
# - Implement Deep Ensembles for uncertainty estimation
# - Add support for evidential deep learning
# - Implement Bayesian neural networks
# - Add conformal prediction methods
# - Implement gradient-based uncertainty measures
# - Add support for out-of-distribution detection