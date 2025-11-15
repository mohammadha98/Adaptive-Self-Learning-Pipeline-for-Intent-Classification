"""
Confidence Gating Module for Adaptive Self-Learning Framework.

This module implements the confidence-based escalation logic that determines
when to escalate predictions from the student model to the teacher model.
"""

from typing import Dict, List, Tuple, Optional, Union, Any, Callable
import logging
from dataclasses import dataclass, field
from enum import Enum
import numpy as np
import torch
from collections import deque, defaultdict
import time

logger = logging.getLogger(__name__)


class EscalationDecision(Enum):
    """Enumeration for escalation decisions."""
    USE_STUDENT = "use_student"
    ESCALATE_TO_TEACHER = "escalate_to_teacher"
    UNCERTAIN = "uncertain"


@dataclass
class ConfidenceGatingConfig:
    """Configuration for confidence gating logic."""
    # Basic thresholds
    confidence_threshold: float = 0.75  # τ in the paper
    teacher_escalation_threshold: float = 0.8
    uncertainty_threshold: float = 0.5
    
    # Adaptive thresholds
    enable_adaptive_thresholds: bool = True
    adaptation_window_size: int = 100
    adaptation_rate: float = 0.01
    min_threshold: float = 0.3
    max_threshold: float = 0.95
    
    # Multi-criteria gating
    use_entropy_gating: bool = True
    entropy_threshold: float = 1.5
    use_variance_gating: bool = True
    variance_threshold: float = 0.1
    
    # Temporal considerations
    use_temporal_smoothing: bool = True
    smoothing_window_size: int = 5
    temporal_weight_decay: float = 0.9
    
    # Cost-aware gating
    enable_cost_aware_gating: bool = True
    teacher_cost_multiplier: float = 10.0  # Teacher is 10x more expensive
    cost_budget_per_hour: float = 100.0
    
    # Performance tracking
    track_escalation_performance: bool = True
    performance_window_size: int = 200
    
    # Fallback strategies
    max_consecutive_escalations: int = 5
    escalation_cooldown_seconds: float = 1.0


@dataclass
class GatingDecision:
    """Result of confidence gating decision."""
    decision: EscalationDecision
    confidence_score: float
    escalation_reason: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)


@dataclass
class EscalationStats:
    """Statistics for escalation performance tracking."""
    total_predictions: int = 0
    student_predictions: int = 0
    teacher_escalations: int = 0
    escalation_rate: float = 0.0
    
    # Performance metrics
    student_accuracy: float = 0.0
    teacher_accuracy: float = 0.0
    overall_accuracy: float = 0.0
    
    # Cost metrics
    total_cost: float = 0.0
    cost_per_prediction: float = 0.0
    
    # Timing metrics
    avg_student_latency: float = 0.0
    avg_teacher_latency: float = 0.0
    
    def update_stats(self):
        """Update derived statistics."""
        if self.total_predictions > 0:
            self.escalation_rate = self.teacher_escalations / self.total_predictions
            self.cost_per_prediction = self.total_cost / self.total_predictions


class ConfidenceGate:
    """
    Main confidence gating class implementing escalation logic.
    
    This class determines when to escalate predictions from the student model
    to the teacher model based on confidence scores and other criteria.
    """
    
    def __init__(self, config: ConfidenceGatingConfig):
        self.config = config
        
        # Adaptive threshold tracking
        self.current_threshold = config.confidence_threshold
        self.threshold_history = deque(maxlen=config.adaptation_window_size)
        self.performance_history = deque(maxlen=config.performance_window_size)
        
        # Temporal smoothing
        self.confidence_history = deque(maxlen=config.smoothing_window_size)
        
        # Cost tracking
        self.cost_tracker = {
            "current_hour_cost": 0.0,
            "hour_start_time": time.time(),
            "total_cost": 0.0
        }
        
        # Escalation tracking
        self.escalation_tracker = {
            "consecutive_escalations": 0,
            "last_escalation_time": 0.0,
            "recent_decisions": deque(maxlen=10)
        }
        
        # Performance statistics
        self.stats = EscalationStats()
        
        # Decision history for analysis
        self.decision_history = deque(maxlen=1000)
        
        logger.info("ConfidenceGate initialized")
    
    def should_escalate(
        self,
        confidence_score: float,
        prediction_logits: Optional[torch.Tensor] = None,
        prediction_probabilities: Optional[torch.Tensor] = None,
        context: Optional[Dict[str, Any]] = None
    ) -> GatingDecision:
        """
        Determine whether to escalate prediction to teacher model.
        
        Args:
            confidence_score: Primary confidence score from student model
            prediction_logits: Raw logits from model (optional)
            prediction_probabilities: Softmax probabilities (optional)
            context: Additional context for decision making
            
        Returns:
            GatingDecision with escalation decision and reasoning
        """
        context = context or {}
        
        # Initialize decision metadata
        decision_metadata = {
            "raw_confidence": confidence_score,
            "threshold_used": self.current_threshold,
            "timestamp": time.time()
        }
        
        # Check basic confidence threshold
        if confidence_score < self.current_threshold:
            decision = self._make_escalation_decision(
                confidence_score=confidence_score,
                reason="low_confidence",
                prediction_logits=prediction_logits,
                prediction_probabilities=prediction_probabilities,
                context=context,
                metadata=decision_metadata
            )
        else:
            decision = self._make_student_decision(
                confidence_score=confidence_score,
                reason="high_confidence",
                metadata=decision_metadata
            )
        
        # Apply additional gating criteria
        decision = self._apply_additional_criteria(
            decision=decision,
            prediction_logits=prediction_logits,
            prediction_probabilities=prediction_probabilities,
            context=context
        )
        
        # Apply cost and temporal constraints
        decision = self._apply_constraints(decision, context)
        
        # Update tracking and statistics
        self._update_tracking(decision)
        
        # Store decision for analysis
        self.decision_history.append(decision)
        
        return decision
    
    def _make_escalation_decision(
        self,
        confidence_score: float,
        reason: str,
        prediction_logits: Optional[torch.Tensor] = None,
        prediction_probabilities: Optional[torch.Tensor] = None,
        context: Optional[Dict[str, Any]] = None,
        metadata: Optional[Dict[str, Any]] = None
    ) -> GatingDecision:
        """Create escalation decision."""
        metadata = metadata or {}
        
        # Add escalation-specific metadata
        metadata.update({
            "escalation_reason": reason,
            "confidence_gap": self.current_threshold - confidence_score
        })
        
        return GatingDecision(
            decision=EscalationDecision.ESCALATE_TO_TEACHER,
            confidence_score=confidence_score,
            escalation_reason=reason,
            metadata=metadata
        )
    
    def _make_student_decision(
        self,
        confidence_score: float,
        reason: str,
        metadata: Optional[Dict[str, Any]] = None
    ) -> GatingDecision:
        """Create student decision."""
        metadata = metadata or {}
        
        # Add student-specific metadata
        metadata.update({
            "student_reason": reason,
            "confidence_surplus": confidence_score - self.current_threshold
        })
        
        return GatingDecision(
            decision=EscalationDecision.USE_STUDENT,
            confidence_score=confidence_score,
            escalation_reason=reason,
            metadata=metadata
        )
    
    def _apply_additional_criteria(
        self,
        decision: GatingDecision,
        prediction_logits: Optional[torch.Tensor] = None,
        prediction_probabilities: Optional[torch.Tensor] = None,
        context: Optional[Dict[str, Any]] = None
    ) -> GatingDecision:
        """Apply additional gating criteria beyond basic confidence."""
        
        # Skip if already decided to escalate
        if decision.decision == EscalationDecision.ESCALATE_TO_TEACHER:
            return decision
        
        # Entropy-based gating
        if self.config.use_entropy_gating and prediction_probabilities is not None:
            entropy = self._calculate_entropy(prediction_probabilities)
            decision.metadata["entropy"] = entropy
            
            if entropy > self.config.entropy_threshold:
                decision.decision = EscalationDecision.ESCALATE_TO_TEACHER
                decision.escalation_reason = "high_entropy"
                decision.metadata["entropy_threshold_exceeded"] = True
                return decision
        
        # Variance-based gating (for ensemble models or MC dropout)
        if self.config.use_variance_gating and "prediction_variance" in (context or {}):
            variance = context["prediction_variance"]
            decision.metadata["prediction_variance"] = variance
            
            if variance > self.config.variance_threshold:
                decision.decision = EscalationDecision.ESCALATE_TO_TEACHER
                decision.escalation_reason = "high_variance"
                decision.metadata["variance_threshold_exceeded"] = True
                return decision
        
        # Temporal smoothing
        if self.config.use_temporal_smoothing:
            smoothed_confidence = self._apply_temporal_smoothing(decision.confidence_score)
            decision.metadata["smoothed_confidence"] = smoothed_confidence
            
            if smoothed_confidence < self.current_threshold:
                decision.decision = EscalationDecision.ESCALATE_TO_TEACHER
                decision.escalation_reason = "temporal_smoothing"
                decision.metadata["smoothing_triggered"] = True
                return decision
        
        return decision
    
    def _apply_constraints(
        self,
        decision: GatingDecision,
        context: Optional[Dict[str, Any]] = None
    ) -> GatingDecision:
        """Apply cost and temporal constraints to the decision."""
        
        # Skip constraints for student decisions
        if decision.decision == EscalationDecision.USE_STUDENT:
            return decision
        
        # Cost-aware gating
        if self.config.enable_cost_aware_gating:
            if self._is_over_cost_budget():
                decision.decision = EscalationDecision.USE_STUDENT
                decision.escalation_reason = "cost_budget_exceeded"
                decision.metadata["cost_constraint_applied"] = True
                return decision
        
        # Consecutive escalation limit
        if self.escalation_tracker["consecutive_escalations"] >= self.config.max_consecutive_escalations:
            decision.decision = EscalationDecision.USE_STUDENT
            decision.escalation_reason = "max_consecutive_escalations"
            decision.metadata["escalation_limit_reached"] = True
            return decision
        
        # Escalation cooldown
        time_since_last = time.time() - self.escalation_tracker["last_escalation_time"]
        if time_since_last < self.config.escalation_cooldown_seconds:
            decision.decision = EscalationDecision.USE_STUDENT
            decision.escalation_reason = "escalation_cooldown"
            decision.metadata["cooldown_active"] = True
            return decision
        
        return decision
    
    def _calculate_entropy(self, probabilities: torch.Tensor) -> float:
        """Calculate entropy of prediction probabilities."""
        # Ensure probabilities are normalized
        probs = torch.softmax(probabilities, dim=-1)
        
        # Calculate entropy: H = -sum(p * log(p))
        log_probs = torch.log(probs + 1e-8)  # Add small epsilon for numerical stability
        entropy = -torch.sum(probs * log_probs).item()
        
        return entropy
    
    def _apply_temporal_smoothing(self, current_confidence: float) -> float:
        """Apply temporal smoothing to confidence scores."""
        self.confidence_history.append(current_confidence)
        
        if len(self.confidence_history) < 2:
            return current_confidence
        
        # Weighted average with exponential decay
        weights = [self.config.temporal_weight_decay ** i for i in range(len(self.confidence_history))]
        weights.reverse()  # Most recent gets highest weight
        
        weighted_sum = sum(conf * weight for conf, weight in zip(self.confidence_history, weights))
        weight_sum = sum(weights)
        
        smoothed_confidence = weighted_sum / weight_sum
        return smoothed_confidence
    
    def _is_over_cost_budget(self) -> bool:
        """Check if current cost exceeds budget."""
        current_time = time.time()
        
        # Reset hourly cost if hour has passed
        if current_time - self.cost_tracker["hour_start_time"] > 3600:
            self.cost_tracker["current_hour_cost"] = 0.0
            self.cost_tracker["hour_start_time"] = current_time
        
        return self.cost_tracker["current_hour_cost"] >= self.config.cost_budget_per_hour
    
    def _update_tracking(self, decision: GatingDecision):
        """Update internal tracking based on decision."""
        # Update escalation tracking
        if decision.decision == EscalationDecision.ESCALATE_TO_TEACHER:
            self.escalation_tracker["consecutive_escalations"] += 1
            self.escalation_tracker["last_escalation_time"] = time.time()
            
            # Update cost tracking
            teacher_cost = self.config.teacher_cost_multiplier
            self.cost_tracker["current_hour_cost"] += teacher_cost
            self.cost_tracker["total_cost"] += teacher_cost
            
            # Update statistics
            self.stats.teacher_escalations += 1
        else:
            self.escalation_tracker["consecutive_escalations"] = 0
            self.stats.student_predictions += 1
        
        # Update general statistics
        self.stats.total_predictions += 1
        self.stats.total_cost = self.cost_tracker["total_cost"]
        self.stats.update_stats()
        
        # Store recent decision
        self.escalation_tracker["recent_decisions"].append(decision.decision)
    
    def update_performance_feedback(
        self,
        decision: GatingDecision,
        actual_label: str,
        predicted_label: str,
        is_correct: bool
    ):
        """
        Update performance tracking with feedback.
        
        Args:
            decision: Original gating decision
            actual_label: Ground truth label
            predicted_label: Model prediction
            is_correct: Whether prediction was correct
        """
        performance_record = {
            "decision": decision.decision,
            "confidence": decision.confidence_score,
            "is_correct": is_correct,
            "timestamp": time.time()
        }
        
        self.performance_history.append(performance_record)
        
        # Update accuracy statistics
        if decision.decision == EscalationDecision.USE_STUDENT:
            student_correct = sum(1 for r in self.performance_history 
                                if r["decision"] == EscalationDecision.USE_STUDENT and r["is_correct"])
            student_total = sum(1 for r in self.performance_history 
                              if r["decision"] == EscalationDecision.USE_STUDENT)
            self.stats.student_accuracy = student_correct / student_total if student_total > 0 else 0.0
        
        elif decision.decision == EscalationDecision.ESCALATE_TO_TEACHER:
            teacher_correct = sum(1 for r in self.performance_history 
                                if r["decision"] == EscalationDecision.ESCALATE_TO_TEACHER and r["is_correct"])
            teacher_total = sum(1 for r in self.performance_history 
                              if r["decision"] == EscalationDecision.ESCALATE_TO_TEACHER)
            self.stats.teacher_accuracy = teacher_correct / teacher_total if teacher_total > 0 else 0.0
        
        # Update overall accuracy
        total_correct = sum(1 for r in self.performance_history if r["is_correct"])
        total_predictions = len(self.performance_history)
        self.stats.overall_accuracy = total_correct / total_predictions if total_predictions > 0 else 0.0
        
        # Adaptive threshold adjustment
        if self.config.enable_adaptive_thresholds:
            self._adapt_threshold(performance_record)
    
    def _adapt_threshold(self, performance_record: Dict[str, Any]):
        """Adapt confidence threshold based on performance feedback."""
        # Simple adaptation strategy: increase threshold if student is performing well,
        # decrease if teacher escalations are performing better
        
        if len(self.performance_history) < self.config.adaptation_window_size:
            return
        
        recent_performance = list(self.performance_history)[-self.config.adaptation_window_size:]
        
        # Calculate performance by decision type
        student_performance = [r for r in recent_performance if r["decision"] == EscalationDecision.USE_STUDENT]
        teacher_performance = [r for r in recent_performance if r["decision"] == EscalationDecision.ESCALATE_TO_TEACHER]
        
        if len(student_performance) > 0 and len(teacher_performance) > 0:
            student_acc = sum(r["is_correct"] for r in student_performance) / len(student_performance)
            teacher_acc = sum(r["is_correct"] for r in teacher_performance) / len(teacher_performance)
            
            # Adjust threshold based on relative performance
            if student_acc > teacher_acc:
                # Student is doing well, can lower threshold (use student more)
                adjustment = -self.config.adaptation_rate
            else:
                # Teacher is doing better, raise threshold (escalate more)
                adjustment = self.config.adaptation_rate
            
            # Apply adjustment with bounds
            new_threshold = self.current_threshold + adjustment
            self.current_threshold = np.clip(
                new_threshold,
                self.config.min_threshold,
                self.config.max_threshold
            )
            
            self.threshold_history.append(self.current_threshold)
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get comprehensive gating statistics."""
        stats_dict = {
            "escalation_stats": {
                "total_predictions": self.stats.total_predictions,
                "student_predictions": self.stats.student_predictions,
                "teacher_escalations": self.stats.teacher_escalations,
                "escalation_rate": self.stats.escalation_rate,
            },
            "performance_stats": {
                "student_accuracy": self.stats.student_accuracy,
                "teacher_accuracy": self.stats.teacher_accuracy,
                "overall_accuracy": self.stats.overall_accuracy,
            },
            "cost_stats": {
                "total_cost": self.stats.total_cost,
                "cost_per_prediction": self.stats.cost_per_prediction,
                "current_hour_cost": self.cost_tracker["current_hour_cost"],
            },
            "threshold_stats": {
                "current_threshold": self.current_threshold,
                "original_threshold": self.config.confidence_threshold,
                "threshold_adaptation_enabled": self.config.enable_adaptive_thresholds,
            },
            "recent_decisions": list(self.escalation_tracker["recent_decisions"]),
            "consecutive_escalations": self.escalation_tracker["consecutive_escalations"],
        }
        
        return stats_dict
    
    def reset_statistics(self):
        """Reset all statistics and tracking."""
        self.stats = EscalationStats()
        self.performance_history.clear()
        self.decision_history.clear()
        self.confidence_history.clear()
        self.threshold_history.clear()
        
        self.escalation_tracker = {
            "consecutive_escalations": 0,
            "last_escalation_time": 0.0,
            "recent_decisions": deque(maxlen=10)
        }
        
        self.cost_tracker = {
            "current_hour_cost": 0.0,
            "hour_start_time": time.time(),
            "total_cost": 0.0
        }
        
        self.current_threshold = self.config.confidence_threshold
        
        logger.info("Confidence gating statistics reset")


class MultiCriteriaGate(ConfidenceGate):
    """
    Extended confidence gate with multiple criteria for escalation decisions.
    
    This class implements more sophisticated gating logic including:
    - Multiple confidence estimators
    - Contextual information
    - Learning-based threshold adaptation
    """
    
    def __init__(self, config: ConfidenceGatingConfig):
        super().__init__(config)
        
        # Multiple criteria tracking
        self.criteria_weights = {
            "confidence": 0.4,
            "entropy": 0.3,
            "variance": 0.2,
            "temporal": 0.1
        }
        
        # Contextual factors
        self.context_factors = {
            "time_of_day": 0.0,
            "user_type": 0.0,
            "conversation_length": 0.0,
            "domain_complexity": 0.0
        }
    
    def should_escalate_multi_criteria(
        self,
        confidence_scores: Dict[str, float],
        prediction_logits: Optional[torch.Tensor] = None,
        prediction_probabilities: Optional[torch.Tensor] = None,
        context: Optional[Dict[str, Any]] = None
    ) -> GatingDecision:
        """
        Multi-criteria escalation decision.
        
        Args:
            confidence_scores: Dictionary of different confidence scores
            prediction_logits: Raw model logits
            prediction_probabilities: Softmax probabilities
            context: Additional context information
            
        Returns:
            GatingDecision with detailed reasoning
        """
        context = context or {}
        
        # Calculate weighted confidence score
        weighted_confidence = self._calculate_weighted_confidence(confidence_scores)
        
        # Apply contextual adjustments
        adjusted_confidence = self._apply_contextual_adjustments(weighted_confidence, context)
        
        # Make decision based on adjusted confidence
        decision = self.should_escalate(
            confidence_score=adjusted_confidence,
            prediction_logits=prediction_logits,
            prediction_probabilities=prediction_probabilities,
            context=context
        )
        
        # Add multi-criteria metadata
        decision.metadata.update({
            "original_confidences": confidence_scores,
            "weighted_confidence": weighted_confidence,
            "adjusted_confidence": adjusted_confidence,
            "criteria_weights": self.criteria_weights.copy(),
            "context_factors": context
        })
        
        return decision
    
    def _calculate_weighted_confidence(self, confidence_scores: Dict[str, float]) -> float:
        """Calculate weighted confidence from multiple scores."""
        weighted_sum = 0.0
        total_weight = 0.0
        
        for criterion, score in confidence_scores.items():
            if criterion in self.criteria_weights:
                weight = self.criteria_weights[criterion]
                weighted_sum += score * weight
                total_weight += weight
        
        return weighted_sum / total_weight if total_weight > 0 else 0.0
    
    def _apply_contextual_adjustments(
        self,
        confidence: float,
        context: Dict[str, Any]
    ) -> float:
        """Apply contextual adjustments to confidence score."""
        adjusted_confidence = confidence
        
        # Time-based adjustments (e.g., lower confidence during peak hours)
        if "time_of_day" in context:
            time_factor = self._get_time_factor(context["time_of_day"])
            adjusted_confidence *= time_factor
        
        # User type adjustments (e.g., higher threshold for VIP users)
        if "user_type" in context:
            user_factor = self._get_user_factor(context["user_type"])
            adjusted_confidence *= user_factor
        
        # Conversation complexity adjustments
        if "conversation_length" in context:
            complexity_factor = self._get_complexity_factor(context["conversation_length"])
            adjusted_confidence *= complexity_factor
        
        return np.clip(adjusted_confidence, 0.0, 1.0)
    
    def _get_time_factor(self, time_of_day: int) -> float:
        """Get time-based adjustment factor."""
        # Lower confidence during peak hours (9-17)
        if 9 <= time_of_day <= 17:
            return 0.95
        else:
            return 1.0
    
    def _get_user_factor(self, user_type: str) -> float:
        """Get user-type based adjustment factor."""
        user_factors = {
            "vip": 0.9,      # Higher threshold for VIP users
            "premium": 0.95,
            "standard": 1.0,
            "trial": 1.05    # Lower threshold for trial users
        }
        return user_factors.get(user_type, 1.0)
    
    def _get_complexity_factor(self, conversation_length: int) -> float:
        """Get complexity-based adjustment factor."""
        # Longer conversations might need more careful handling
        if conversation_length > 10:
            return 0.9
        elif conversation_length > 5:
            return 0.95
        else:
            return 1.0