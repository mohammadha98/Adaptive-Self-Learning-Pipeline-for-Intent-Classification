"""
Metrics and Evaluation Utilities for Adaptive Self-Learning Framework.

This module provides comprehensive metrics tracking, evaluation utilities,
and performance monitoring for the adaptive intent classification system.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Any, Optional, Tuple, Union
from dataclasses import dataclass, field, asdict
from collections import defaultdict, Counter
import time
from datetime import datetime, timedelta
import json
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support, confusion_matrix,
    classification_report, roc_auc_score, average_precision_score
)
from sklearn.calibration import calibration_curve
import warnings


@dataclass
class MetricsConfig:
    """Configuration for metrics tracking."""
    # Basic settings
    track_per_class_metrics: bool = True
    track_confidence_metrics: bool = True
    track_temporal_metrics: bool = True
    track_cost_metrics: bool = True
    
    # Confidence calibration
    enable_calibration_tracking: bool = True
    calibration_bins: int = 10
    
    # Performance tracking
    track_latency: bool = True
    track_throughput: bool = True
    latency_percentiles: List[float] = field(default_factory=lambda: [50, 90, 95, 99])
    
    # Temporal analysis
    temporal_window_hours: int = 24
    temporal_granularity: str = "hour"  # "minute", "hour", "day"
    
    # Cost tracking
    teacher_cost_per_request: float = 0.01  # USD
    student_cost_per_request: float = 0.0001  # USD
    
    # Reporting
    auto_generate_reports: bool = True
    report_frequency_hours: int = 6
    save_detailed_logs: bool = True


@dataclass
class PredictionMetrics:
    """Metrics for a single prediction."""
    timestamp: datetime
    text: str
    true_intent: Optional[str]
    predicted_intent: str
    confidence: float
    model_used: str  # "student" or "teacher"
    processing_time_ms: float
    escalation_reason: Optional[str] = None
    cost: float = 0.0
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "timestamp": self.timestamp.isoformat(),
            "text": self.text,
            "true_intent": self.true_intent,
            "predicted_intent": self.predicted_intent,
            "confidence": self.confidence,
            "model_used": self.model_used,
            "processing_time_ms": self.processing_time_ms,
            "escalation_reason": self.escalation_reason,
            "cost": self.cost
        }


@dataclass
class ClassificationMetrics:
    """Comprehensive classification metrics."""
    # Basic metrics
    accuracy: float
    precision: float
    recall: float
    f1_score: float
    
    # Per-class metrics
    per_class_precision: Dict[str, float]
    per_class_recall: Dict[str, float]
    per_class_f1: Dict[str, float]
    per_class_support: Dict[str, int]
    
    # Confidence metrics
    avg_confidence: float
    confidence_accuracy_correlation: float
    calibration_error: float
    
    # Model usage metrics
    student_usage_rate: float
    teacher_usage_rate: float
    escalation_rate: float
    
    # Performance metrics
    avg_latency_ms: float
    throughput_per_second: float
    
    # Cost metrics
    total_cost: float
    cost_per_prediction: float
    cost_savings_vs_teacher_only: float
    
    # Sample counts
    total_samples: int
    correct_predictions: int
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return asdict(self)


class ConfidenceCalibration:
    """Utilities for confidence calibration analysis."""
    
    def __init__(self, n_bins: int = 10):
        self.n_bins = n_bins
    
    def compute_calibration_metrics(
        self,
        y_true: np.ndarray,
        y_prob: np.ndarray,
        y_pred: np.ndarray
    ) -> Dict[str, float]:
        """
        Compute confidence calibration metrics.
        
        Args:
            y_true: True labels (binary)
            y_prob: Predicted probabilities
            y_pred: Predicted labels (binary)
            
        Returns:
            Dictionary of calibration metrics
        """
        # Expected Calibration Error (ECE)
        ece = self._compute_ece(y_true, y_prob)
        
        # Maximum Calibration Error (MCE)
        mce = self._compute_mce(y_true, y_prob)
        
        # Brier Score
        brier_score = np.mean((y_prob - y_true) ** 2)
        
        # Reliability diagram data
        fraction_of_positives, mean_predicted_value = calibration_curve(
            y_true, y_prob, n_bins=self.n_bins
        )
        
        return {
            "expected_calibration_error": ece,
            "maximum_calibration_error": mce,
            "brier_score": brier_score,
            "fraction_of_positives": fraction_of_positives.tolist(),
            "mean_predicted_value": mean_predicted_value.tolist()
        }
    
    def _compute_ece(self, y_true: np.ndarray, y_prob: np.ndarray) -> float:
        """Compute Expected Calibration Error."""
        bin_boundaries = np.linspace(0, 1, self.n_bins + 1)
        bin_lowers = bin_boundaries[:-1]
        bin_uppers = bin_boundaries[1:]
        
        ece = 0
        for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
            in_bin = (y_prob > bin_lower) & (y_prob <= bin_upper)
            prop_in_bin = in_bin.mean()
            
            if prop_in_bin > 0:
                accuracy_in_bin = y_true[in_bin].mean()
                avg_confidence_in_bin = y_prob[in_bin].mean()
                ece += np.abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin
        
        return ece
    
    def _compute_mce(self, y_true: np.ndarray, y_prob: np.ndarray) -> float:
        """Compute Maximum Calibration Error."""
        bin_boundaries = np.linspace(0, 1, self.n_bins + 1)
        bin_lowers = bin_boundaries[:-1]
        bin_uppers = bin_boundaries[1:]
        
        mce = 0
        for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
            in_bin = (y_prob > bin_lower) & (y_prob <= bin_upper)
            
            if in_bin.sum() > 0:
                accuracy_in_bin = y_true[in_bin].mean()
                avg_confidence_in_bin = y_prob[in_bin].mean()
                mce = max(mce, np.abs(avg_confidence_in_bin - accuracy_in_bin))
        
        return mce


class PerformanceTracker:
    """Track performance metrics over time."""
    
    def __init__(self, config: MetricsConfig):
        self.config = config
        self.latencies: List[float] = []
        self.timestamps: List[datetime] = []
        self.throughput_windows: List[Tuple[datetime, int]] = []
        
    def record_latency(self, latency_ms: float):
        """Record a latency measurement."""
        if self.config.track_latency:
            self.latencies.append(latency_ms)
            self.timestamps.append(datetime.now())
    
    def record_throughput_window(self, window_start: datetime, request_count: int):
        """Record throughput for a time window."""
        if self.config.track_throughput:
            self.throughput_windows.append((window_start, request_count))
    
    def get_latency_stats(self) -> Dict[str, float]:
        """Get latency statistics."""
        if not self.latencies:
            return {}
        
        latencies = np.array(self.latencies)
        stats = {
            "mean_latency_ms": float(np.mean(latencies)),
            "median_latency_ms": float(np.median(latencies)),
            "std_latency_ms": float(np.std(latencies)),
            "min_latency_ms": float(np.min(latencies)),
            "max_latency_ms": float(np.max(latencies))
        }
        
        # Add percentiles
        for percentile in self.config.latency_percentiles:
            stats[f"p{percentile}_latency_ms"] = float(np.percentile(latencies, percentile))
        
        return stats
    
    def get_throughput_stats(self) -> Dict[str, float]:
        """Get throughput statistics."""
        if not self.throughput_windows:
            return {}
        
        throughputs = [count for _, count in self.throughput_windows]
        return {
            "mean_throughput_per_second": float(np.mean(throughputs)),
            "median_throughput_per_second": float(np.median(throughputs)),
            "max_throughput_per_second": float(np.max(throughputs)),
            "min_throughput_per_second": float(np.min(throughputs))
        }


class MetricsCollector:
    """Main metrics collection and analysis class."""
    
    def __init__(self, config: MetricsConfig):
        self.config = config
        self.predictions: List[PredictionMetrics] = []
        self.performance_tracker = PerformanceTracker(config)
        self.calibration = ConfidenceCalibration(config.calibration_bins)
        
        # Temporal tracking
        self.hourly_stats: Dict[str, List] = defaultdict(list)
        self.daily_stats: Dict[str, List] = defaultdict(list)
        
        # Cost tracking
        self.total_cost = 0.0
        self.student_requests = 0
        self.teacher_requests = 0
        
    def record_prediction(self, prediction: PredictionMetrics):
        """Record a prediction for metrics tracking."""
        # Calculate cost
        if prediction.model_used == "teacher":
            prediction.cost = self.config.teacher_cost_per_request
            self.teacher_requests += 1
        else:
            prediction.cost = self.config.student_cost_per_request
            self.student_requests += 1
        
        self.total_cost += prediction.cost
        
        # Store prediction
        self.predictions.append(prediction)
        
        # Record performance metrics
        self.performance_tracker.record_latency(prediction.processing_time_ms)
        
        # Update temporal stats
        if self.config.track_temporal_metrics:
            self._update_temporal_stats(prediction)
    
    def _update_temporal_stats(self, prediction: PredictionMetrics):
        """Update temporal statistics."""
        timestamp = prediction.timestamp
        hour_key = timestamp.strftime("%Y-%m-%d-%H")
        day_key = timestamp.strftime("%Y-%m-%d")
        
        self.hourly_stats[hour_key].append(prediction)
        self.daily_stats[day_key].append(prediction)
    
    def compute_classification_metrics(
        self,
        time_window_hours: Optional[int] = None
    ) -> ClassificationMetrics:
        """
        Compute comprehensive classification metrics.
        
        Args:
            time_window_hours: If specified, only consider predictions within this time window
            
        Returns:
            ClassificationMetrics object
        """
        # Filter predictions by time window if specified
        predictions = self._filter_predictions_by_time(time_window_hours)
        
        if not predictions:
            raise ValueError("No predictions available for metrics computation")
        
        # Extract data for metrics computation
        y_true = []
        y_pred = []
        confidences = []
        model_usage = []
        latencies = []
        costs = []
        
        for pred in predictions:
            if pred.true_intent is not None:  # Only include labeled data
                y_true.append(pred.true_intent)
                y_pred.append(pred.predicted_intent)
                confidences.append(pred.confidence)
                model_usage.append(pred.model_used)
                latencies.append(pred.processing_time_ms)
                costs.append(pred.cost)
        
        if not y_true:
            raise ValueError("No labeled predictions available for metrics computation")
        
        # Convert to numpy arrays
        y_true = np.array(y_true)
        y_pred = np.array(y_pred)
        confidences = np.array(confidences)
        
        # Basic classification metrics
        accuracy = accuracy_score(y_true, y_pred)
        precision, recall, f1, support = precision_recall_fscore_support(
            y_true, y_pred, average='weighted', zero_division=0
        )
        
        # Per-class metrics
        per_class_precision, per_class_recall, per_class_f1, per_class_support = \
            precision_recall_fscore_support(y_true, y_pred, average=None, zero_division=0)
        
        # Get unique classes
        unique_classes = np.unique(np.concatenate([y_true, y_pred]))
        
        per_class_metrics = {
            "precision": dict(zip(unique_classes, per_class_precision)),
            "recall": dict(zip(unique_classes, per_class_recall)),
            "f1": dict(zip(unique_classes, per_class_f1)),
            "support": dict(zip(unique_classes, per_class_support))
        }
        
        # Confidence metrics
        correct_mask = (y_true == y_pred)
        confidence_accuracy_correlation = np.corrcoef(confidences, correct_mask.astype(float))[0, 1]
        
        # Calibration metrics (for binary case, we'll use "correct" as positive class)
        calibration_metrics = self.calibration.compute_calibration_metrics(
            correct_mask.astype(int), confidences, correct_mask.astype(int)
        )
        
        # Model usage metrics
        model_usage_counter = Counter(model_usage)
        total_requests = len(model_usage)
        student_usage_rate = model_usage_counter.get("student", 0) / total_requests
        teacher_usage_rate = model_usage_counter.get("teacher", 0) / total_requests
        escalation_rate = teacher_usage_rate  # Assuming teacher usage = escalation
        
        # Performance metrics
        avg_latency = np.mean(latencies) if latencies else 0.0
        
        # Calculate throughput (predictions per second over the time window)
        if len(predictions) > 1:
            time_span = (predictions[-1].timestamp - predictions[0].timestamp).total_seconds()
            throughput = len(predictions) / max(time_span, 1.0)
        else:
            throughput = 0.0
        
        # Cost metrics
        total_cost = sum(costs)
        cost_per_prediction = total_cost / len(predictions) if predictions else 0.0
        
        # Calculate cost savings vs teacher-only approach
        teacher_only_cost = len(predictions) * self.config.teacher_cost_per_request
        cost_savings = (teacher_only_cost - total_cost) / teacher_only_cost if teacher_only_cost > 0 else 0.0
        
        return ClassificationMetrics(
            accuracy=accuracy,
            precision=precision,
            recall=recall,
            f1_score=f1,
            per_class_precision=per_class_metrics["precision"],
            per_class_recall=per_class_metrics["recall"],
            per_class_f1=per_class_metrics["f1"],
            per_class_support=per_class_metrics["support"],
            avg_confidence=np.mean(confidences),
            confidence_accuracy_correlation=confidence_accuracy_correlation if not np.isnan(confidence_accuracy_correlation) else 0.0,
            calibration_error=calibration_metrics["expected_calibration_error"],
            student_usage_rate=student_usage_rate,
            teacher_usage_rate=teacher_usage_rate,
            escalation_rate=escalation_rate,
            avg_latency_ms=avg_latency,
            throughput_per_second=throughput,
            total_cost=total_cost,
            cost_per_prediction=cost_per_prediction,
            cost_savings_vs_teacher_only=cost_savings,
            total_samples=len(predictions),
            correct_predictions=int(np.sum(correct_mask))
        )
    
    def _filter_predictions_by_time(
        self,
        time_window_hours: Optional[int]
    ) -> List[PredictionMetrics]:
        """Filter predictions by time window."""
        if time_window_hours is None:
            return self.predictions
        
        cutoff_time = datetime.now() - timedelta(hours=time_window_hours)
        return [pred for pred in self.predictions if pred.timestamp >= cutoff_time]
    
    def get_temporal_analysis(self) -> Dict[str, Any]:
        """Get temporal analysis of metrics."""
        if not self.config.track_temporal_metrics:
            return {}
        
        analysis = {
            "hourly_trends": {},
            "daily_trends": {},
            "peak_hours": [],
            "performance_trends": {}
        }
        
        # Analyze hourly trends
        for hour_key, hour_predictions in self.hourly_stats.items():
            if len(hour_predictions) > 0:
                hour_metrics = self._compute_basic_metrics(hour_predictions)
                analysis["hourly_trends"][hour_key] = hour_metrics
        
        # Analyze daily trends
        for day_key, day_predictions in self.daily_stats.items():
            if len(day_predictions) > 0:
                day_metrics = self._compute_basic_metrics(day_predictions)
                analysis["daily_trends"][day_key] = day_metrics
        
        return analysis
    
    def _compute_basic_metrics(self, predictions: List[PredictionMetrics]) -> Dict[str, Any]:
        """Compute basic metrics for a set of predictions."""
        if not predictions:
            return {}
        
        # Count metrics
        total_count = len(predictions)
        student_count = sum(1 for p in predictions if p.model_used == "student")
        teacher_count = total_count - student_count
        
        # Performance metrics
        avg_latency = np.mean([p.processing_time_ms for p in predictions])
        avg_confidence = np.mean([p.confidence for p in predictions])
        
        # Cost metrics
        total_cost = sum(p.cost for p in predictions)
        
        return {
            "total_requests": total_count,
            "student_requests": student_count,
            "teacher_requests": teacher_count,
            "escalation_rate": teacher_count / total_count,
            "avg_latency_ms": avg_latency,
            "avg_confidence": avg_confidence,
            "total_cost": total_cost
        }
    
    def generate_confusion_matrix(
        self,
        time_window_hours: Optional[int] = None,
        normalize: str = "true"
    ) -> Tuple[np.ndarray, List[str]]:
        """
        Generate confusion matrix.
        
        Args:
            time_window_hours: Time window for analysis
            normalize: Normalization method ('true', 'pred', 'all', or None)
            
        Returns:
            Tuple of (confusion_matrix, class_labels)
        """
        predictions = self._filter_predictions_by_time(time_window_hours)
        
        y_true = []
        y_pred = []
        
        for pred in predictions:
            if pred.true_intent is not None:
                y_true.append(pred.true_intent)
                y_pred.append(pred.predicted_intent)
        
        if not y_true:
            return np.array([]), []
        
        # Get unique labels
        labels = sorted(list(set(y_true + y_pred)))
        
        # Compute confusion matrix
        cm = confusion_matrix(y_true, y_pred, labels=labels, normalize=normalize)
        
        return cm, labels
    
    def export_metrics(self, filepath: str):
        """Export metrics to file."""
        metrics_data = {
            "config": asdict(self.config),
            "summary_metrics": self.compute_classification_metrics().to_dict(),
            "temporal_analysis": self.get_temporal_analysis(),
            "performance_stats": {
                "latency": self.performance_tracker.get_latency_stats(),
                "throughput": self.performance_tracker.get_throughput_stats()
            },
            "predictions": [pred.to_dict() for pred in self.predictions[-1000:]]  # Last 1000 predictions
        }
        
        with open(filepath, 'w') as f:
            json.dump(metrics_data, f, indent=2, default=str)
    
    def generate_report(self, output_dir: str = "./reports"):
        """Generate comprehensive metrics report."""
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Generate text report
        report_path = output_path / f"metrics_report_{timestamp}.txt"
        self._generate_text_report(report_path)
        
        # Generate visualizations
        if len(self.predictions) > 0:
            self._generate_visualizations(output_path, timestamp)
        
        # Export raw data
        data_path = output_path / f"metrics_data_{timestamp}.json"
        self.export_metrics(str(data_path))
        
        return {
            "report_path": str(report_path),
            "data_path": str(data_path),
            "visualizations_dir": str(output_path)
        }
    
    def _generate_text_report(self, filepath: Path):
        """Generate text-based metrics report."""
        try:
            metrics = self.compute_classification_metrics()
            
            with open(filepath, 'w') as f:
                f.write("Adaptive Self-Learning Framework - Metrics Report\n")
                f.write("=" * 50 + "\n\n")
                f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write(f"Total Predictions: {metrics.total_samples}\n")
                f.write(f"Correct Predictions: {metrics.correct_predictions}\n\n")
                
                f.write("Classification Metrics:\n")
                f.write("-" * 20 + "\n")
                f.write(f"Accuracy: {metrics.accuracy:.4f}\n")
                f.write(f"Precision: {metrics.precision:.4f}\n")
                f.write(f"Recall: {metrics.recall:.4f}\n")
                f.write(f"F1-Score: {metrics.f1_score:.4f}\n\n")
                
                f.write("Model Usage:\n")
                f.write("-" * 12 + "\n")
                f.write(f"Student Usage Rate: {metrics.student_usage_rate:.4f}\n")
                f.write(f"Teacher Usage Rate: {metrics.teacher_usage_rate:.4f}\n")
                f.write(f"Escalation Rate: {metrics.escalation_rate:.4f}\n\n")
                
                f.write("Performance Metrics:\n")
                f.write("-" * 18 + "\n")
                f.write(f"Average Latency: {metrics.avg_latency_ms:.2f} ms\n")
                f.write(f"Throughput: {metrics.throughput_per_second:.2f} req/sec\n\n")
                
                f.write("Cost Analysis:\n")
                f.write("-" * 13 + "\n")
                f.write(f"Total Cost: ${metrics.total_cost:.4f}\n")
                f.write(f"Cost per Prediction: ${metrics.cost_per_prediction:.6f}\n")
                f.write(f"Cost Savings vs Teacher-Only: {metrics.cost_savings_vs_teacher_only:.2%}\n\n")
                
                f.write("Confidence Metrics:\n")
                f.write("-" * 17 + "\n")
                f.write(f"Average Confidence: {metrics.avg_confidence:.4f}\n")
                f.write(f"Confidence-Accuracy Correlation: {metrics.confidence_accuracy_correlation:.4f}\n")
                f.write(f"Calibration Error: {metrics.calibration_error:.4f}\n")
                
        except Exception as e:
            with open(filepath, 'w') as f:
                f.write(f"Error generating report: {e}\n")
    
    def _generate_visualizations(self, output_dir: Path, timestamp: str):
        """Generate visualization plots."""
        try:
            # Set style
            plt.style.use('seaborn-v0_8')
            
            # 1. Confusion Matrix
            cm, labels = self.generate_confusion_matrix(normalize='true')
            if cm.size > 0:
                plt.figure(figsize=(10, 8))
                sns.heatmap(cm, annot=True, fmt='.2f', xticklabels=labels, yticklabels=labels)
                plt.title('Confusion Matrix (Normalized)')
                plt.ylabel('True Label')
                plt.xlabel('Predicted Label')
                plt.tight_layout()
                plt.savefig(output_dir / f"confusion_matrix_{timestamp}.png", dpi=300, bbox_inches='tight')
                plt.close()
            
            # 2. Model Usage Over Time
            if len(self.predictions) > 10:
                timestamps = [p.timestamp for p in self.predictions]
                model_usage = [1 if p.model_used == "teacher" else 0 for p in self.predictions]
                
                plt.figure(figsize=(12, 6))
                plt.plot(timestamps, np.cumsum(model_usage), label='Cumulative Teacher Usage')
                plt.plot(timestamps, range(1, len(timestamps) + 1), label='Total Predictions')
                plt.title('Model Usage Over Time')
                plt.xlabel('Time')
                plt.ylabel('Cumulative Count')
                plt.legend()
                plt.xticks(rotation=45)
                plt.tight_layout()
                plt.savefig(output_dir / f"model_usage_{timestamp}.png", dpi=300, bbox_inches='tight')
                plt.close()
            
            # 3. Confidence Distribution
            confidences = [p.confidence for p in self.predictions]
            if confidences:
                plt.figure(figsize=(10, 6))
                plt.hist(confidences, bins=30, alpha=0.7, edgecolor='black')
                plt.title('Confidence Score Distribution')
                plt.xlabel('Confidence Score')
                plt.ylabel('Frequency')
                plt.axvline(np.mean(confidences), color='red', linestyle='--', label=f'Mean: {np.mean(confidences):.3f}')
                plt.legend()
                plt.tight_layout()
                plt.savefig(output_dir / f"confidence_distribution_{timestamp}.png", dpi=300, bbox_inches='tight')
                plt.close()
            
        except Exception as e:
            print(f"Error generating visualizations: {e}")


# Example usage
if __name__ == "__main__":
    # Example configuration
    config = MetricsConfig(
        track_per_class_metrics=True,
        track_confidence_metrics=True,
        track_temporal_metrics=True
    )
    
    # Create metrics collector
    collector = MetricsCollector(config)
    
    # Simulate some predictions
    for i in range(100):
        prediction = PredictionMetrics(
            timestamp=datetime.now(),
            text=f"Sample text {i}",
            true_intent=f"intent_{i % 5}",
            predicted_intent=f"intent_{i % 5}" if np.random.random() > 0.1 else f"intent_{(i + 1) % 5}",
            confidence=np.random.uniform(0.6, 0.99),
            model_used="student" if np.random.random() > 0.2 else "teacher",
            processing_time_ms=np.random.uniform(50, 500)
        )
        collector.record_prediction(prediction)
    
    # Compute metrics
    metrics = collector.compute_classification_metrics()
    print(f"Accuracy: {metrics.accuracy:.4f}")
    print(f"F1-Score: {metrics.f1_score:.4f}")
    print(f"Escalation Rate: {metrics.escalation_rate:.4f}")
    print(f"Cost Savings: {metrics.cost_savings_vs_teacher_only:.2%}")
    
    # Generate report
    report_info = collector.generate_report()
    print(f"Report generated: {report_info}")