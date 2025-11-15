"""
Tests for the metrics module.
"""

import pytest
import numpy as np
from unittest.mock import Mock, patch
from datetime import datetime, timedelta
import tempfile
import json
import os

from utils.metrics import (
    MetricsCollector, MetricsConfig, MetricValue, MetricSummary,
    ClassificationMetrics, OnlineLearningMetrics, CostMetrics,
    PerformanceMetrics, SystemMetrics, ExperimentMetrics
)


class TestMetricsConfig:
    """Test MetricsConfig dataclass."""
    
    def test_config_creation(self):
        """Test creating a valid metrics configuration."""
        config = MetricsConfig(
            track_classification=True,
            track_online_learning=True,
            track_costs=True,
            track_performance=True
        )
        
        assert config.track_classification is True
        assert config.track_online_learning is True
        assert config.track_costs is True
        assert config.track_performance is True
    
    def test_config_defaults(self):
        """Test default configuration values."""
        config = MetricsConfig()
        
        assert config.track_classification is True
        assert config.track_online_learning is True
        assert config.track_costs is True
        assert config.track_performance is True
        assert config.track_system is False
        assert config.save_interval == 100
        assert config.aggregation_window == 1000
        assert config.percentiles == [50, 90, 95, 99]


class TestMetricValue:
    """Test MetricValue dataclass."""
    
    def test_metric_value_creation(self):
        """Test creating a metric value."""
        timestamp = datetime.now()
        metric = MetricValue(
            name="accuracy",
            value=0.85,
            timestamp=timestamp,
            tags={"model": "student", "dataset": "test"}
        )
        
        assert metric.name == "accuracy"
        assert metric.value == 0.85
        assert metric.timestamp == timestamp
        assert metric.tags["model"] == "student"
    
    def test_metric_value_defaults(self):
        """Test default metric value creation."""
        metric = MetricValue(name="loss", value=0.25)
        
        assert metric.name == "loss"
        assert metric.value == 0.25
        assert metric.timestamp is not None
        assert metric.tags == {}
        assert metric.step is None


class TestMetricSummary:
    """Test MetricSummary dataclass."""
    
    def test_summary_creation(self):
        """Test creating a metric summary."""
        summary = MetricSummary(
            name="accuracy",
            count=100,
            mean=0.85,
            std=0.05,
            min_val=0.75,
            max_val=0.95,
            percentiles={50: 0.85, 90: 0.92, 95: 0.94, 99: 0.95}
        )
        
        assert summary.name == "accuracy"
        assert summary.count == 100
        assert summary.mean == 0.85
        assert summary.percentiles[90] == 0.92


class TestClassificationMetrics:
    """Test ClassificationMetrics class."""
    
    def test_metrics_initialization(self):
        """Test classification metrics initialization."""
        metrics = ClassificationMetrics()
        
        assert metrics.accuracy == 0.0
        assert metrics.precision == 0.0
        assert metrics.recall == 0.0
        assert metrics.f1_score == 0.0
        assert metrics.confusion_matrix == {}
        assert metrics.per_class_metrics == {}
    
    def test_update_from_predictions(self):
        """Test updating metrics from predictions."""
        metrics = ClassificationMetrics()
        
        y_true = ["intent_a", "intent_b", "intent_a", "intent_c"]
        y_pred = ["intent_a", "intent_b", "intent_c", "intent_c"]
        
        metrics.update_from_predictions(y_true, y_pred)
        
        assert metrics.accuracy == 0.75  # 3 out of 4 correct
        assert metrics.precision > 0
        assert metrics.recall > 0
        assert metrics.f1_score > 0
        assert len(metrics.confusion_matrix) > 0
    
    def test_update_from_predictions_with_probabilities(self):
        """Test updating metrics with prediction probabilities."""
        metrics = ClassificationMetrics()
        
        y_true = ["intent_a", "intent_b"]
        y_pred = ["intent_a", "intent_b"]
        y_proba = [[0.9, 0.1], [0.2, 0.8]]
        
        metrics.update_from_predictions(y_true, y_pred, y_proba)
        
        assert metrics.accuracy == 1.0
        assert metrics.avg_confidence > 0
        assert metrics.calibration_error >= 0
    
    def test_per_class_metrics(self):
        """Test per-class metrics calculation."""
        metrics = ClassificationMetrics()
        
        y_true = ["A", "A", "B", "B", "C"]
        y_pred = ["A", "B", "B", "B", "C"]
        
        metrics.update_from_predictions(y_true, y_pred)
        
        assert "A" in metrics.per_class_metrics
        assert "B" in metrics.per_class_metrics
        assert "C" in metrics.per_class_metrics
        
        # Check that per-class metrics have required fields
        for class_name, class_metrics in metrics.per_class_metrics.items():
            assert "precision" in class_metrics
            assert "recall" in class_metrics
            assert "f1_score" in class_metrics
    
    def test_confusion_matrix(self):
        """Test confusion matrix generation."""
        metrics = ClassificationMetrics()
        
        y_true = ["A", "A", "B", "B"]
        y_pred = ["A", "B", "A", "B"]
        
        metrics.update_from_predictions(y_true, y_pred)
        
        # Check confusion matrix structure
        assert ("A", "A") in metrics.confusion_matrix
        assert ("A", "B") in metrics.confusion_matrix
        assert ("B", "A") in metrics.confusion_matrix
        assert ("B", "B") in metrics.confusion_matrix
        
        # Check values
        assert metrics.confusion_matrix[("A", "A")] == 1
        assert metrics.confusion_matrix[("A", "B")] == 1
        assert metrics.confusion_matrix[("B", "A")] == 1
        assert metrics.confusion_matrix[("B", "B")] == 1


class TestOnlineLearningMetrics:
    """Test OnlineLearningMetrics class."""
    
    def test_metrics_initialization(self):
        """Test online learning metrics initialization."""
        metrics = OnlineLearningMetrics()
        
        assert metrics.samples_processed == 0
        assert metrics.teacher_escalations == 0
        assert metrics.escalation_rate == 0.0
        assert metrics.adaptation_rate == 0.0
        assert metrics.buffer_utilization == 0.0
        assert metrics.retraining_frequency == 0.0
    
    def test_update_sample_processed(self):
        """Test updating sample processed count."""
        metrics = OnlineLearningMetrics()
        
        metrics.update_sample_processed(escalated=False)
        assert metrics.samples_processed == 1
        assert metrics.teacher_escalations == 0
        
        metrics.update_sample_processed(escalated=True)
        assert metrics.samples_processed == 2
        assert metrics.teacher_escalations == 1
        assert metrics.escalation_rate == 0.5
    
    def test_update_buffer_stats(self):
        """Test updating buffer statistics."""
        metrics = OnlineLearningMetrics()
        
        metrics.update_buffer_stats(
            current_size=50,
            max_size=100,
            samples_added=10
        )
        
        assert metrics.buffer_utilization == 0.5
        assert metrics.buffer_size == 50
        assert metrics.samples_added_to_buffer == 10
    
    def test_update_retraining_stats(self):
        """Test updating retraining statistics."""
        metrics = OnlineLearningMetrics()
        
        metrics.update_retraining_stats(
            duration=120.5,
            samples_used=200,
            improvement=0.05
        )
        
        assert metrics.retraining_count == 1
        assert metrics.avg_retraining_duration == 120.5
        assert metrics.avg_samples_per_retraining == 200
        assert metrics.avg_improvement_per_retraining == 0.05
    
    def test_calculate_adaptation_rate(self):
        """Test adaptation rate calculation."""
        metrics = OnlineLearningMetrics()
        
        # Simulate some activity
        for i in range(10):
            metrics.update_sample_processed(escalated=(i % 3 == 0))
        
        metrics.update_retraining_stats(60.0, 100, 0.02)
        metrics.update_retraining_stats(65.0, 120, 0.03)
        
        # Should have some adaptation rate
        assert metrics.adaptation_rate >= 0


class TestCostMetrics:
    """Test CostMetrics class."""
    
    def test_metrics_initialization(self):
        """Test cost metrics initialization."""
        metrics = CostMetrics()
        
        assert metrics.total_cost == 0.0
        assert metrics.teacher_cost == 0.0
        assert metrics.student_cost == 0.0
        assert metrics.training_cost == 0.0
        assert metrics.inference_cost == 0.0
        assert metrics.cost_per_sample == 0.0
    
    def test_add_teacher_cost(self):
        """Test adding teacher costs."""
        metrics = CostMetrics()
        
        metrics.add_teacher_cost(0.05, samples=1)
        assert metrics.teacher_cost == 0.05
        assert metrics.total_cost == 0.05
        assert metrics.teacher_queries == 1
        
        metrics.add_teacher_cost(0.03, samples=1)
        assert metrics.teacher_cost == 0.08
        assert metrics.total_cost == 0.08
        assert metrics.teacher_queries == 2
    
    def test_add_student_cost(self):
        """Test adding student costs."""
        metrics = CostMetrics()
        
        metrics.add_student_cost(0.001, samples=10)
        assert metrics.student_cost == 0.001
        assert metrics.total_cost == 0.001
        assert metrics.student_queries == 10
    
    def test_add_training_cost(self):
        """Test adding training costs."""
        metrics = CostMetrics()
        
        metrics.add_training_cost(2.5, duration=300)
        assert metrics.training_cost == 2.5
        assert metrics.total_cost == 2.5
        assert metrics.training_time == 300
    
    def test_cost_per_sample_calculation(self):
        """Test cost per sample calculation."""
        metrics = CostMetrics()
        
        metrics.add_teacher_cost(0.10, samples=2)
        metrics.add_student_cost(0.02, samples=8)
        
        # Total samples: 10, Total cost: 0.12
        assert metrics.cost_per_sample == 0.012
    
    def test_cost_breakdown(self):
        """Test cost breakdown calculation."""
        metrics = CostMetrics()
        
        metrics.add_teacher_cost(0.08, samples=2)
        metrics.add_student_cost(0.02, samples=8)
        
        breakdown = metrics.get_cost_breakdown()
        
        assert "teacher_percentage" in breakdown
        assert "student_percentage" in breakdown
        assert breakdown["teacher_percentage"] == 80.0  # 0.08 / 0.10
        assert breakdown["student_percentage"] == 20.0  # 0.02 / 0.10


class TestPerformanceMetrics:
    """Test PerformanceMetrics class."""
    
    def test_metrics_initialization(self):
        """Test performance metrics initialization."""
        metrics = PerformanceMetrics()
        
        assert metrics.avg_latency == 0.0
        assert metrics.throughput == 0.0
        assert metrics.total_requests == 0
        assert metrics.failed_requests == 0
        assert metrics.success_rate == 0.0
    
    def test_record_request(self):
        """Test recording request performance."""
        metrics = PerformanceMetrics()
        
        # Record successful request
        metrics.record_request(latency=0.1, success=True)
        assert metrics.total_requests == 1
        assert metrics.failed_requests == 0
        assert metrics.success_rate == 1.0
        assert metrics.avg_latency == 0.1
        
        # Record failed request
        metrics.record_request(latency=0.2, success=False)
        assert metrics.total_requests == 2
        assert metrics.failed_requests == 1
        assert metrics.success_rate == 0.5
        assert metrics.avg_latency == 0.15  # (0.1 + 0.2) / 2
    
    def test_throughput_calculation(self):
        """Test throughput calculation."""
        metrics = PerformanceMetrics()
        
        # Record requests over time
        start_time = datetime.now()
        for i in range(10):
            metrics.record_request(latency=0.1, success=True)
        
        # Calculate throughput (requests per second)
        elapsed = (datetime.now() - start_time).total_seconds()
        expected_throughput = 10 / elapsed if elapsed > 0 else 0
        
        # Allow for some timing variance
        assert abs(metrics.throughput - expected_throughput) < 1.0
    
    def test_latency_percentiles(self):
        """Test latency percentile calculation."""
        metrics = PerformanceMetrics()
        
        # Record requests with varying latencies
        latencies = [0.1, 0.2, 0.15, 0.3, 0.25, 0.12, 0.18, 0.22, 0.28, 0.35]
        for latency in latencies:
            metrics.record_request(latency=latency, success=True)
        
        percentiles = metrics.get_latency_percentiles()
        
        assert "p50" in percentiles
        assert "p90" in percentiles
        assert "p95" in percentiles
        assert "p99" in percentiles
        
        # P50 should be less than P90
        assert percentiles["p50"] <= percentiles["p90"]
        assert percentiles["p90"] <= percentiles["p95"]


class TestSystemMetrics:
    """Test SystemMetrics class."""
    
    def test_metrics_initialization(self):
        """Test system metrics initialization."""
        metrics = SystemMetrics()
        
        assert metrics.cpu_usage == 0.0
        assert metrics.memory_usage == 0.0
        assert metrics.disk_usage == 0.0
        assert metrics.gpu_usage == 0.0
        assert metrics.gpu_memory == 0.0
    
    @patch('psutil.cpu_percent')
    @patch('psutil.virtual_memory')
    @patch('psutil.disk_usage')
    def test_update_system_stats(self, mock_disk, mock_memory, mock_cpu):
        """Test updating system statistics."""
        # Mock system stats
        mock_cpu.return_value = 45.5
        mock_memory.return_value.percent = 67.2
        mock_disk.return_value.percent = 23.8
        
        metrics = SystemMetrics()
        metrics.update_system_stats()
        
        assert metrics.cpu_usage == 45.5
        assert metrics.memory_usage == 67.2
        assert metrics.disk_usage == 23.8
    
    def test_get_system_info(self):
        """Test getting system information."""
        metrics = SystemMetrics()
        
        info = metrics.get_system_info()
        
        assert "platform" in info
        assert "python_version" in info
        assert "cpu_count" in info


class TestExperimentMetrics:
    """Test ExperimentMetrics class."""
    
    def test_metrics_initialization(self):
        """Test experiment metrics initialization."""
        metrics = ExperimentMetrics(experiment_name="test_exp")
        
        assert metrics.experiment_name == "test_exp"
        assert metrics.start_time is not None
        assert metrics.end_time is None
        assert metrics.duration == 0.0
        assert metrics.total_epochs == 0
        assert metrics.best_metric_value is None
    
    def test_update_epoch(self):
        """Test updating epoch metrics."""
        metrics = ExperimentMetrics(experiment_name="test_exp")
        
        epoch_metrics = {
            "train_loss": 0.5,
            "val_loss": 0.6,
            "accuracy": 0.8
        }
        
        metrics.update_epoch(1, epoch_metrics)
        
        assert metrics.total_epochs == 1
        assert len(metrics.epoch_metrics) == 1
        assert metrics.epoch_metrics[0]["epoch"] == 1
        assert metrics.epoch_metrics[0]["train_loss"] == 0.5
    
    def test_track_best_metric(self):
        """Test tracking best metric value."""
        metrics = ExperimentMetrics(
            experiment_name="test_exp",
            best_metric_name="accuracy",
            best_metric_mode="max"
        )
        
        # First epoch
        metrics.update_epoch(1, {"accuracy": 0.8})
        assert metrics.best_metric_value == 0.8
        assert metrics.best_epoch == 1
        
        # Better epoch
        metrics.update_epoch(2, {"accuracy": 0.85})
        assert metrics.best_metric_value == 0.85
        assert metrics.best_epoch == 2
        
        # Worse epoch (should not update best)
        metrics.update_epoch(3, {"accuracy": 0.82})
        assert metrics.best_metric_value == 0.85
        assert metrics.best_epoch == 2
    
    def test_finalize_experiment(self):
        """Test finalizing experiment."""
        metrics = ExperimentMetrics(experiment_name="test_exp")
        
        # Add some epochs
        metrics.update_epoch(1, {"accuracy": 0.8})
        metrics.update_epoch(2, {"accuracy": 0.85})
        
        final_metrics = {"final_accuracy": 0.87}
        metrics.finalize_experiment(final_metrics)
        
        assert metrics.end_time is not None
        assert metrics.duration > 0
        assert metrics.final_metrics == final_metrics


class TestMetricsCollector:
    """Test MetricsCollector main class."""
    
    @pytest.fixture
    def metrics_config(self):
        """Create test metrics configuration."""
        return MetricsConfig(
            track_classification=True,
            track_online_learning=True,
            track_costs=True,
            track_performance=True,
            save_interval=10
        )
    
    def test_collector_initialization(self, metrics_config):
        """Test metrics collector initialization."""
        collector = MetricsCollector(config=metrics_config)
        
        assert collector.config == metrics_config
        assert isinstance(collector.classification, ClassificationMetrics)
        assert isinstance(collector.online_learning, OnlineLearningMetrics)
        assert isinstance(collector.costs, CostMetrics)
        assert isinstance(collector.performance, PerformanceMetrics)
    
    def test_record_prediction(self, metrics_config):
        """Test recording prediction metrics."""
        collector = MetricsCollector(config=metrics_config)
        
        collector.record_prediction(
            y_true="intent_a",
            y_pred="intent_a",
            confidence=0.9,
            latency=0.1,
            cost=0.001,
            escalated=False
        )
        
        assert collector.classification.accuracy > 0
        assert collector.performance.total_requests == 1
        assert collector.costs.total_cost == 0.001
        assert collector.online_learning.samples_processed == 1
    
    def test_record_batch_predictions(self, metrics_config):
        """Test recording batch predictions."""
        collector = MetricsCollector(config=metrics_config)
        
        y_true = ["intent_a", "intent_b", "intent_a"]
        y_pred = ["intent_a", "intent_b", "intent_c"]
        confidences = [0.9, 0.8, 0.6]
        latencies = [0.1, 0.12, 0.15]
        costs = [0.001, 0.001, 0.05]  # Last one escalated
        escalated = [False, False, True]
        
        collector.record_batch_predictions(
            y_true=y_true,
            y_pred=y_pred,
            confidences=confidences,
            latencies=latencies,
            costs=costs,
            escalated=escalated
        )
        
        assert collector.classification.accuracy > 0
        assert collector.performance.total_requests == 3
        assert collector.online_learning.teacher_escalations == 1
    
    def test_record_training_epoch(self, metrics_config):
        """Test recording training epoch."""
        collector = MetricsCollector(config=metrics_config)
        
        epoch_metrics = {
            "train_loss": 0.3,
            "val_loss": 0.35,
            "train_acc": 0.85,
            "val_acc": 0.82
        }
        
        collector.record_training_epoch(5, epoch_metrics, duration=120.5)
        
        # Should update experiment metrics if tracking
        if hasattr(collector, 'experiment'):
            assert collector.experiment.total_epochs > 0
    
    def test_record_retraining(self, metrics_config):
        """Test recording retraining event."""
        collector = MetricsCollector(config=metrics_config)
        
        collector.record_retraining(
            duration=180.0,
            samples_used=500,
            improvement=0.03,
            cost=1.5
        )
        
        assert collector.online_learning.retraining_count == 1
        assert collector.costs.training_cost == 1.5
    
    def test_get_summary(self, metrics_config):
        """Test getting metrics summary."""
        collector = MetricsCollector(config=metrics_config)
        
        # Add some data
        collector.record_prediction(
            y_true="intent_a",
            y_pred="intent_a",
            confidence=0.9,
            latency=0.1,
            cost=0.001,
            escalated=False
        )
        
        summary = collector.get_summary()
        
        assert "classification" in summary
        assert "online_learning" in summary
        assert "costs" in summary
        assert "performance" in summary
    
    def test_save_and_load_metrics(self, metrics_config):
        """Test saving and loading metrics."""
        with tempfile.TemporaryDirectory() as temp_dir:
            save_path = os.path.join(temp_dir, "metrics.json")
            
            collector = MetricsCollector(config=metrics_config)
            
            # Add some data
            collector.record_prediction(
                y_true="intent_a",
                y_pred="intent_a",
                confidence=0.9,
                latency=0.1,
                cost=0.001,
                escalated=False
            )
            
            # Save metrics
            collector.save_metrics(save_path)
            assert os.path.exists(save_path)
            
            # Load metrics into new collector
            new_collector = MetricsCollector(config=metrics_config)
            new_collector.load_metrics(save_path)
            
            # Should have same data
            assert new_collector.classification.accuracy == collector.classification.accuracy
    
    def test_reset_metrics(self, metrics_config):
        """Test resetting all metrics."""
        collector = MetricsCollector(config=metrics_config)
        
        # Add some data
        collector.record_prediction(
            y_true="intent_a",
            y_pred="intent_a",
            confidence=0.9,
            latency=0.1,
            cost=0.001,
            escalated=False
        )
        
        assert collector.performance.total_requests > 0
        
        # Reset metrics
        collector.reset_metrics()
        
        assert collector.performance.total_requests == 0
        assert collector.costs.total_cost == 0.0
    
    def test_custom_metric_tracking(self, metrics_config):
        """Test custom metric tracking."""
        collector = MetricsCollector(config=metrics_config)
        
        # Add custom metric
        collector.add_custom_metric("custom_score", 0.75)
        collector.add_custom_metric("custom_score", 0.80)
        collector.add_custom_metric("custom_score", 0.85)
        
        # Get custom metric summary
        summary = collector.get_custom_metric_summary("custom_score")
        
        assert summary["count"] == 3
        assert summary["mean"] == 0.8  # (0.75 + 0.80 + 0.85) / 3
        assert summary["min"] == 0.75
        assert summary["max"] == 0.85


@pytest.mark.integration
class TestMetricsIntegration:
    """Integration tests for metrics functionality."""
    
    def test_complete_metrics_pipeline(self):
        """Test complete metrics collection pipeline."""
        config = MetricsConfig(
            track_classification=True,
            track_online_learning=True,
            track_costs=True,
            track_performance=True,
            save_interval=5
        )
        
        collector = MetricsCollector(config=config)
        
        # Simulate online learning scenario
        for i in range(20):
            # Most predictions are correct
            y_true = f"intent_{i % 3}"
            y_pred = f"intent_{i % 3}" if i % 5 != 0 else f"intent_{(i + 1) % 3}"
            
            confidence = 0.9 if y_true == y_pred else 0.6
            escalated = confidence < 0.7
            cost = 0.05 if escalated else 0.001
            latency = 0.2 if escalated else 0.05
            
            collector.record_prediction(
                y_true=y_true,
                y_pred=y_pred,
                confidence=confidence,
                latency=latency,
                cost=cost,
                escalated=escalated
            )
        
        # Simulate retraining
        collector.record_retraining(
            duration=300.0,
            samples_used=100,
            improvement=0.05,
            cost=2.0
        )
        
        # Get comprehensive summary
        summary = collector.get_summary()
        
        # Verify all metrics are tracked
        assert summary["classification"]["accuracy"] > 0
        assert summary["online_learning"]["samples_processed"] == 20
        assert summary["costs"]["total_cost"] > 0
        assert summary["performance"]["total_requests"] == 20
    
    def test_metrics_with_real_data_patterns(self):
        """Test metrics with realistic data patterns."""
        config = MetricsConfig()
        collector = MetricsCollector(config=config)
        
        # Simulate realistic intent classification scenario
        intents = ["banking_transfer", "account_balance", "card_payment", 
                  "loan_inquiry", "customer_service"]
        
        # Generate realistic predictions with some errors
        np.random.seed(42)
        for _ in range(100):
            true_intent = np.random.choice(intents)
            
            # 85% accuracy with confidence correlation
            if np.random.random() < 0.85:
                pred_intent = true_intent
                confidence = np.random.uniform(0.7, 0.95)
            else:
                pred_intent = np.random.choice(intents)
                confidence = np.random.uniform(0.3, 0.8)
            
            # Escalate low confidence predictions
            escalated = confidence < 0.6
            cost = np.random.uniform(0.03, 0.08) if escalated else np.random.uniform(0.0005, 0.002)
            latency = np.random.uniform(0.8, 2.0) if escalated else np.random.uniform(0.02, 0.1)
            
            collector.record_prediction(
                y_true=true_intent,
                y_pred=pred_intent,
                confidence=confidence,
                latency=latency,
                cost=cost,
                escalated=escalated
            )
        
        # Verify realistic metrics
        summary = collector.get_summary()
        
        # Should have reasonable accuracy
        assert 0.8 <= summary["classification"]["accuracy"] <= 0.9
        
        # Should have some escalations but not too many
        escalation_rate = summary["online_learning"]["escalation_rate"]
        assert 0.1 <= escalation_rate <= 0.3
        
        # Performance should be reasonable
        avg_latency = summary["performance"]["avg_latency"]
        assert 0.05 <= avg_latency <= 0.5
    
    def test_concurrent_metrics_collection(self):
        """Test concurrent metrics collection."""
        import threading
        import time
        
        config = MetricsConfig()
        collector = MetricsCollector(config=config)
        
        def worker_function(worker_id):
            for i in range(10):
                collector.record_prediction(
                    y_true=f"intent_{i % 3}",
                    y_pred=f"intent_{i % 3}",
                    confidence=0.8,
                    latency=0.1,
                    cost=0.001,
                    escalated=False
                )
                time.sleep(0.01)
        
        # Start multiple threads
        threads = []
        for i in range(3):
            thread = threading.Thread(target=worker_function, args=(i,))
            threads.append(thread)
            thread.start()
        
        # Wait for completion
        for thread in threads:
            thread.join()
        
        # Verify all predictions were recorded
        summary = collector.get_summary()
        assert summary["performance"]["total_requests"] == 30
        assert summary["online_learning"]["samples_processed"] == 30


if __name__ == "__main__":
    pytest.main([__file__])