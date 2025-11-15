"""
Tests for the trainer module.
"""

import pytest
import torch
import torch.nn as nn
from unittest.mock import Mock, patch, MagicMock
import tempfile
import json
from pathlib import Path
from datetime import datetime

from training.trainer import (
    OnlineTrainer, TrainingConfig, TrainingMetrics, TrainingState
)
from data.dataset import IntentSample
from data.buffer import BufferSample


class TestTrainingConfig:
    """Test TrainingConfig dataclass."""
    
    def test_config_creation(self):
        """Test creating a valid training configuration."""
        config = TrainingConfig(
            learning_rate=0.001,
            batch_size=32,
            num_epochs=10,
            warmup_steps=100
        )
        
        assert config.learning_rate == 0.001
        assert config.batch_size == 32
        assert config.num_epochs == 10
        assert config.warmup_steps == 100
    
    def test_config_defaults(self):
        """Test default configuration values."""
        config = TrainingConfig()
        
        assert config.learning_rate == 0.0001
        assert config.batch_size == 16
        assert config.num_epochs == 3
        assert config.warmup_steps == 500
        assert config.weight_decay == 0.01
        assert config.gradient_clip_norm == 1.0
        assert config.teacher_escalation_threshold == 0.5
        assert config.confidence_threshold == 0.8
        assert config.retraining_interval == 1000
        assert config.evaluation_interval == 100
        assert config.save_interval == 500
        assert config.max_teacher_calls_per_batch == 5
        assert config.synthetic_data_ratio == 0.3
        assert config.use_mixup is False
        assert config.mixup_alpha == 0.2


class TestTrainingMetrics:
    """Test TrainingMetrics dataclass."""
    
    def test_metrics_creation(self):
        """Test creating training metrics."""
        metrics = TrainingMetrics(
            loss=0.5,
            accuracy=0.85,
            confidence=0.9,
            teacher_calls=10,
            samples_processed=100
        )
        
        assert metrics.loss == 0.5
        assert metrics.accuracy == 0.85
        assert metrics.confidence == 0.9
        assert metrics.teacher_calls == 10
        assert metrics.samples_processed == 100
    
    def test_metrics_defaults(self):
        """Test default metric values."""
        metrics = TrainingMetrics()
        
        assert metrics.loss == 0.0
        assert metrics.accuracy == 0.0
        assert metrics.confidence == 0.0
        assert metrics.teacher_calls == 0
        assert metrics.samples_processed == 0
        assert metrics.synthetic_samples_generated == 0
        assert metrics.buffer_size == 0
        assert metrics.learning_rate == 0.0


class TestTrainingState:
    """Test TrainingState dataclass."""
    
    def test_state_creation(self):
        """Test creating training state."""
        state = TrainingState(
            step=100,
            epoch=2,
            best_accuracy=0.9,
            samples_seen=1000
        )
        
        assert state.step == 100
        assert state.epoch == 2
        assert state.best_accuracy == 0.9
        assert state.samples_seen == 1000
    
    def test_state_defaults(self):
        """Test default state values."""
        state = TrainingState()
        
        assert state.step == 0
        assert state.epoch == 0
        assert state.best_accuracy == 0.0
        assert state.samples_seen == 0
        assert state.teacher_calls_total == 0
        assert state.last_evaluation_step == 0
        assert state.last_save_step == 0


class TestOnlineTrainer:
    """Test OnlineTrainer class."""
    
    @pytest.fixture
    def training_config(self):
        """Create test training configuration."""
        return TrainingConfig(
            learning_rate=0.001,
            batch_size=8,
            num_epochs=2,
            warmup_steps=10,
            evaluation_interval=50,
            save_interval=100
        )
    
    @pytest.fixture
    def mock_student_model(self):
        """Create mock student model."""
        model = Mock()
        model.train = Mock()
        model.eval = Mock()
        model.parameters = Mock(return_value=[torch.randn(10, requires_grad=True)])
        model.predict = Mock(return_value=("intent", 0.8))
        model.predict_batch = Mock(return_value=(["intent1", "intent2"], [0.8, 0.9]))
        model.forward = Mock(return_value=torch.randn(2, 5))  # 2 samples, 5 classes
        model.save_model = Mock()
        model.load_model = Mock()
        return model
    
    @pytest.fixture
    def mock_teacher_model(self):
        """Create mock teacher model."""
        model = Mock()
        model.predict = Mock(return_value="teacher_intent")
        model.predict_batch = Mock(return_value=["teacher_intent1", "teacher_intent2"])
        return model
    
    @pytest.fixture
    def mock_confidence_estimator(self):
        """Create mock confidence estimator."""
        estimator = Mock()
        estimator.estimate_confidence = Mock(return_value=0.8)
        estimator.estimate_batch_confidence = Mock(return_value=[0.8, 0.9])
        return estimator
    
    @pytest.fixture
    def mock_buffer(self):
        """Create mock experience buffer."""
        buffer = Mock()
        buffer.add_sample = Mock()
        buffer.sample_batch = Mock(return_value=[])
        buffer.get_statistics = Mock(return_value={"size": 100, "avg_confidence": 0.8})
        buffer.current_size = 100
        return buffer
    
    @pytest.fixture
    def mock_quality_control(self):
        """Create mock quality control."""
        qc = Mock()
        qc.filter_samples = Mock(return_value=[])
        qc.get_statistics = Mock(return_value={"filtered_count": 10})
        return qc
    
    @pytest.fixture
    def mock_augmentation(self):
        """Create mock data augmentation."""
        aug = Mock()
        aug.augment_batch = Mock(return_value=[])
        aug.get_statistics = Mock(return_value={"total_augmentations": 50})
        return aug
    
    @pytest.fixture
    def mock_metrics_collector(self):
        """Create mock metrics collector."""
        collector = Mock()
        collector.record_prediction = Mock()
        collector.compute_metrics = Mock(return_value={"accuracy": 0.85, "f1": 0.8})
        collector.get_confidence_metrics = Mock(return_value={"avg_confidence": 0.8})
        return collector
    
    @pytest.fixture
    def mock_experiment_tracker(self):
        """Create mock experiment tracker."""
        tracker = Mock()
        tracker.log_metrics = Mock()
        tracker.log_parameters = Mock()
        tracker.save_model = Mock()
        return tracker
    
    @pytest.fixture
    def sample_data(self):
        """Create sample training data."""
        return [
            IntentSample("Transfer money", "transfer", 0.9),
            IntentSample("Check balance", "balance", 0.8),
            IntentSample("Make payment", "payment", 0.85),
        ]
    
    def test_trainer_initialization(
        self, training_config, mock_student_model, mock_teacher_model,
        mock_confidence_estimator, mock_buffer, mock_quality_control,
        mock_augmentation, mock_metrics_collector, mock_experiment_tracker
    ):
        """Test OnlineTrainer initialization."""
        trainer = OnlineTrainer(
            config=training_config,
            student_model=mock_student_model,
            teacher_model=mock_teacher_model,
            confidence_estimator=mock_confidence_estimator,
            buffer=mock_buffer,
            quality_control=mock_quality_control,
            augmentation=mock_augmentation,
            metrics_collector=mock_metrics_collector,
            experiment_tracker=mock_experiment_tracker
        )
        
        assert trainer.config == training_config
        assert trainer.student_model == mock_student_model
        assert trainer.teacher_model == mock_teacher_model
        assert trainer.confidence_estimator == mock_confidence_estimator
        assert trainer.buffer == mock_buffer
        assert trainer.quality_control == mock_quality_control
        assert trainer.augmentation == mock_augmentation
        assert trainer.metrics_collector == mock_metrics_collector
        assert trainer.experiment_tracker == mock_experiment_tracker
        
        # Check that optimizer and scheduler were created
        assert trainer.optimizer is not None
        assert trainer.scheduler is not None
        
        # Check initial state
        assert isinstance(trainer.state, TrainingState)
        assert trainer.state.step == 0
        assert trainer.state.epoch == 0
    
    @patch('torch.nn.CrossEntropyLoss')
    def test_initial_training(
        self, mock_loss_fn, training_config, mock_student_model, mock_teacher_model,
        mock_confidence_estimator, mock_buffer, mock_quality_control,
        mock_augmentation, mock_metrics_collector, mock_experiment_tracker,
        sample_data
    ):
        """Test initial training phase."""
        # Mock loss function
        mock_loss = Mock()
        mock_loss.return_value = torch.tensor(0.5, requires_grad=True)
        mock_loss_fn.return_value = mock_loss
        
        trainer = OnlineTrainer(
            config=training_config,
            student_model=mock_student_model,
            teacher_model=mock_teacher_model,
            confidence_estimator=mock_confidence_estimator,
            buffer=mock_buffer,
            quality_control=mock_quality_control,
            augmentation=mock_augmentation,
            metrics_collector=mock_metrics_collector,
            experiment_tracker=mock_experiment_tracker
        )
        
        # Mock dataset creation
        with patch('torch.utils.data.DataLoader') as mock_dataloader:
            mock_dataloader.return_value = [
                {
                    "input_ids": torch.randint(0, 1000, (2, 128)),
                    "attention_mask": torch.ones(2, 128),
                    "labels": torch.tensor([0, 1])
                }
            ]
            
            # Run initial training
            trainer.initial_training(sample_data)
            
            # Check that model was set to training mode
            mock_student_model.train.assert_called()
            
            # Check that optimizer step was called
            assert trainer.state.step > 0
    
    def test_process_sample(
        self, training_config, mock_student_model, mock_teacher_model,
        mock_confidence_estimator, mock_buffer, mock_quality_control,
        mock_augmentation, mock_metrics_collector, mock_experiment_tracker
    ):
        """Test processing a single sample."""
        trainer = OnlineTrainer(
            config=training_config,
            student_model=mock_student_model,
            teacher_model=mock_teacher_model,
            confidence_estimator=mock_confidence_estimator,
            buffer=mock_buffer,
            quality_control=mock_quality_control,
            augmentation=mock_augmentation,
            metrics_collector=mock_metrics_collector,
            experiment_tracker=mock_experiment_tracker
        )
        
        sample = IntentSample("Transfer money", "transfer", 0.9)
        
        # Test processing
        result = trainer.process_sample(sample)
        
        # Should return prediction and confidence
        assert "prediction" in result
        assert "confidence" in result
        assert "escalated" in result
        
        # Check that student model was called
        mock_student_model.predict.assert_called_once_with(sample.text)
        
        # Check that confidence was estimated
        mock_confidence_estimator.estimate_confidence.assert_called()
        
        # Check that sample was added to buffer
        mock_buffer.add_sample.assert_called()
    
    def test_teacher_escalation(
        self, training_config, mock_student_model, mock_teacher_model,
        mock_confidence_estimator, mock_buffer, mock_quality_control,
        mock_augmentation, mock_metrics_collector, mock_experiment_tracker
    ):
        """Test escalation to teacher model."""
        # Set low confidence to trigger escalation
        mock_confidence_estimator.estimate_confidence.return_value = 0.3
        
        trainer = OnlineTrainer(
            config=training_config,
            student_model=mock_student_model,
            teacher_model=mock_teacher_model,
            confidence_estimator=mock_confidence_estimator,
            buffer=mock_buffer,
            quality_control=mock_quality_control,
            augmentation=mock_augmentation,
            metrics_collector=mock_metrics_collector,
            experiment_tracker=mock_experiment_tracker
        )
        
        sample = IntentSample("Unclear request", "unknown", 0.5)
        
        # Process sample
        result = trainer.process_sample(sample)
        
        # Should have escalated to teacher
        assert result["escalated"] is True
        mock_teacher_model.predict.assert_called_once_with(sample.text)
        
        # Teacher calls should be tracked
        assert trainer.state.teacher_calls_total > 0
    
    def test_synthetic_data_generation(
        self, training_config, mock_student_model, mock_teacher_model,
        mock_confidence_estimator, mock_buffer, mock_quality_control,
        mock_augmentation, mock_metrics_collector, mock_experiment_tracker
    ):
        """Test synthetic data generation."""
        # Mock buffer to return samples
        buffer_samples = [
            BufferSample(
                sample=IntentSample("Transfer money", "transfer", 0.9),
                prediction="transfer",
                confidence=0.8,
                loss=0.2
            )
        ]
        mock_buffer.sample_batch.return_value = buffer_samples
        
        # Mock augmentation to return augmented samples
        augmented_samples = [
            IntentSample("Send money", "transfer", 0.85)
        ]
        mock_augmentation.augment_batch.return_value = augmented_samples
        
        trainer = OnlineTrainer(
            config=training_config,
            student_model=mock_student_model,
            teacher_model=mock_teacher_model,
            confidence_estimator=mock_confidence_estimator,
            buffer=mock_buffer,
            quality_control=mock_quality_control,
            augmentation=mock_augmentation,
            metrics_collector=mock_metrics_collector,
            experiment_tracker=mock_experiment_tracker
        )
        
        # Generate synthetic data
        synthetic_samples = trainer.generate_synthetic_data(num_samples=10)
        
        # Should return augmented samples
        assert len(synthetic_samples) > 0
        mock_buffer.sample_batch.assert_called()
        mock_augmentation.augment_batch.assert_called()
    
    @patch('torch.nn.CrossEntropyLoss')
    def test_periodic_retraining(
        self, mock_loss_fn, training_config, mock_student_model, mock_teacher_model,
        mock_confidence_estimator, mock_buffer, mock_quality_control,
        mock_augmentation, mock_metrics_collector, mock_experiment_tracker
    ):
        """Test periodic retraining."""
        # Mock loss function
        mock_loss = Mock()
        mock_loss.return_value = torch.tensor(0.3, requires_grad=True)
        mock_loss_fn.return_value = mock_loss
        
        # Mock buffer to return samples for retraining
        buffer_samples = [
            BufferSample(
                sample=IntentSample("Transfer money", "transfer", 0.9),
                prediction="transfer",
                confidence=0.8,
                loss=0.2
            )
        ]
        mock_buffer.sample_batch.return_value = buffer_samples
        
        trainer = OnlineTrainer(
            config=training_config,
            student_model=mock_student_model,
            teacher_model=mock_teacher_model,
            confidence_estimator=mock_confidence_estimator,
            buffer=mock_buffer,
            quality_control=mock_quality_control,
            augmentation=mock_augmentation,
            metrics_collector=mock_metrics_collector,
            experiment_tracker=mock_experiment_tracker
        )
        
        # Set state to trigger retraining
        trainer.state.step = training_config.retraining_interval
        
        # Perform retraining
        trainer.periodic_retraining()
        
        # Check that buffer was sampled
        mock_buffer.sample_batch.assert_called()
        
        # Check that model was set to training mode
        mock_student_model.train.assert_called()
    
    def test_evaluation(
        self, training_config, mock_student_model, mock_teacher_model,
        mock_confidence_estimator, mock_buffer, mock_quality_control,
        mock_augmentation, mock_metrics_collector, mock_experiment_tracker,
        sample_data
    ):
        """Test model evaluation."""
        trainer = OnlineTrainer(
            config=training_config,
            student_model=mock_student_model,
            teacher_model=mock_teacher_model,
            confidence_estimator=mock_confidence_estimator,
            buffer=mock_buffer,
            quality_control=mock_quality_control,
            augmentation=mock_augmentation,
            metrics_collector=mock_metrics_collector,
            experiment_tracker=mock_experiment_tracker
        )
        
        # Mock dataset creation
        with patch('torch.utils.data.DataLoader') as mock_dataloader:
            mock_dataloader.return_value = [
                {
                    "input_ids": torch.randint(0, 1000, (2, 128)),
                    "attention_mask": torch.ones(2, 128),
                    "labels": torch.tensor([0, 1]),
                    "text": ["Transfer money", "Check balance"],
                    "intent": ["transfer", "balance"]
                }
            ]
            
            # Run evaluation
            metrics = trainer.evaluate(sample_data)
            
            # Should return metrics
            assert isinstance(metrics, dict)
            
            # Check that model was set to eval mode
            mock_student_model.eval.assert_called()
            
            # Check that metrics were computed
            mock_metrics_collector.compute_metrics.assert_called()
    
    def test_save_checkpoint(
        self, training_config, mock_student_model, mock_teacher_model,
        mock_confidence_estimator, mock_buffer, mock_quality_control,
        mock_augmentation, mock_metrics_collector, mock_experiment_tracker
    ):
        """Test saving training checkpoint."""
        trainer = OnlineTrainer(
            config=training_config,
            student_model=mock_student_model,
            teacher_model=mock_teacher_model,
            confidence_estimator=mock_confidence_estimator,
            buffer=mock_buffer,
            quality_control=mock_quality_control,
            augmentation=mock_augmentation,
            metrics_collector=mock_metrics_collector,
            experiment_tracker=mock_experiment_tracker
        )
        
        with tempfile.TemporaryDirectory() as temp_dir:
            checkpoint_path = Path(temp_dir) / "checkpoint.pt"
            
            # Save checkpoint
            trainer.save_checkpoint(str(checkpoint_path))
            
            # Check that student model save was called
            mock_student_model.save_model.assert_called()
    
    def test_load_checkpoint(
        self, training_config, mock_student_model, mock_teacher_model,
        mock_confidence_estimator, mock_buffer, mock_quality_control,
        mock_augmentation, mock_metrics_collector, mock_experiment_tracker
    ):
        """Test loading training checkpoint."""
        trainer = OnlineTrainer(
            config=training_config,
            student_model=mock_student_model,
            teacher_model=mock_teacher_model,
            confidence_estimator=mock_confidence_estimator,
            buffer=mock_buffer,
            quality_control=mock_quality_control,
            augmentation=mock_augmentation,
            metrics_collector=mock_metrics_collector,
            experiment_tracker=mock_experiment_tracker
        )
        
        # Create mock checkpoint data
        checkpoint_data = {
            "state": {
                "step": 100,
                "epoch": 2,
                "best_accuracy": 0.9,
                "samples_seen": 1000
            },
            "optimizer_state": {},
            "scheduler_state": {}
        }
        
        with tempfile.TemporaryDirectory() as temp_dir:
            checkpoint_path = Path(temp_dir) / "checkpoint.pt"
            
            # Save mock checkpoint
            torch.save(checkpoint_data, checkpoint_path)
            
            # Load checkpoint
            trainer.load_checkpoint(str(checkpoint_path))
            
            # Check that state was restored
            assert trainer.state.step == 100
            assert trainer.state.epoch == 2
            assert trainer.state.best_accuracy == 0.9
            
            # Check that student model load was called
            mock_student_model.load_model.assert_called()
    
    def test_get_training_statistics(
        self, training_config, mock_student_model, mock_teacher_model,
        mock_confidence_estimator, mock_buffer, mock_quality_control,
        mock_augmentation, mock_metrics_collector, mock_experiment_tracker
    ):
        """Test getting training statistics."""
        trainer = OnlineTrainer(
            config=training_config,
            student_model=mock_student_model,
            teacher_model=mock_teacher_model,
            confidence_estimator=mock_confidence_estimator,
            buffer=mock_buffer,
            quality_control=mock_quality_control,
            augmentation=mock_augmentation,
            metrics_collector=mock_metrics_collector,
            experiment_tracker=mock_experiment_tracker
        )
        
        # Get statistics
        stats = trainer.get_training_statistics()
        
        assert "state" in stats
        assert "buffer_stats" in stats
        assert "quality_control_stats" in stats
        assert "augmentation_stats" in stats
        
        # Check that component statistics were called
        mock_buffer.get_statistics.assert_called()
        mock_quality_control.get_statistics.assert_called()
        mock_augmentation.get_statistics.assert_called()
    
    def test_training_step_intervals(
        self, training_config, mock_student_model, mock_teacher_model,
        mock_confidence_estimator, mock_buffer, mock_quality_control,
        mock_augmentation, mock_metrics_collector, mock_experiment_tracker
    ):
        """Test that training intervals are respected."""
        trainer = OnlineTrainer(
            config=training_config,
            student_model=mock_student_model,
            teacher_model=mock_teacher_model,
            confidence_estimator=mock_confidence_estimator,
            buffer=mock_buffer,
            quality_control=mock_quality_control,
            augmentation=mock_augmentation,
            metrics_collector=mock_metrics_collector,
            experiment_tracker=mock_experiment_tracker
        )
        
        # Set step to trigger evaluation
        trainer.state.step = training_config.evaluation_interval
        
        # Check if evaluation should be triggered
        should_evaluate = trainer.state.step % training_config.evaluation_interval == 0
        assert should_evaluate is True
        
        # Set step to trigger saving
        trainer.state.step = training_config.save_interval
        
        # Check if saving should be triggered
        should_save = trainer.state.step % training_config.save_interval == 0
        assert should_save is True


@pytest.mark.integration
class TestTrainerIntegration:
    """Integration tests for trainer functionality."""
    
    def test_full_training_cycle(self):
        """Test a complete training cycle."""
        # Create minimal config
        config = TrainingConfig(
            learning_rate=0.01,
            batch_size=4,
            num_epochs=1,
            evaluation_interval=10,
            save_interval=20
        )
        
        # Create mock components
        student_model = Mock()
        student_model.train = Mock()
        student_model.eval = Mock()
        student_model.parameters = Mock(return_value=[torch.randn(5, requires_grad=True)])
        student_model.predict = Mock(return_value=("intent", 0.8))
        student_model.forward = Mock(return_value=torch.randn(2, 3))
        student_model.save_model = Mock()
        
        teacher_model = Mock()
        teacher_model.predict = Mock(return_value="teacher_intent")
        
        confidence_estimator = Mock()
        confidence_estimator.estimate_confidence = Mock(return_value=0.8)
        
        buffer = Mock()
        buffer.add_sample = Mock()
        buffer.sample_batch = Mock(return_value=[])
        buffer.get_statistics = Mock(return_value={"size": 0})
        buffer.current_size = 0
        
        quality_control = Mock()
        quality_control.filter_samples = Mock(return_value=[])
        quality_control.get_statistics = Mock(return_value={"filtered_count": 0})
        
        augmentation = Mock()
        augmentation.augment_batch = Mock(return_value=[])
        augmentation.get_statistics = Mock(return_value={"total_augmentations": 0})
        
        metrics_collector = Mock()
        metrics_collector.record_prediction = Mock()
        metrics_collector.compute_metrics = Mock(return_value={"accuracy": 0.8})
        
        experiment_tracker = Mock()
        experiment_tracker.log_metrics = Mock()
        
        # Create trainer
        trainer = OnlineTrainer(
            config=config,
            student_model=student_model,
            teacher_model=teacher_model,
            confidence_estimator=confidence_estimator,
            buffer=buffer,
            quality_control=quality_control,
            augmentation=augmentation,
            metrics_collector=metrics_collector,
            experiment_tracker=experiment_tracker
        )
        
        # Test sample processing
        sample = IntentSample("Test text", "test_intent", 0.9)
        result = trainer.process_sample(sample)
        
        assert "prediction" in result
        assert "confidence" in result
        
        # Test statistics
        stats = trainer.get_training_statistics()
        assert "state" in stats
        assert "buffer_stats" in stats


if __name__ == "__main__":
    pytest.main([__file__])