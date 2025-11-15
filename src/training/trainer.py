"""
Online Training Module for Adaptive Self-Learning Framework.

This module implements the main training loop from Algorithm 1 in the paper,
including online learning, experience replay, and adaptive retraining.
"""

from typing import Dict, List, Tuple, Optional, Union, Any, Callable
import time
import logging
from dataclasses import dataclass, asdict
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import get_linear_schedule_with_warmup
import mlflow
import wandb
from tqdm import tqdm

from ..models.student_model import StudentModel, StudentModelConfig
from ..models.teacher_model import TeacherModel, TeacherModelConfig
from ..models.confidence_estimator import ConfidenceEstimator, ConfidenceConfig
from ..data.dataset import DatasetManager, IntentSample
from ..data.buffer import DynamicTrainingBuffer, BufferConfig, BufferSample
from ..data.augmentation import SyntheticDataGenerator, AugmentationConfig
from .quality_control import QualityControlManager, QualityControlConfig
from ..utils.metrics import MetricsTracker
from ..utils.logging_utils import setup_logging

logger = logging.getLogger(__name__)


@dataclass
class TrainingConfig:
    """Configuration for the online training process."""
    # Model configurations
    student_config: StudentModelConfig = None
    teacher_config: TeacherModelConfig = None
    confidence_config: ConfidenceConfig = None
    buffer_config: BufferConfig = None
    quality_config: QualityControlConfig = None
    augmentation_config: AugmentationConfig = None
    
    # Training parameters
    max_iterations: int = 1000
    batch_size: int = 16
    learning_rate: float = 2e-5
    warmup_steps: int = 100
    max_grad_norm: float = 1.0
    
    # Online learning parameters
    confidence_threshold: float = 0.75  # τ in the paper
    teacher_escalation_threshold: float = 0.8
    retraining_frequency: int = 50  # Retrain every N samples
    min_samples_for_retraining: int = 10
    
    # Experience replay
    experience_replay_ratio: float = 0.3
    buffer_update_frequency: int = 10
    
    # Evaluation and checkpointing
    eval_frequency: int = 100
    save_frequency: int = 200
    early_stopping_patience: int = 5
    
    # Experiment tracking
    experiment_name: str = "adaptive_intent_classifier"
    log_frequency: int = 10
    track_with_mlflow: bool = True
    track_with_wandb: bool = False
    
    # Paths
    checkpoint_dir: str = "./checkpoints"
    log_dir: str = "./logs"
    
    def __post_init__(self):
        # Initialize sub-configs if not provided
        if self.student_config is None:
            self.student_config = StudentModelConfig()
        if self.teacher_config is None:
            self.teacher_config = TeacherModelConfig()
        if self.confidence_config is None:
            self.confidence_config = ConfidenceConfig()
        if self.buffer_config is None:
            self.buffer_config = BufferConfig()
        if self.quality_config is None:
            self.quality_config = QualityControlConfig()
        if self.augmentation_config is None:
            self.augmentation_config = AugmentationConfig()


class OnlineTrainer:
    """
    Main trainer class implementing the adaptive self-learning framework.
    
    This class orchestrates the online learning process described in Algorithm 1,
    including confidence-based escalation, synthetic data generation, and
    continuous model improvement.
    """
    
    def __init__(
        self,
        config: TrainingConfig,
        dataset_manager: DatasetManager,
        device: Optional[torch.device] = None
    ):
        self.config = config
        self.dataset_manager = dataset_manager
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Initialize components
        self.student_model = None
        self.teacher_model = None
        self.confidence_estimator = None
        self.training_buffer = None
        self.quality_controller = None
        self.data_generator = None
        self.metrics_tracker = None
        
        # Training state
        self.current_iteration = 0
        self.total_samples_processed = 0
        self.last_retrain_iteration = 0
        self.best_eval_score = 0.0
        self.patience_counter = 0
        
        # Statistics
        self.training_stats = {
            "teacher_escalations": 0,
            "synthetic_samples_generated": 0,
            "retraining_episodes": 0,
            "quality_filtered_samples": 0
        }
        
        self._initialize_components()
        self._setup_experiment_tracking()
        
        logger.info("OnlineTrainer initialized successfully")
    
    def _initialize_components(self):
        """Initialize all training components."""
        # Initialize student model
        self.student_model = StudentModel(
            config=self.config.student_config,
            num_labels=len(self.dataset_manager.intent_to_id),
            device=self.device
        )
        
        # Initialize teacher model
        self.teacher_model = TeacherModel(self.config.teacher_config)
        
        # Initialize confidence estimator
        self.confidence_estimator = ConfidenceEstimator(
            config=self.config.confidence_config,
            model=self.student_model.model,
            tokenizer=self.student_model.tokenizer
        )
        
        # Initialize training buffer
        self.training_buffer = DynamicTrainingBuffer(self.config.buffer_config)
        
        # Initialize quality controller
        self.quality_controller = QualityControlManager(self.config.quality_config)
        
        # Initialize data generator
        self.data_generator = SyntheticDataGenerator(
            config=self.config.augmentation_config,
            teacher_model=self.teacher_model
        )
        
        # Initialize metrics tracker
        self.metrics_tracker = MetricsTracker()
        
        logger.info("All components initialized")
    
    def _setup_experiment_tracking(self):
        """Setup experiment tracking with MLflow and/or Weights & Biases."""
        if self.config.track_with_mlflow:
            try:
                mlflow.set_experiment(self.config.experiment_name)
                mlflow.start_run()
                mlflow.log_params(asdict(self.config))
                logger.info("MLflow tracking initialized")
            except Exception as e:
                logger.error(f"Failed to initialize MLflow: {e}")
        
        if self.config.track_with_wandb:
            try:
                wandb.init(
                    project=self.config.experiment_name,
                    config=asdict(self.config)
                )
                logger.info("Weights & Biases tracking initialized")
            except Exception as e:
                logger.error(f"Failed to initialize Weights & Biases: {e}")
    
    def train(
        self,
        initial_samples: Optional[List[IntentSample]] = None,
        validation_samples: Optional[List[IntentSample]] = None
    ) -> Dict[str, Any]:
        """
        Main training loop implementing Algorithm 1 from the paper.
        
        Args:
            initial_samples: Initial training samples
            validation_samples: Validation samples for evaluation
            
        Returns:
            Training results and statistics
        """
        logger.info("Starting online training loop")
        
        # Initialize with seed data if provided
        if initial_samples:
            self._initialize_buffer_with_samples(initial_samples)
        
        # Initial training if we have samples
        if len(self.training_buffer.samples) > 0:
            self._perform_initial_training()
        
        # Main online learning loop
        try:
            for iteration in range(self.config.max_iterations):
                self.current_iteration = iteration
                
                # Simulate incoming sample (in practice, this would come from production)
                incoming_sample = self._get_next_sample()
                if incoming_sample is None:
                    break
                
                # Process the sample through the pipeline
                self._process_incoming_sample(incoming_sample)
                
                # Periodic retraining
                if self._should_retrain():
                    self._perform_retraining()
                
                # Periodic evaluation
                if validation_samples and iteration % self.config.eval_frequency == 0:
                    eval_results = self._evaluate(validation_samples)
                    self._handle_evaluation_results(eval_results)
                
                # Checkpointing
                if iteration % self.config.save_frequency == 0:
                    self._save_checkpoint()
                
                # Logging
                if iteration % self.config.log_frequency == 0:
                    self._log_training_progress()
                
                # Early stopping check
                if self.patience_counter >= self.config.early_stopping_patience:
                    logger.info("Early stopping triggered")
                    break
        
        except KeyboardInterrupt:
            logger.info("Training interrupted by user")
        
        except Exception as e:
            logger.error(f"Training failed with error: {e}")
            raise
        
        finally:
            self._finalize_training()
        
        return self._get_training_results()
    
    def _initialize_buffer_with_samples(self, samples: List[IntentSample]):
        """Initialize training buffer with seed samples."""
        for sample in samples:
            buffer_sample = BufferSample(
                utterance=sample.text,
                label=sample.intent,
                confidence=1.0,
                source="initial",
                timestamp=time.time(),
                metadata=sample.metadata
            )
            self.training_buffer.add(
                utterance=buffer_sample.utterance,
                label=buffer_sample.label,
                confidence=buffer_sample.confidence,
                source=buffer_sample.source,
                metadata=buffer_sample.metadata
            )
        
        logger.info(f"Initialized buffer with {len(samples)} seed samples")
    
    def _perform_initial_training(self):
        """Perform initial training on seed data."""
        logger.info("Performing initial training")
        
        # Get training batch
        training_batch = self.training_buffer.get_batch(
            batch_size=min(len(self.training_buffer.samples), 32),
            include_replay=False
        )
        
        if not training_batch:
            return
        
        # Convert to training format
        train_samples = [
            IntentSample(
                text=sample.utterance,
                intent=sample.label,
                intent_id=self.dataset_manager.intent_to_id.get(sample.label, 0)
            )
            for sample in training_batch
        ]
        
        # Train student model
        self._train_student_model(train_samples, epochs=3)
        
        logger.info("Initial training completed")
    
    def _get_next_sample(self) -> Optional[IntentSample]:
        """
        Get next sample for processing.
        
        In a real deployment, this would receive samples from production traffic.
        For simulation, we'll use test samples.
        """
        # Simulate getting samples from test set
        test_samples = self.dataset_manager.samples.get("test", [])
        
        if not test_samples or self.total_samples_processed >= len(test_samples):
            return None
        
        sample = test_samples[self.total_samples_processed % len(test_samples)]
        self.total_samples_processed += 1
        
        return sample
    
    def _process_incoming_sample(self, sample: IntentSample):
        """
        Process an incoming sample through the adaptive pipeline.
        
        This implements the core logic from Algorithm 1.
        """
        # Step 1: Get student prediction and confidence
        student_prediction, student_confidence = self.student_model.predict(sample.text)
        
        # Step 2: Confidence-based escalation decision
        if student_confidence < self.config.confidence_threshold:
            # Escalate to teacher model
            teacher_result = self._escalate_to_teacher(sample)
            
            if teacher_result:
                # Use teacher prediction
                final_prediction = teacher_result["intent"]
                final_confidence = teacher_result["confidence"]
                
                # Generate synthetic data
                synthetic_samples = self._generate_synthetic_data(sample, teacher_result)
                
                # Add to buffer
                self._add_samples_to_buffer([sample] + synthetic_samples, source="teacher")
                
                self.training_stats["teacher_escalations"] += 1
                self.training_stats["synthetic_samples_generated"] += len(synthetic_samples)
            else:
                # Fallback to student prediction
                final_prediction = student_prediction
                final_confidence = student_confidence
        else:
            # Use student prediction
            final_prediction = student_prediction
            final_confidence = student_confidence
            
            # Add high-confidence sample to buffer
            self._add_samples_to_buffer([sample], source="student")
        
        # Update metrics
        self.metrics_tracker.update_prediction_metrics(
            predicted=final_prediction,
            actual=sample.intent,
            confidence=final_confidence
        )
        
        # Log sample processing
        logger.debug(f"Processed sample: {sample.text[:50]}... -> {final_prediction} ({final_confidence:.3f})")
    
    def _escalate_to_teacher(self, sample: IntentSample) -> Optional[Dict[str, Any]]:
        """Escalate sample to teacher model for prediction."""
        try:
            # Get existing intents and examples
            existing_intents = list(self.dataset_manager.intent_to_id.keys())
            seed_examples = self._get_few_shot_examples()
            
            # Get teacher prediction
            teacher_result = self.teacher_model.classify_with_reasoning(
                utterance=sample.text,
                history=[],  # No conversation history in this implementation
                existing_intents=existing_intents,
                seed_examples=seed_examples
            )
            
            return teacher_result
            
        except Exception as e:
            logger.error(f"Teacher escalation failed: {e}")
            return None
    
    def _generate_synthetic_data(
        self,
        original_sample: IntentSample,
        teacher_result: Dict[str, Any]
    ) -> List[IntentSample]:
        """Generate synthetic training data using teacher model."""
        try:
            # Extract paraphrases from teacher result
            paraphrases = teacher_result.get("paraphrases", [])
            
            if not paraphrases:
                return []
            
            # Create synthetic samples
            synthetic_samples = []
            for i, paraphrase in enumerate(paraphrases):
                if paraphrase and paraphrase.strip():
                    synthetic_sample = IntentSample(
                        text=paraphrase.strip(),
                        intent=teacher_result["intent"],
                        intent_id=self.dataset_manager.intent_to_id.get(teacher_result["intent"], 0),
                        split="synthetic",
                        metadata={
                            "source": "teacher_paraphrase",
                            "original_text": original_sample.text,
                            "paraphrase_index": i,
                            "teacher_confidence": teacher_result["confidence"]
                        }
                    )
                    synthetic_samples.append(synthetic_sample)
            
            # Apply quality control
            filtered_samples, _ = self.quality_controller.apply_quality_control(synthetic_samples)
            
            return filtered_samples
            
        except Exception as e:
            logger.error(f"Synthetic data generation failed: {e}")
            return []
    
    def _add_samples_to_buffer(self, samples: List[IntentSample], source: str = "unknown"):
        """Add samples to the training buffer."""
        for sample in samples:
            self.training_buffer.add(
                utterance=sample.text,
                label=sample.intent,
                confidence=getattr(sample, 'confidence', 1.0),
                source=source,
                metadata=sample.metadata
            )
    
    def _should_retrain(self) -> bool:
        """Determine if model should be retrained."""
        # Check if enough iterations have passed
        iterations_since_retrain = self.current_iteration - self.last_retrain_iteration
        
        if iterations_since_retrain < self.config.retraining_frequency:
            return False
        
        # Check if we have enough samples
        if len(self.training_buffer.samples) < self.config.min_samples_for_retraining:
            return False
        
        return True
    
    def _perform_retraining(self):
        """Perform model retraining with buffer data."""
        logger.info("Starting model retraining")
        
        # Get training batch with experience replay
        training_batch = self.training_buffer.get_batch(
            batch_size=self.config.batch_size,
            include_replay=True
        )
        
        if not training_batch:
            logger.warning("No samples available for retraining")
            return
        
        # Convert to training format
        train_samples = [
            IntentSample(
                text=sample.utterance,
                intent=sample.label,
                intent_id=self.dataset_manager.intent_to_id.get(sample.label, 0)
            )
            for sample in training_batch
        ]
        
        # Apply quality control
        filtered_samples, quality_stats = self.quality_controller.apply_quality_control(train_samples)
        
        if not filtered_samples:
            logger.warning("No samples passed quality control")
            return
        
        # Train student model
        training_loss = self._train_student_model(filtered_samples, epochs=1)
        
        # Update statistics
        self.training_stats["retraining_episodes"] += 1
        self.training_stats["quality_filtered_samples"] += quality_stats.get("total_filtered", 0)
        self.last_retrain_iteration = self.current_iteration
        
        logger.info(f"Retraining completed. Loss: {training_loss:.4f}")
    
    def _train_student_model(self, samples: List[IntentSample], epochs: int = 1) -> float:
        """Train the student model on provided samples."""
        if not samples:
            return 0.0
        
        # Create temporary dataset
        from torch.utils.data import Dataset, DataLoader
        
        class TempDataset(Dataset):
            def __init__(self, samples, tokenizer, max_length):
                self.samples = samples
                self.tokenizer = tokenizer
                self.max_length = max_length
            
            def __len__(self):
                return len(self.samples)
            
            def __getitem__(self, idx):
                sample = self.samples[idx]
                encoding = self.tokenizer(
                    sample.text,
                    truncation=True,
                    padding='max_length',
                    max_length=self.max_length,
                    return_tensors='pt'
                )
                
                return {
                    'input_ids': encoding['input_ids'].squeeze(),
                    'attention_mask': encoding['attention_mask'].squeeze(),
                    'labels': torch.tensor(sample.intent_id, dtype=torch.long)
                }
        
        # Create dataset and dataloader
        dataset = TempDataset(samples, self.student_model.tokenizer, self.config.student_config.max_seq_length)
        dataloader = DataLoader(dataset, batch_size=self.config.batch_size, shuffle=True)
        
        # Setup optimizer and scheduler
        optimizer = torch.optim.AdamW(
            self.student_model.model.parameters(),
            lr=self.config.learning_rate
        )
        
        total_steps = len(dataloader) * epochs
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=min(self.config.warmup_steps, total_steps // 10),
            num_training_steps=total_steps
        )
        
        # Training loop
        self.student_model.model.train()
        total_loss = 0.0
        
        for epoch in range(epochs):
            epoch_loss = 0.0
            
            for batch in dataloader:
                # Move batch to device
                batch = {k: v.to(self.device) for k, v in batch.items()}
                
                # Forward pass
                outputs = self.student_model.model(**batch)
                loss = outputs.loss
                
                # Backward pass
                optimizer.zero_grad()
                loss.backward()
                
                # Gradient clipping
                torch.nn.utils.clip_grad_norm_(
                    self.student_model.model.parameters(),
                    self.config.max_grad_norm
                )
                
                optimizer.step()
                scheduler.step()
                
                epoch_loss += loss.item()
            
            total_loss += epoch_loss
        
        avg_loss = total_loss / (epochs * len(dataloader)) if dataloader else 0.0
        return avg_loss
    
    def _get_few_shot_examples(self) -> Dict[str, List[str]]:
        """Get few-shot examples for teacher model."""
        few_shot_examples = {}
        
        for intent in self.dataset_manager.intent_to_id.keys():
            examples = self.dataset_manager.get_intent_examples(intent, max_examples=3)
            few_shot_examples[intent] = examples
        
        return few_shot_examples
    
    def _evaluate(self, validation_samples: List[IntentSample]) -> Dict[str, float]:
        """Evaluate model performance on validation set."""
        self.student_model.model.eval()
        
        predictions = []
        actuals = []
        confidences = []
        
        with torch.no_grad():
            for sample in validation_samples:
                pred, conf = self.student_model.predict(sample.text)
                predictions.append(pred)
                actuals.append(sample.intent)
                confidences.append(conf)
        
        # Calculate metrics
        eval_results = self.metrics_tracker.calculate_classification_metrics(
            predictions=predictions,
            actuals=actuals,
            confidences=confidences
        )
        
        return eval_results
    
    def _handle_evaluation_results(self, eval_results: Dict[str, float]):
        """Handle evaluation results for early stopping and model selection."""
        current_score = eval_results.get("f1_macro", 0.0)
        
        if current_score > self.best_eval_score:
            self.best_eval_score = current_score
            self.patience_counter = 0
            self._save_best_model()
        else:
            self.patience_counter += 1
        
        # Log evaluation results
        if self.config.track_with_mlflow:
            for metric, value in eval_results.items():
                mlflow.log_metric(f"eval_{metric}", value, step=self.current_iteration)
        
        if self.config.track_with_wandb:
            wandb.log({f"eval_{k}": v for k, v in eval_results.items()}, step=self.current_iteration)
    
    def _save_checkpoint(self):
        """Save training checkpoint."""
        checkpoint_dir = Path(self.config.checkpoint_dir)
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        checkpoint_path = checkpoint_dir / f"checkpoint_iter_{self.current_iteration}.pt"
        
        checkpoint = {
            "iteration": self.current_iteration,
            "model_state_dict": self.student_model.model.state_dict(),
            "training_stats": self.training_stats,
            "config": asdict(self.config),
            "best_eval_score": self.best_eval_score
        }
        
        torch.save(checkpoint, checkpoint_path)
        
        # Save buffer
        buffer_path = checkpoint_dir / f"buffer_iter_{self.current_iteration}.pkl"
        self.training_buffer.save(buffer_path)
        
        logger.info(f"Checkpoint saved: {checkpoint_path}")
    
    def _save_best_model(self):
        """Save the best performing model."""
        model_dir = Path(self.config.checkpoint_dir) / "best_model"
        self.student_model.save_checkpoint(model_dir)
        logger.info(f"Best model saved: {model_dir}")
    
    def _log_training_progress(self):
        """Log training progress and statistics."""
        # Prepare logging data
        log_data = {
            "iteration": self.current_iteration,
            "samples_processed": self.total_samples_processed,
            "buffer_size": len(self.training_buffer.samples),
            "teacher_escalations": self.training_stats["teacher_escalations"],
            "synthetic_samples": self.training_stats["synthetic_samples_generated"],
            "retraining_episodes": self.training_stats["retraining_episodes"]
        }
        
        # Add buffer statistics
        buffer_stats = self.training_buffer.get_statistics()
        log_data.update({f"buffer_{k}": v for k, v in buffer_stats.items() if isinstance(v, (int, float))})
        
        # Log to experiment tracking
        if self.config.track_with_mlflow:
            for key, value in log_data.items():
                if isinstance(value, (int, float)):
                    mlflow.log_metric(key, value, step=self.current_iteration)
        
        if self.config.track_with_wandb:
            wandb.log(log_data, step=self.current_iteration)
        
        logger.info(f"Iteration {self.current_iteration}: {log_data}")
    
    def _finalize_training(self):
        """Finalize training and cleanup."""
        # Save final checkpoint
        self._save_checkpoint()
        
        # Close experiment tracking
        if self.config.track_with_mlflow:
            mlflow.end_run()
        
        if self.config.track_with_wandb:
            wandb.finish()
        
        logger.info("Training finalized")
    
    def _get_training_results(self) -> Dict[str, Any]:
        """Get comprehensive training results."""
        results = {
            "total_iterations": self.current_iteration,
            "total_samples_processed": self.total_samples_processed,
            "best_eval_score": self.best_eval_score,
            "training_stats": self.training_stats,
            "buffer_stats": self.training_buffer.get_statistics(),
            "final_metrics": self.metrics_tracker.get_summary()
        }
        
        return results
    
    def load_checkpoint(self, checkpoint_path: Union[str, Path]):
        """Load training checkpoint."""
        checkpoint_path = Path(checkpoint_path)
        
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
        
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        # Restore model state
        self.student_model.model.load_state_dict(checkpoint["model_state_dict"])
        
        # Restore training state
        self.current_iteration = checkpoint["iteration"]
        self.training_stats = checkpoint["training_stats"]
        self.best_eval_score = checkpoint["best_eval_score"]
        
        # Load buffer if available
        buffer_path = checkpoint_path.parent / f"buffer_iter_{self.current_iteration}.pkl"
        if buffer_path.exists():
            self.training_buffer.load(buffer_path)
        
        logger.info(f"Checkpoint loaded: {checkpoint_path}")


# Utility functions for training
def create_training_config_from_yaml(config_path: Union[str, Path]) -> TrainingConfig:
    """Create training configuration from YAML file."""
    import yaml
    
    with open(config_path, 'r') as f:
        config_dict = yaml.safe_load(f)
    
    # Convert nested dictionaries to dataclass instances
    # This is a simplified version - in practice, you'd want more robust parsing
    return TrainingConfig(**config_dict)


def simulate_production_stream(
    test_samples: List[IntentSample],
    delay_seconds: float = 1.0
) -> List[IntentSample]:
    """
    Simulate production data stream for testing.
    
    Args:
        test_samples: Test samples to simulate
        delay_seconds: Delay between samples
        
    Yields:
        Individual samples with timing
    """
    import time
    
    for sample in test_samples:
        yield sample
        time.sleep(delay_seconds)