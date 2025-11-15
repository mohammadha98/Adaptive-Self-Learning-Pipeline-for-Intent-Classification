"""
Pytest configuration and shared fixtures for the adaptive self-learning framework tests.
"""

import pytest
import tempfile
import shutil
import os
import sys
from pathlib import Path
from unittest.mock import Mock, MagicMock
import numpy as np
import torch
from datetime import datetime, timedelta
import yaml
import json

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

# Import framework components
from models.student_model import StudentModel, StudentModelConfig
from models.teacher_model import TeacherModel, TeacherModelConfig
from models.confidence_estimator import ConfidenceEstimator, ConfidenceConfig
from data.dataset import DatasetManager, DatasetConfig, IntentSample
from data.buffer import DynamicTrainingBuffer, BufferConfig, BufferSample
from data.augmentation import SyntheticDataGenerator, AugmentationConfig
from training.trainer import OnlineTrainer, TrainingConfig
from training.quality_control import QualityControlManager, QualityControlConfig
from inference.pipeline import AdaptiveInferencePipeline, PipelineConfig
from inference.confidence_gating import ConfidenceGate, ConfidenceGatingConfig
from utils.metrics import MetricsCollector, MetricsConfig
from utils.experiment_tracker import ExperimentTracker, ExperimentConfig


@pytest.fixture(scope="session")
def temp_dir():
    """Create a temporary directory for test files."""
    temp_dir = tempfile.mkdtemp()
    yield temp_dir
    shutil.rmtree(temp_dir)


@pytest.fixture
def sample_config():
    """Sample configuration for testing."""
    return {
        "model_name": "distilbert-base-uncased",
        "num_classes": 5,
        "max_length": 128,
        "dropout_rate": 0.1,
        "learning_rate": 2e-5,
        "batch_size": 16
    }


@pytest.fixture
def student_model_config():
    """Student model configuration for testing."""
    return StudentModelConfig(
        model_name="distilbert-base-uncased",
        num_classes=5,
        max_length=128,
        dropout_rate=0.1,
        learning_rate=2e-5,
        weight_decay=0.01,
        warmup_steps=100,
        max_grad_norm=1.0,
        use_scheduler=True,
        scheduler_type="linear",
        save_strategy="epoch",
        evaluation_strategy="epoch",
        logging_steps=10,
        save_steps=100,
        eval_steps=100,
        load_best_model_at_end=True,
        metric_for_best_model="accuracy",
        greater_is_better=True
    )


@pytest.fixture
def teacher_model_config():
    """Teacher model configuration for testing."""
    return TeacherModelConfig(
        model_name="gpt-4",
        api_key="test-api-key",
        base_url="https://api.openai.com/v1",
        max_tokens=150,
        temperature=0.1,
        top_p=0.9,
        frequency_penalty=0.0,
        presence_penalty=0.0,
        max_retries=3,
        retry_delay=1.0,
        timeout=30.0,
        rate_limit_requests_per_minute=60,
        rate_limit_tokens_per_minute=10000,
        cost_per_input_token=0.00003,
        cost_per_output_token=0.00006,
        enable_caching=True,
        cache_ttl_hours=24
    )


@pytest.fixture
def confidence_config():
    """Confidence estimator configuration for testing."""
    return ConfidenceConfig(
        methods=["max_probability", "entropy", "monte_carlo"],
        monte_carlo_samples=10,
        dropout_rate=0.1,
        temperature_scaling=True,
        calibration_method="temperature_scaling",
        calibration_validation_split=0.2,
        ensemble_weights=[0.4, 0.3, 0.3],
        uncertainty_threshold=0.5,
        confidence_threshold=0.8,
        enable_calibration_tracking=True
    )


@pytest.fixture
def dataset_config():
    """Dataset configuration for testing."""
    return DatasetConfig(
        dataset_name="banking77",
        data_dir="./test_data",
        max_length=128,
        train_split=0.7,
        val_split=0.15,
        test_split=0.15,
        few_shot_examples=5,
        balance_classes=True,
        random_seed=42,
        cache_dir="./test_cache"
    )


@pytest.fixture
def buffer_config():
    """Training buffer configuration for testing."""
    return BufferConfig(
        max_size=1000,
        sampling_strategy="stratified",
        experience_replay=True,
        replay_ratio=0.3,
        priority_sampling=True,
        alpha=0.6,
        beta=0.4,
        beta_increment=0.001,
        duplicate_threshold=0.9,
        cleanup_frequency=100,
        save_frequency=50,
        compression_enabled=True
    )


@pytest.fixture
def quality_control_config():
    """Quality control configuration for testing."""
    return QualityControlConfig(
        enable_semantic_similarity=True,
        semantic_similarity_threshold=0.8,
        semantic_similarity_model="all-MiniLM-L6-v2",
        enable_confidence_filter=True,
        confidence_threshold=0.7,
        enable_text_quality=True,
        min_length=5,
        max_length=500,
        min_words=2,
        max_words=100,
        enable_outlier_detection=True,
        outlier_threshold=2.0,
        enable_profanity_filter=True,
        enable_pii_detection=True
    )


@pytest.fixture
def augmentation_config():
    """Data augmentation configuration for testing."""
    return AugmentationConfig(
        enable_teacher_augmentation=True,
        teacher_augmentation_ratio=0.3,
        enable_back_translation=False,
        back_translation_languages=["de", "fr"],
        enable_rule_based=True,
        rule_based_ratio=0.2,
        synonym_replacement_prob=0.1,
        random_insertion_prob=0.1,
        random_swap_prob=0.1,
        random_deletion_prob=0.1,
        quality_threshold=0.8,
        max_augmentations_per_sample=3,
        preserve_label_distribution=True
    )


@pytest.fixture
def training_config():
    """Training configuration for testing."""
    return TrainingConfig(
        initial_epochs=3,
        batch_size=16,
        learning_rate=2e-5,
        retrain_frequency=100,
        retrain_epochs=1,
        validation_frequency=50,
        early_stopping_patience=3,
        early_stopping_threshold=0.001,
        gradient_accumulation_steps=1,
        max_grad_norm=1.0,
        warmup_ratio=0.1,
        weight_decay=0.01,
        enable_mixed_precision=False,
        dataloader_num_workers=0,
        pin_memory=False,
        enable_checkpointing=True,
        checkpoint_frequency=100
    )


@pytest.fixture
def gating_config():
    """Confidence gating configuration for testing."""
    return ConfidenceGatingConfig(
        gating_strategy="adaptive",
        base_confidence_threshold=0.8,
        entropy_threshold=1.0,
        variance_threshold=0.1,
        enable_temporal_smoothing=True,
        temporal_window_size=10,
        temporal_weight_decay=0.9,
        enable_cost_awareness=True,
        cost_threshold=0.01,
        enable_adaptive_thresholds=True,
        adaptation_rate=0.01,
        performance_window_size=100,
        min_threshold=0.5,
        max_threshold=0.95
    )


@pytest.fixture
def pipeline_config():
    """Pipeline configuration for testing."""
    return PipelineConfig(
        enable_caching=True,
        cache_size=100,
        cache_ttl_minutes=60,
        batch_size=16,
        max_concurrent_requests=5,
        request_timeout_seconds=30,
        enable_async_processing=False,
        enable_feedback_learning=True,
        feedback_buffer_size=1000,
        enable_performance_monitoring=True,
        monitoring_window_minutes=10
    )


@pytest.fixture
def metrics_config():
    """Metrics configuration for testing."""
    return MetricsConfig(
        track_per_class_metrics=True,
        track_confidence_metrics=True,
        track_temporal_metrics=True,
        track_cost_metrics=True,
        confidence_bins=10,
        temporal_window_hours=1,
        enable_calibration_tracking=True,
        enable_drift_detection=True,
        drift_detection_window=100,
        drift_threshold=0.05
    )


@pytest.fixture
def experiment_config():
    """Experiment tracking configuration for testing."""
    return ExperimentConfig(
        experiment_name="test_experiment",
        run_name="test_run",
        enable_mlflow=False,  # Disable for testing
        enable_wandb=False,   # Disable for testing
        mlflow_tracking_uri="./test_mlruns",
        tags={"test": "true"},
        log_frequency=10
    )


@pytest.fixture
def sample_intent_data():
    """Sample intent classification data for testing."""
    return [
        IntentSample(text="I want to transfer money", intent="transfer", confidence=0.9),
        IntentSample(text="What is my account balance", intent="balance", confidence=0.8),
        IntentSample(text="I need to make a payment", intent="payment", confidence=0.85),
        IntentSample(text="My card is not working", intent="card_issues", confidence=0.7),
        IntentSample(text="How do I open an account", intent="account", confidence=0.75)
    ]


@pytest.fixture
def sample_buffer_data():
    """Sample buffer data for testing."""
    samples = []
    intents = ["transfer", "balance", "payment", "card_issues", "account"]
    
    for i in range(50):
        sample = BufferSample(
            text=f"Sample text {i}",
            intent=intents[i % len(intents)],
            confidence=np.random.uniform(0.5, 1.0),
            timestamp=datetime.now() - timedelta(minutes=i),
            model_prediction="transfer",
            is_correct=np.random.choice([True, False]),
            feedback_received=np.random.choice([True, False]),
            priority_score=np.random.uniform(0, 1)
        )
        samples.append(sample)
    
    return samples


@pytest.fixture
def mock_openai_client():
    """Mock OpenAI client for testing."""
    mock_client = Mock()
    
    # Mock chat completion response
    mock_response = Mock()
    mock_response.choices = [Mock()]
    mock_response.choices[0].message = Mock()
    mock_response.choices[0].message.content = json.dumps({
        "intent": "transfer",
        "confidence": 0.9,
        "reasoning": "The user wants to transfer money."
    })
    mock_response.usage = Mock()
    mock_response.usage.prompt_tokens = 50
    mock_response.usage.completion_tokens = 20
    
    mock_client.chat.completions.create.return_value = mock_response
    
    return mock_client


@pytest.fixture
def mock_sentence_transformer():
    """Mock SentenceTransformer for testing."""
    mock_model = Mock()
    mock_model.encode.return_value = np.random.rand(5, 384)  # 5 sentences, 384 dimensions
    return mock_model


@pytest.fixture
def sample_torch_dataset():
    """Sample PyTorch dataset for testing."""
    from torch.utils.data import Dataset
    
    class SampleDataset(Dataset):
        def __init__(self, size=100):
            self.size = size
            self.intents = ["transfer", "balance", "payment", "card_issues", "account"]
        
        def __len__(self):
            return self.size
        
        def __getitem__(self, idx):
            return {
                "input_ids": torch.randint(0, 1000, (128,)),
                "attention_mask": torch.ones(128),
                "labels": torch.tensor(idx % len(self.intents)),
                "text": f"Sample text {idx}",
                "intent": self.intents[idx % len(self.intents)]
            }
    
    return SampleDataset()


@pytest.fixture
def temp_config_files(temp_dir):
    """Create temporary configuration files for testing."""
    config_dir = Path(temp_dir) / "config"
    config_dir.mkdir(exist_ok=True)
    
    # Model config
    model_config = {
        "student_model": {
            "model_name": "distilbert-base-uncased",
            "num_classes": 5,
            "max_length": 128,
            "dropout_rate": 0.1,
            "learning_rate": 2e-5
        },
        "teacher_model": {
            "model_name": "gpt-4",
            "api_key": "test-key",
            "max_tokens": 150,
            "temperature": 0.1
        },
        "confidence_estimator": {
            "methods": ["max_probability", "entropy"],
            "confidence_threshold": 0.8
        }
    }
    
    with open(config_dir / "model_config.yaml", "w") as f:
        yaml.dump(model_config, f)
    
    # Training config
    training_config = {
        "training": {
            "initial_epochs": 3,
            "batch_size": 16,
            "learning_rate": 2e-5
        },
        "buffer": {
            "max_size": 1000,
            "sampling_strategy": "stratified"
        },
        "quality_control": {
            "confidence_threshold": 0.7,
            "enable_text_quality": True
        }
    }
    
    with open(config_dir / "training_config.yaml", "w") as f:
        yaml.dump(training_config, f)
    
    return config_dir


@pytest.fixture(autouse=True)
def set_random_seeds():
    """Set random seeds for reproducible tests."""
    np.random.seed(42)
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(42)


@pytest.fixture
def disable_logging():
    """Disable logging during tests to reduce noise."""
    import logging
    logging.disable(logging.CRITICAL)
    yield
    logging.disable(logging.NOTSET)


# Test markers
def pytest_configure(config):
    """Configure pytest markers."""
    config.addinivalue_line(
        "markers", "unit: mark test as a unit test"
    )
    config.addinivalue_line(
        "markers", "integration: mark test as an integration test"
    )
    config.addinivalue_line(
        "markers", "slow: mark test as slow running"
    )
    config.addinivalue_line(
        "markers", "gpu: mark test as requiring GPU"
    )
    config.addinivalue_line(
        "markers", "api: mark test as requiring API access"
    )


# Custom assertions
def assert_model_output_shape(output, expected_batch_size, expected_num_classes):
    """Assert model output has correct shape."""
    assert output.shape == (expected_batch_size, expected_num_classes), \
        f"Expected shape ({expected_batch_size}, {expected_num_classes}), got {output.shape}"


def assert_confidence_range(confidence):
    """Assert confidence is in valid range [0, 1]."""
    assert 0 <= confidence <= 1, f"Confidence {confidence} not in range [0, 1]"


def assert_probability_distribution(probs, tolerance=1e-6):
    """Assert probabilities sum to 1."""
    prob_sum = np.sum(probs)
    assert abs(prob_sum - 1.0) < tolerance, f"Probabilities sum to {prob_sum}, not 1.0"