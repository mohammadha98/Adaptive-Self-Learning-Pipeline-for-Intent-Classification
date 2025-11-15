# ML-in-LLM: Adaptive Self-Learning Pipeline for Intent Classification

A sophisticated machine learning pipeline that combines student-teacher learning with adaptive confidence gating for efficient intent classification. The system dynamically learns from both labeled data and teacher model feedback, optimizing performance while minimizing computational costs.

## 🚀 Features

- **Adaptive Student-Teacher Learning**: Combines lightweight student models with powerful teacher models (GPT-3.5/4)
- **Confidence-Based Gating**: Intelligent routing between student and teacher models based on prediction confidence
- **Online Learning**: Continuous improvement through experience replay and synthetic data generation
- **Quality Control**: Multi-layered filtering system for training data quality assurance
- **Comprehensive Metrics**: Detailed performance tracking and experiment logging
- **Modular Architecture**: Easily extensible and configurable components
- **Production Ready**: Async inference pipeline with caching and rate limiting

## 📋 Table of Contents

- [Installation](#installation)
- [Quick Start](#quick-start)
- [Architecture](#architecture)
- [Configuration](#configuration)
- [Usage Examples](#usage-examples)
- [Experiments](#experiments)
- [API Reference](#api-reference)
- [Testing](#testing)
- [Contributing](#contributing)
- [License](#license)

## 🛠️ Installation

### Prerequisites

- Python 3.8+
- PyTorch 1.9+
- CUDA (optional, for GPU acceleration)
- OpenAI API key (for teacher models)

### Setup

1. **Clone the repository**
   ```bash
   git clone https://github.com/your-username/ml-in-llm.git
   cd ml-in-llm
   ```

2. **Create virtual environment**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Install in development mode**
   ```bash
   pip install -e .
   ```

5. **Set up environment variables**
   ```bash
   cp .env.example .env
   # Edit .env with your API keys and configurations
   ```

### Environment Variables

Create a `.env` file with the following variables:

```env
# OpenAI Configuration
OPENAI_API_KEY=your_openai_api_key_here
OPENAI_ORG_ID=your_org_id_here  # Optional

# Model Configuration
DEFAULT_STUDENT_MODEL=distilbert-base-uncased
DEFAULT_TEACHER_MODEL=gpt-3.5-turbo

# Experiment Tracking
MLFLOW_TRACKING_URI=file:./mlruns
WANDB_PROJECT=ml-in-llm
WANDB_ENTITY=your_wandb_entity  # Optional

# Logging
LOG_LEVEL=INFO
LOG_FILE=logs/ml_in_llm.log
```

## 🚀 Quick Start

### Basic Usage

```python
from src.inference.pipeline import AdaptiveInferencePipeline
from src.models.student_model import StudentModelConfig
from src.models.teacher_model import TeacherModelConfig
from src.inference.confidence_gating import GatingConfig

# Configure models
student_config = StudentModelConfig(
    model_name="distilbert-base-uncased",
    num_classes=77,  # Banking77 dataset
    max_length=128
)

teacher_config = TeacherModelConfig(
    model_name="gpt-3.5-turbo",
    api_key="your-api-key"
)

gating_config = GatingConfig(
    strategy="threshold",
    confidence_threshold=0.8
)

# Initialize pipeline
pipeline = AdaptiveInferencePipeline(
    student_config=student_config,
    teacher_config=teacher_config,
    gating_config=gating_config
)

# Make predictions
result = pipeline.predict("I want to check my account balance")
print(f"Intent: {result.predicted_class}")
print(f"Confidence: {result.confidence}")
print(f"Used model: {result.model_used}")
```

### Running Experiments

```bash
# Run Banking77 experiment
python experiments/run_banking77.py config/banking77_config.yaml

# Run with custom configuration
python experiments/run_banking77.py --config custom_config.yaml --output results/
```

## 🏗️ Architecture

The system consists of several key components:

### Core Components

1. **Student Model** (`src/models/student_model.py`)
   - Lightweight transformer model (DistilBERT, BERT, etc.)
   - Fast inference for common queries
   - Continuously updated through online learning

2. **Teacher Model** (`src/models/teacher_model.py`)
   - Large language model (GPT-3.5/4, Claude, etc.)
   - High-quality predictions for complex queries
   - Provides training data for student model

3. **Confidence Estimator** (`src/models/confidence_estimator.py`)
   - Multiple estimation strategies (entropy, temperature scaling, etc.)
   - Calibrated confidence scores
   - Supports Monte Carlo dropout

4. **Confidence Gating** (`src/inference/confidence_gating.py`)
   - Intelligent routing between models
   - Adaptive thresholds
   - Cost-performance optimization

### Data Pipeline

1. **Dataset Management** (`src/data/dataset.py`)
   - Support for Banking77, CLINC150, and custom datasets
   - Preprocessing and tokenization
   - Few-shot learning support

2. **Experience Buffer** (`src/data/buffer.py`)
   - Stores prediction history
   - Multiple sampling strategies
   - Priority-based replay

3. **Data Augmentation** (`src/data/augmentation.py`)
   - Synonym replacement
   - Back-translation
   - Paraphrasing with LLMs

### Training System

1. **Online Trainer** (`src/training/trainer.py`)
   - Continuous learning from new data
   - Periodic retraining
   - Synthetic data generation

2. **Quality Control** (`src/training/quality_control.py`)
   - Multi-layered filtering
   - Confidence, consistency, and novelty filters
   - Automated quality assessment

### Utilities

1. **Metrics Collection** (`src/utils/metrics.py`)
   - Comprehensive performance tracking
   - Cost analysis
   - System monitoring

2. **Experiment Tracking** (`src/utils/experiment_tracker.py`)
   - MLflow and Weights & Biases integration
   - Hyperparameter logging
   - Model versioning

3. **Logging** (`src/utils/logging_utils.py`)
   - Structured logging
   - Performance monitoring
   - Error tracking

## ⚙️ Configuration

### Model Configuration

```yaml
# config/model_config.yaml
student_model:
  model_name: "distilbert-base-uncased"
  num_classes: 77
  max_length: 128
  dropout: 0.1
  learning_rate: 2e-5

teacher_model:
  model_name: "gpt-3.5-turbo"
  temperature: 0.7
  max_tokens: 150
  timeout: 30
  retry_attempts: 3

confidence_estimator:
  method: "temperature_scaling"
  calibration_samples: 1000
  temperature_init: 1.0
```

### Training Configuration

```yaml
# config/training_config.yaml
training:
  batch_size: 32
  learning_rate: 2e-5
  num_epochs: 10
  warmup_steps: 500
  weight_decay: 0.01
  
  # Online learning
  retrain_interval: 1000
  buffer_size: 10000
  min_samples_retrain: 100

quality_control:
  enable_confidence_filter: true
  confidence_threshold: 0.7
  enable_consistency_filter: true
  consistency_threshold: 0.8
  enable_novelty_filter: true
  novelty_threshold: 0.3

gating:
  strategy: "adaptive"
  initial_threshold: 0.8
  adaptation_rate: 0.01
  cost_weight: 0.1
```

## 📚 Usage Examples

### 1. Basic Intent Classification

```python
from src.inference.pipeline import AdaptiveInferencePipeline

# Initialize with default configuration
pipeline = AdaptiveInferencePipeline.from_config("config/default_config.yaml")

# Single prediction
result = pipeline.predict("I want to transfer money to my friend")
print(f"Intent: {result.predicted_class}")
print(f"Confidence: {result.confidence:.3f}")

# Batch prediction
queries = [
    "Check my account balance",
    "I lost my credit card",
    "How to apply for a loan?"
]
results = pipeline.predict_batch(queries)
for query, result in zip(queries, results):
    print(f"'{query}' -> {result.predicted_class} ({result.confidence:.3f})")
```

### 2. Training with Custom Data

```python
from src.training.trainer import OnlineTrainer
from src.data.dataset import DatasetManager

# Load dataset
dataset_manager = DatasetManager.from_config("config/data_config.yaml")
train_loader = dataset_manager.get_train_dataloader()

# Initialize trainer
trainer = OnlineTrainer.from_config("config/training_config.yaml")

# Train model
training_metrics = trainer.train(train_loader, num_epochs=5)
print(f"Final training loss: {training_metrics['final_loss']:.4f}")
```

### 3. Experiment Tracking

```python
from src.utils.experiment_tracker import ExperimentTracker, track_experiment

# Initialize tracker
tracker = ExperimentTracker.from_config("config/tracking_config.yaml")

# Use as context manager
with tracker.start_run("intent_classification_experiment"):
    # Log hyperparameters
    tracker.log_parameters({
        "learning_rate": 2e-5,
        "batch_size": 32,
        "model_name": "distilbert-base-uncased"
    })
    
    # Train model and log metrics
    for epoch in range(10):
        # ... training code ...
        tracker.log_metrics({
            "train_loss": train_loss,
            "val_accuracy": val_accuracy
        }, step=epoch)

# Or use as decorator
@track_experiment("config/tracking_config.yaml")
def run_experiment():
    # Your experiment code here
    return {"accuracy": 0.85, "f1_score": 0.82}
```

### 4. Custom Confidence Gating

```python
from src.inference.confidence_gating import ConfidenceGating, GatingConfig

# Configure adaptive gating
gating_config = GatingConfig(
    strategy="adaptive",
    initial_threshold=0.8,
    adaptation_rate=0.01,
    cost_weight=0.1
)

gating = ConfidenceGating(gating_config)

# Use in prediction loop
for query in queries:
    student_pred = student_model.predict(query)
    
    if gating.should_escalate(student_pred.confidence, query):
        # Use teacher model
        final_pred = teacher_model.predict(query)
        model_used = "teacher"
    else:
        # Use student prediction
        final_pred = student_pred
        model_used = "student"
    
    # Update gating statistics
    gating.update_statistics(student_pred.confidence, model_used == "teacher")
```

## 🧪 Experiments

### Running Pre-configured Experiments

The project includes several pre-configured experiments:

#### Banking77 Intent Classification

```bash
# Basic experiment
python experiments/run_banking77.py config/banking77_config.yaml

# With custom parameters
python experiments/run_banking77.py config/banking77_config.yaml \
    --output results/banking77_experiment \
    --seed 42 \
    --device cuda
```

#### Custom Dataset Experiment

```bash
# Prepare your dataset in the required format
python experiments/run_custom_dataset.py \
    --data_path data/custom_dataset.json \
    --config config/custom_config.yaml \
    --output results/custom_experiment
```

### Experiment Configuration

Create custom experiment configurations:

```yaml
# experiments/configs/my_experiment.yaml
experiment:
  name: "my_intent_classification"
  seed: 42
  device: "cuda"

data:
  dataset_name: "banking77"
  train_size: 0.8
  val_size: 0.1
  test_size: 0.1
  max_samples: null  # Use all data

model:
  student:
    model_name: "distilbert-base-uncased"
    num_classes: 77
    max_length: 128
  teacher:
    model_name: "gpt-3.5-turbo"
    temperature: 0.7

training:
  batch_size: 32
  learning_rate: 2e-5
  num_epochs: 10
  warmup_steps: 500

gating:
  strategy: "adaptive"
  initial_threshold: 0.8

tracking:
  enable_mlflow: true
  enable_wandb: false
  experiment_name: "banking77_adaptive_gating"

output:
  results_dir: "results/my_experiment"
  save_model: true
  save_predictions: true
```

### Analyzing Results

Use the provided Jupyter notebook for result analysis:

```bash
jupyter notebook experiments/analysis.ipynb
```

The notebook includes:
- Performance comparison between models
- Cost analysis
- Confidence calibration plots
- Error analysis
- Gating strategy effectiveness

## 📖 API Reference

### Core Classes

#### AdaptiveInferencePipeline

```python
class AdaptiveInferencePipeline:
    def __init__(self, student_config, teacher_config, gating_config, **kwargs):
        """Initialize the adaptive inference pipeline."""
    
    def predict(self, text: str) -> PredictionResponse:
        """Make a single prediction."""
    
    def predict_batch(self, texts: List[str]) -> List[PredictionResponse]:
        """Make batch predictions."""
    
    async def predict_async(self, text: str) -> PredictionResponse:
        """Make asynchronous prediction."""
    
    def add_feedback(self, text: str, true_label: str, predicted_label: str):
        """Add feedback for continuous learning."""
```

#### StudentModel

```python
class StudentModel:
    def __init__(self, config: StudentModelConfig):
        """Initialize student model."""
    
    def predict(self, text: str) -> Dict[str, Any]:
        """Make prediction on single text."""
    
    def predict_batch(self, texts: List[str]) -> List[Dict[str, Any]]:
        """Make batch predictions."""
    
    def train_step(self, batch) -> Dict[str, float]:
        """Perform single training step."""
    
    def save_model(self, path: str):
        """Save model to disk."""
    
    @classmethod
    def load_model(cls, path: str) -> 'StudentModel':
        """Load model from disk."""
```

#### TeacherModel

```python
class TeacherModel:
    def __init__(self, config: TeacherModelConfig):
        """Initialize teacher model."""
    
    def predict(self, text: str) -> TeacherResponse:
        """Make prediction with detailed response."""
    
    def predict_batch(self, texts: List[str]) -> List[TeacherResponse]:
        """Make batch predictions."""
    
    async def predict_async(self, text: str) -> TeacherResponse:
        """Make asynchronous prediction."""
```

### Configuration Classes

All configuration classes support:
- YAML/JSON serialization
- Validation with helpful error messages
- Default value handling
- Environment variable substitution

```python
# Example configuration usage
config = StudentModelConfig.from_yaml("config/student_config.yaml")
config.learning_rate = 1e-4  # Modify parameters
config.save("config/modified_config.yaml")
```

## 🧪 Testing

The project includes comprehensive test coverage for all components.

### Running Tests

```bash
# Run all tests
pytest

# Run with coverage
pytest --cov=src --cov-report=html

# Run specific test modules
pytest tests/test_models/
pytest tests/test_inference/
pytest tests/test_training/

# Run integration tests
pytest tests/ -m integration

# Run with verbose output
pytest -v tests/test_models/test_student_model.py
```

### Test Structure

```
tests/
├── conftest.py              # Shared fixtures and configuration
├── test_models/             # Model component tests
├── test_data/               # Data pipeline tests
├── test_training/           # Training system tests
├── test_inference/          # Inference pipeline tests
├── test_utils/              # Utility function tests
└── test_experiments/        # Experiment script tests
```

### Writing Custom Tests

```python
import pytest
from src.models.student_model import StudentModel, StudentModelConfig

def test_custom_model_behavior():
    """Test custom model behavior."""
    config = StudentModelConfig(
        model_name="distilbert-base-uncased",
        num_classes=10
    )
    
    model = StudentModel(config)
    
    # Test prediction
    result = model.predict("test input")
    assert "predicted_class" in result
    assert "confidence" in result
    assert 0 <= result["confidence"] <= 1
```

### Fixtures

The test suite provides many useful fixtures:

```python
def test_with_fixtures(sample_dataset, temp_config_file, mock_openai_client):
    """Example test using provided fixtures."""
    # sample_dataset: Pre-loaded test dataset
    # temp_config_file: Temporary configuration file
    # mock_openai_client: Mocked OpenAI API client
    pass
```

## 🤝 Contributing

We welcome contributions! Please see our [Contributing Guidelines](CONTRIBUTING.md) for details.

### Development Setup

1. Fork the repository
2. Create a feature branch: `git checkout -b feature-name`
3. Install development dependencies: `pip install -r requirements-dev.txt`
4. Make your changes
5. Run tests: `pytest`
6. Run linting: `flake8 src/ tests/`
7. Run type checking: `mypy src/`
8. Commit your changes: `git commit -am 'Add feature'`
9. Push to the branch: `git push origin feature-name`
10. Submit a pull request

### Code Style

- Follow PEP 8 style guidelines
- Use type hints for all functions
- Write docstrings for all public methods
- Maintain test coverage above 90%
- Use meaningful variable and function names

### Adding New Features

When adding new features:

1. Create comprehensive tests first (TDD approach)
2. Update configuration schemas if needed
3. Add documentation and examples
4. Update the changelog
5. Consider backward compatibility

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- Hugging Face Transformers for the transformer models
- OpenAI for the GPT models
- MLflow and Weights & Biases for experiment tracking
- The Banking77 and CLINC150 dataset creators
- The open-source community for inspiration and tools

## 📞 Support

- **Documentation**: [Full documentation](https://your-docs-site.com)
- **Issues**: [GitHub Issues](https://github.com/your-username/ml-in-llm/issues)
- **Discussions**: [GitHub Discussions](https://github.com/your-username/ml-in-llm/discussions)
- **Email**: support@your-domain.com

## 🗺️ Roadmap

### Upcoming Features

- [ ] Support for more transformer architectures
- [ ] Integration with more LLM providers (Anthropic, Cohere)
- [ ] Advanced ensemble methods
- [ ] Real-time model monitoring
- [ ] Automated hyperparameter tuning
- [ ] Multi-language support
- [ ] Federated learning capabilities

### Version History

- **v1.0.0**: Initial release with basic student-teacher learning
- **v1.1.0**: Added adaptive confidence gating
- **v1.2.0**: Implemented online learning and experience replay
- **v1.3.0**: Added comprehensive quality control
- **v2.0.0**: Complete architecture redesign with async support

---

**Happy Learning! 🚀**

For more information, visit our [documentation](https://your-docs-site.com) or check out the [examples](examples/) directory.