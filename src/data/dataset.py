"""
Dataset Loading and Preprocessing Module.

This module handles loading, preprocessing, and managing intent classification datasets
including BANKING77, CLINC150, and custom datasets for the adaptive learning framework.
"""

from typing import Dict, List, Tuple, Optional, Union, Any
import pandas as pd
import numpy as np
from pathlib import Path
import json
import logging
from dataclasses import dataclass
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer
import datasets
from datasets import Dataset as HFDataset, DatasetDict

logger = logging.getLogger(__name__)


@dataclass
class DatasetConfig:
    """Configuration for dataset loading and preprocessing."""
    dataset_name: str = "banking77"
    data_dir: str = "./data"
    max_seq_length: int = 128
    test_size: float = 0.2
    val_size: float = 0.1
    random_state: int = 42
    tokenizer_name: str = "distilbert-base-uncased"
    cache_dir: Optional[str] = None
    preprocessing: Dict[str, Any] = None
    
    def __post_init__(self):
        if self.preprocessing is None:
            self.preprocessing = {
                "lowercase": True,
                "remove_special_chars": False,
                "min_length": 3,
                "max_length": 512
            }


@dataclass
class IntentSample:
    """Single intent classification sample."""
    text: str
    intent: str
    intent_id: int
    split: str = "train"  # train, val, test
    metadata: Dict[str, Any] = None
    
    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}


class IntentDataset(Dataset):
    """PyTorch Dataset for intent classification."""
    
    def __init__(
        self,
        samples: List[IntentSample],
        tokenizer: AutoTokenizer,
        max_length: int = 128
    ):
        self.samples = samples
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        sample = self.samples[idx]
        
        # Tokenize text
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
            'labels': torch.tensor(sample.intent_id, dtype=torch.long),
            'text': sample.text,
            'intent': sample.intent
        }


class DatasetManager:
    """
    Manager for loading and preprocessing intent classification datasets.
    
    Supports popular datasets like BANKING77, CLINC150, and custom formats.
    """
    
    def __init__(self, config: DatasetConfig):
        self.config = config
        self.tokenizer = AutoTokenizer.from_pretrained(config.tokenizer_name)
        self.label_encoder = LabelEncoder()
        self.intent_to_id: Dict[str, int] = {}
        self.id_to_intent: Dict[int, str] = {}
        self.samples: Dict[str, List[IntentSample]] = {}
        
        logger.info(f"Initialized DatasetManager for {config.dataset_name}")
    
    def load_dataset(self) -> Dict[str, List[IntentSample]]:
        """
        Load and preprocess the specified dataset.
        
        Returns:
            Dictionary with train/val/test splits
        """
        dataset_name = self.config.dataset_name.lower()
        
        if dataset_name == "banking77":
            return self._load_banking77()
        elif dataset_name == "clinc150":
            return self._load_clinc150()
        elif dataset_name == "custom":
            return self._load_custom_dataset()
        else:
            raise ValueError(f"Unsupported dataset: {dataset_name}")
    
    def _load_banking77(self) -> Dict[str, List[IntentSample]]:
        """Load BANKING77 dataset."""
        try:
            # Try to load from HuggingFace datasets
            dataset = datasets.load_dataset("banking77")
            
            # Convert to our format
            all_samples = []
            
            for split_name, split_data in dataset.items():
                for item in split_data:
                    sample = IntentSample(
                        text=item["text"],
                        intent=item["label"],
                        intent_id=0,  # Will be set later
                        split=split_name,
                        metadata={"source": "banking77"}
                    )
                    all_samples.append(sample)
            
            # Process labels
            all_intents = [sample.intent for sample in all_samples]
            self.label_encoder.fit(all_intents)
            self._build_label_mappings()
            
            # Set intent IDs
            for sample in all_samples:
                sample.intent_id = self.intent_to_id[sample.intent]
            
            # Split samples by dataset split
            splits = {}
            for sample in all_samples:
                if sample.split not in splits:
                    splits[sample.split] = []
                splits[sample.split].append(sample)
            
            # If no validation split, create one from train
            if "validation" not in splits and "train" in splits:
                train_samples = splits["train"]
                train_split, val_split = train_test_split(
                    train_samples,
                    test_size=self.config.val_size,
                    random_state=self.config.random_state,
                    stratify=[s.intent for s in train_samples]
                )
                splits["train"] = train_split
                splits["validation"] = val_split
            
            self.samples = splits
            logger.info(f"Loaded BANKING77: {len(all_samples)} samples, {len(self.intent_to_id)} intents")
            
            return splits
            
        except Exception as e:
            logger.error(f"Failed to load BANKING77 from HuggingFace: {e}")
            return self._load_banking77_local()
    
    def _load_banking77_local(self) -> Dict[str, List[IntentSample]]:
        """Load BANKING77 from local files."""
        data_dir = Path(self.config.data_dir) / "raw" / "banking77"
        
        if not data_dir.exists():
            raise FileNotFoundError(f"BANKING77 data not found at {data_dir}")
        
        # Load train and test files
        train_file = data_dir / "train.csv"
        test_file = data_dir / "test.csv"
        
        all_samples = []
        
        # Load training data
        if train_file.exists():
            train_df = pd.read_csv(train_file)
            for _, row in train_df.iterrows():
                sample = IntentSample(
                    text=row["text"],
                    intent=row["category"],
                    intent_id=0,
                    split="train",
                    metadata={"source": "banking77_local"}
                )
                all_samples.append(sample)
        
        # Load test data
        if test_file.exists():
            test_df = pd.read_csv(test_file)
            for _, row in test_df.iterrows():
                sample = IntentSample(
                    text=row["text"],
                    intent=row["category"],
                    intent_id=0,
                    split="test",
                    metadata={"source": "banking77_local"}
                )
                all_samples.append(sample)
        
        return self._process_samples(all_samples)
    
    def _load_clinc150(self) -> Dict[str, List[IntentSample]]:
        """Load CLINC150 dataset."""
        try:
            # Try to load from HuggingFace datasets
            dataset = datasets.load_dataset("clinc_oos", "plus")
            
            all_samples = []
            
            for split_name, split_data in dataset.items():
                for item in split_data:
                    sample = IntentSample(
                        text=item["text"],
                        intent=item["intent"],
                        intent_id=0,
                        split=split_name,
                        metadata={"source": "clinc150"}
                    )
                    all_samples.append(sample)
            
            return self._process_samples(all_samples)
            
        except Exception as e:
            logger.error(f"Failed to load CLINC150 from HuggingFace: {e}")
            return self._load_clinc150_local()
    
    def _load_clinc150_local(self) -> Dict[str, List[IntentSample]]:
        """Load CLINC150 from local files."""
        data_dir = Path(self.config.data_dir) / "raw" / "clinc150"
        
        if not data_dir.exists():
            raise FileNotFoundError(f"CLINC150 data not found at {data_dir}")
        
        all_samples = []
        
        # Load JSON files
        for split in ["train", "val", "test"]:
            json_file = data_dir / f"data_{split}.json"
            if json_file.exists():
                with open(json_file, 'r') as f:
                    data = json.load(f)
                
                for item in data:
                    sample = IntentSample(
                        text=item[0],  # Text is first element
                        intent=item[1],  # Intent is second element
                        intent_id=0,
                        split="validation" if split == "val" else split,
                        metadata={"source": "clinc150_local"}
                    )
                    all_samples.append(sample)
        
        return self._process_samples(all_samples)
    
    def _load_custom_dataset(self) -> Dict[str, List[IntentSample]]:
        """Load custom dataset from local files."""
        data_dir = Path(self.config.data_dir) / "raw" / "custom"
        
        if not data_dir.exists():
            raise FileNotFoundError(f"Custom data not found at {data_dir}")
        
        all_samples = []
        
        # Try different formats
        csv_file = data_dir / "dataset.csv"
        json_file = data_dir / "dataset.json"
        
        if csv_file.exists():
            df = pd.read_csv(csv_file)
            for _, row in df.iterrows():
                sample = IntentSample(
                    text=row["text"],
                    intent=row["intent"],
                    intent_id=0,
                    split=row.get("split", "train"),
                    metadata={"source": "custom_csv"}
                )
                all_samples.append(sample)
        
        elif json_file.exists():
            with open(json_file, 'r') as f:
                data = json.load(f)
            
            for item in data:
                sample = IntentSample(
                    text=item["text"],
                    intent=item["intent"],
                    intent_id=0,
                    split=item.get("split", "train"),
                    metadata={"source": "custom_json"}
                )
                all_samples.append(sample)
        
        else:
            raise FileNotFoundError("No dataset files found in custom directory")
        
        return self._process_samples(all_samples)
    
    def _process_samples(self, samples: List[IntentSample]) -> Dict[str, List[IntentSample]]:
        """Process and split samples."""
        # Apply preprocessing
        samples = self._preprocess_samples(samples)
        
        # Build label mappings
        all_intents = list(set(sample.intent for sample in samples))
        self.label_encoder.fit(all_intents)
        self._build_label_mappings()
        
        # Set intent IDs
        for sample in samples:
            sample.intent_id = self.intent_to_id[sample.intent]
        
        # Split by existing splits or create new ones
        splits = {}
        for sample in samples:
            if sample.split not in splits:
                splits[sample.split] = []
            splits[sample.split].append(sample)
        
        # Create validation split if needed
        if "validation" not in splits and "train" in splits:
            train_samples = splits["train"]
            if len(train_samples) > 10:  # Only split if we have enough samples
                train_split, val_split = train_test_split(
                    train_samples,
                    test_size=self.config.val_size,
                    random_state=self.config.random_state,
                    stratify=[s.intent for s in train_samples]
                )
                splits["train"] = train_split
                splits["validation"] = val_split
        
        # Create test split if needed
        if "test" not in splits and "train" in splits:
            train_samples = splits["train"]
            if len(train_samples) > 10:
                train_split, test_split = train_test_split(
                    train_samples,
                    test_size=self.config.test_size,
                    random_state=self.config.random_state,
                    stratify=[s.intent for s in train_samples]
                )
                splits["train"] = train_split
                splits["test"] = test_split
        
        self.samples = splits
        
        total_samples = sum(len(split_samples) for split_samples in splits.values())
        logger.info(f"Processed dataset: {total_samples} samples, {len(self.intent_to_id)} intents")
        
        return splits
    
    def _preprocess_samples(self, samples: List[IntentSample]) -> List[IntentSample]:
        """Apply preprocessing to samples."""
        processed_samples = []
        
        for sample in samples:
            text = sample.text
            
            # Apply preprocessing
            if self.config.preprocessing.get("lowercase", True):
                text = text.lower()
            
            if self.config.preprocessing.get("remove_special_chars", False):
                import re
                text = re.sub(r'[^a-zA-Z0-9\s]', '', text)
            
            # Length filtering
            min_length = self.config.preprocessing.get("min_length", 3)
            max_length = self.config.preprocessing.get("max_length", 512)
            
            if len(text.split()) < min_length or len(text) > max_length:
                continue
            
            # Create processed sample
            processed_sample = IntentSample(
                text=text.strip(),
                intent=sample.intent,
                intent_id=sample.intent_id,
                split=sample.split,
                metadata=sample.metadata
            )
            processed_samples.append(processed_sample)
        
        logger.info(f"Preprocessing: {len(samples)} -> {len(processed_samples)} samples")
        return processed_samples
    
    def _build_label_mappings(self):
        """Build intent to ID mappings."""
        unique_intents = self.label_encoder.classes_
        self.intent_to_id = {intent: idx for idx, intent in enumerate(unique_intents)}
        self.id_to_intent = {idx: intent for intent, idx in self.intent_to_id.items()}
    
    def get_dataloader(
        self,
        split: str = "train",
        batch_size: int = 16,
        shuffle: bool = True,
        num_workers: int = 0
    ) -> DataLoader:
        """
        Get PyTorch DataLoader for a specific split.
        
        Args:
            split: Dataset split (train, validation, test)
            batch_size: Batch size
            shuffle: Whether to shuffle data
            num_workers: Number of worker processes
            
        Returns:
            PyTorch DataLoader
        """
        if split not in self.samples:
            raise ValueError(f"Split '{split}' not found. Available: {list(self.samples.keys())}")
        
        dataset = IntentDataset(
            samples=self.samples[split],
            tokenizer=self.tokenizer,
            max_length=self.config.max_seq_length
        )
        
        return DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available()
        )
    
    def get_intent_examples(self, intent: str, max_examples: int = 5) -> List[str]:
        """Get example utterances for a specific intent."""
        examples = []
        
        for split_samples in self.samples.values():
            for sample in split_samples:
                if sample.intent == intent and len(examples) < max_examples:
                    examples.append(sample.text)
        
        return examples
    
    def get_dataset_statistics(self) -> Dict[str, Any]:
        """Get dataset statistics."""
        stats = {
            "total_samples": sum(len(samples) for samples in self.samples.values()),
            "num_intents": len(self.intent_to_id),
            "splits": {}
        }
        
        for split, samples in self.samples.items():
            intent_counts = {}
            text_lengths = []
            
            for sample in samples:
                intent_counts[sample.intent] = intent_counts.get(sample.intent, 0) + 1
                text_lengths.append(len(sample.text.split()))
            
            stats["splits"][split] = {
                "num_samples": len(samples),
                "num_intents": len(intent_counts),
                "intent_distribution": intent_counts,
                "avg_text_length": np.mean(text_lengths) if text_lengths else 0,
                "text_length_std": np.std(text_lengths) if text_lengths else 0
            }
        
        return stats
    
    def save_processed_dataset(self, path: Union[str, Path]):
        """Save processed dataset to disk."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        # Prepare data for saving
        dataset_data = {
            "config": self.config.__dict__,
            "intent_to_id": self.intent_to_id,
            "id_to_intent": self.id_to_intent,
            "samples": {}
        }
        
        for split, samples in self.samples.items():
            dataset_data["samples"][split] = [
                {
                    "text": sample.text,
                    "intent": sample.intent,
                    "intent_id": sample.intent_id,
                    "metadata": sample.metadata
                }
                for sample in samples
            ]
        
        with open(path, 'w') as f:
            json.dump(dataset_data, f, indent=2)
        
        logger.info(f"Dataset saved to {path}")
    
    def load_processed_dataset(self, path: Union[str, Path]):
        """Load processed dataset from disk."""
        path = Path(path)
        
        if not path.exists():
            raise FileNotFoundError(f"Dataset file not found: {path}")
        
        with open(path, 'r') as f:
            dataset_data = json.load(f)
        
        # Restore mappings
        self.intent_to_id = dataset_data["intent_to_id"]
        self.id_to_intent = {int(k): v for k, v in dataset_data["id_to_intent"].items()}
        
        # Restore samples
        self.samples = {}
        for split, samples_data in dataset_data["samples"].items():
            self.samples[split] = [
                IntentSample(
                    text=sample_data["text"],
                    intent=sample_data["intent"],
                    intent_id=sample_data["intent_id"],
                    split=split,
                    metadata=sample_data["metadata"]
                )
                for sample_data in samples_data
            ]
        
        logger.info(f"Dataset loaded from {path}")


# Utility functions for dataset management
def create_few_shot_examples(
    dataset_manager: DatasetManager,
    num_examples_per_intent: int = 2
) -> Dict[str, List[str]]:
    """Create few-shot examples for each intent."""
    few_shot_examples = {}
    
    for intent in dataset_manager.intent_to_id.keys():
        examples = dataset_manager.get_intent_examples(intent, num_examples_per_intent)
        few_shot_examples[intent] = examples
    
    return few_shot_examples


def balance_dataset(samples: List[IntentSample], max_samples_per_intent: int = 100) -> List[IntentSample]:
    """Balance dataset by limiting samples per intent."""
    intent_counts = {}
    balanced_samples = []
    
    for sample in samples:
        intent = sample.intent
        if intent not in intent_counts:
            intent_counts[intent] = 0
        
        if intent_counts[intent] < max_samples_per_intent:
            balanced_samples.append(sample)
            intent_counts[intent] += 1
    
    return balanced_samples