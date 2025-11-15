"""
Data Augmentation and Synthetic Data Generation Module.

This module implements various data augmentation techniques including
LLM-based paraphrase generation, back-translation, and rule-based augmentation
for intent classification datasets.
"""

from typing import Dict, List, Tuple, Optional, Union, Any
import random
import logging
from dataclasses import dataclass
from abc import ABC, abstractmethod
import numpy as np
import torch
from transformers import pipeline, AutoTokenizer, AutoModelForSeq2SeqLM
import openai
from tenacity import retry, stop_after_attempt, wait_exponential
import json
import re

from ..models.teacher_model import TeacherModel
from .dataset import IntentSample

logger = logging.getLogger(__name__)


@dataclass
class AugmentationConfig:
    """Configuration for data augmentation."""
    # LLM-based augmentation
    use_teacher_model: bool = True
    paraphrases_per_sample: int = 3
    teacher_temperature: float = 0.7
    
    # Back-translation
    use_back_translation: bool = False
    back_translation_languages: List[str] = None
    
    # Rule-based augmentation
    use_synonym_replacement: bool = True
    synonym_replacement_prob: float = 0.1
    
    use_random_insertion: bool = True
    random_insertion_prob: float = 0.1
    
    use_random_swap: bool = True
    random_swap_prob: float = 0.1
    
    use_random_deletion: bool = True
    random_deletion_prob: float = 0.1
    
    # Quality control
    min_similarity_threshold: float = 0.7
    max_similarity_threshold: float = 0.95
    min_length_ratio: float = 0.5
    max_length_ratio: float = 2.0
    
    # Filtering
    filter_duplicates: bool = True
    filter_by_confidence: bool = True
    min_confidence: float = 0.8
    
    def __post_init__(self):
        if self.back_translation_languages is None:
            self.back_translation_languages = ["fr", "de", "es"]


class BaseAugmenter(ABC):
    """Abstract base class for data augmenters."""
    
    @abstractmethod
    def augment(self, sample: IntentSample, num_augmentations: int = 1) -> List[IntentSample]:
        """Generate augmented samples."""
        pass


class TeacherModelAugmenter(BaseAugmenter):
    """Augmenter using teacher LLM for paraphrase generation."""
    
    def __init__(self, teacher_model: TeacherModel, config: AugmentationConfig):
        self.teacher_model = teacher_model
        self.config = config
        
    def augment(self, sample: IntentSample, num_augmentations: int = 1) -> List[IntentSample]:
        """Generate paraphrases using teacher model."""
        try:
            # Generate paraphrases
            paraphrases = self.teacher_model.generate_paraphrases(
                utterance=sample.text,
                intent=sample.intent,
                num_paraphrases=num_augmentations
            )
            
            augmented_samples = []
            for i, paraphrase in enumerate(paraphrases):
                if paraphrase and paraphrase.strip():
                    augmented_sample = IntentSample(
                        text=paraphrase.strip(),
                        intent=sample.intent,
                        intent_id=sample.intent_id,
                        split=sample.split,
                        metadata={
                            **sample.metadata,
                            "augmentation_method": "teacher_paraphrase",
                            "original_text": sample.text,
                            "augmentation_index": i
                        }
                    )
                    augmented_samples.append(augmented_sample)
            
            return augmented_samples
            
        except Exception as e:
            logger.error(f"Teacher model augmentation failed: {e}")
            return []


class BackTranslationAugmenter(BaseAugmenter):
    """Augmenter using back-translation for paraphrase generation."""
    
    def __init__(self, config: AugmentationConfig):
        self.config = config
        self.translation_pipelines = {}
        self._initialize_pipelines()
    
    def _initialize_pipelines(self):
        """Initialize translation pipelines."""
        try:
            # Initialize translation models for each language
            for lang in self.config.back_translation_languages:
                # Forward translation (en -> lang)
                forward_model = f"Helsinki-NLP/opus-mt-en-{lang}"
                self.translation_pipelines[f"en-{lang}"] = pipeline(
                    "translation", 
                    model=forward_model,
                    device=0 if torch.cuda.is_available() else -1
                )
                
                # Backward translation (lang -> en)
                backward_model = f"Helsinki-NLP/opus-mt-{lang}-en"
                self.translation_pipelines[f"{lang}-en"] = pipeline(
                    "translation",
                    model=backward_model,
                    device=0 if torch.cuda.is_available() else -1
                )
                
            logger.info(f"Initialized back-translation for languages: {self.config.back_translation_languages}")
            
        except Exception as e:
            logger.error(f"Failed to initialize back-translation pipelines: {e}")
            self.translation_pipelines = {}
    
    def augment(self, sample: IntentSample, num_augmentations: int = 1) -> List[IntentSample]:
        """Generate back-translated paraphrases."""
        if not self.translation_pipelines:
            return []
        
        augmented_samples = []
        
        for i in range(num_augmentations):
            # Randomly select a language for back-translation
            lang = random.choice(self.config.back_translation_languages)
            
            try:
                # Forward translation
                forward_key = f"en-{lang}"
                if forward_key not in self.translation_pipelines:
                    continue
                
                translated = self.translation_pipelines[forward_key](sample.text)
                if not translated or not translated[0].get('translation_text'):
                    continue
                
                intermediate_text = translated[0]['translation_text']
                
                # Backward translation
                backward_key = f"{lang}-en"
                if backward_key not in self.translation_pipelines:
                    continue
                
                back_translated = self.translation_pipelines[backward_key](intermediate_text)
                if not back_translated or not back_translated[0].get('translation_text'):
                    continue
                
                final_text = back_translated[0]['translation_text']
                
                # Create augmented sample
                augmented_sample = IntentSample(
                    text=final_text.strip(),
                    intent=sample.intent,
                    intent_id=sample.intent_id,
                    split=sample.split,
                    metadata={
                        **sample.metadata,
                        "augmentation_method": "back_translation",
                        "intermediate_language": lang,
                        "original_text": sample.text,
                        "augmentation_index": i
                    }
                )
                augmented_samples.append(augmented_sample)
                
            except Exception as e:
                logger.error(f"Back-translation failed for language {lang}: {e}")
                continue
        
        return augmented_samples


class RuleBasedAugmenter(BaseAugmenter):
    """Rule-based text augmentation using various techniques."""
    
    def __init__(self, config: AugmentationConfig):
        self.config = config
        self.synonyms = self._load_synonyms()
    
    def _load_synonyms(self) -> Dict[str, List[str]]:
        """Load synonym dictionary (simplified version)."""
        # In a real implementation, you would load from WordNet or a synonym database
        return {
            "good": ["great", "excellent", "fine", "nice", "wonderful"],
            "bad": ["terrible", "awful", "poor", "horrible"],
            "big": ["large", "huge", "enormous", "massive"],
            "small": ["tiny", "little", "mini", "compact"],
            "fast": ["quick", "rapid", "swift", "speedy"],
            "slow": ["sluggish", "gradual", "leisurely"],
            "help": ["assist", "aid", "support"],
            "money": ["cash", "funds", "currency", "payment"],
            "buy": ["purchase", "acquire", "get"],
            "sell": ["trade", "exchange", "offer"]
        }
    
    def augment(self, sample: IntentSample, num_augmentations: int = 1) -> List[IntentSample]:
        """Generate rule-based augmentations."""
        augmented_samples = []
        
        for i in range(num_augmentations):
            augmented_text = sample.text
            
            # Apply different augmentation techniques
            if self.config.use_synonym_replacement and random.random() < self.config.synonym_replacement_prob:
                augmented_text = self._synonym_replacement(augmented_text)
            
            if self.config.use_random_insertion and random.random() < self.config.random_insertion_prob:
                augmented_text = self._random_insertion(augmented_text)
            
            if self.config.use_random_swap and random.random() < self.config.random_swap_prob:
                augmented_text = self._random_swap(augmented_text)
            
            if self.config.use_random_deletion and random.random() < self.config.random_deletion_prob:
                augmented_text = self._random_deletion(augmented_text)
            
            # Only add if text changed
            if augmented_text != sample.text and augmented_text.strip():
                augmented_sample = IntentSample(
                    text=augmented_text.strip(),
                    intent=sample.intent,
                    intent_id=sample.intent_id,
                    split=sample.split,
                    metadata={
                        **sample.metadata,
                        "augmentation_method": "rule_based",
                        "original_text": sample.text,
                        "augmentation_index": i
                    }
                )
                augmented_samples.append(augmented_sample)
        
        return augmented_samples
    
    def _synonym_replacement(self, text: str) -> str:
        """Replace words with synonyms."""
        words = text.split()
        new_words = words.copy()
        
        # Randomly replace words with synonyms
        for i, word in enumerate(words):
            word_lower = word.lower().strip('.,!?;')
            if word_lower in self.synonyms and random.random() < 0.3:
                synonym = random.choice(self.synonyms[word_lower])
                # Preserve original case
                if word.isupper():
                    new_words[i] = synonym.upper()
                elif word.istitle():
                    new_words[i] = synonym.capitalize()
                else:
                    new_words[i] = synonym
        
        return ' '.join(new_words)
    
    def _random_insertion(self, text: str) -> str:
        """Randomly insert words."""
        words = text.split()
        
        # Insert random synonyms
        for _ in range(random.randint(1, max(1, len(words) // 5))):
            # Find a word that has synonyms
            available_words = [w for w in words if w.lower().strip('.,!?;') in self.synonyms]
            if available_words:
                word = random.choice(available_words)
                word_lower = word.lower().strip('.,!?;')
                synonym = random.choice(self.synonyms[word_lower])
                
                # Insert at random position
                insert_pos = random.randint(0, len(words))
                words.insert(insert_pos, synonym)
        
        return ' '.join(words)
    
    def _random_swap(self, text: str) -> str:
        """Randomly swap adjacent words."""
        words = text.split()
        
        if len(words) < 2:
            return text
        
        # Perform random swaps
        for _ in range(random.randint(1, max(1, len(words) // 5))):
            idx1 = random.randint(0, len(words) - 2)
            idx2 = idx1 + 1
            words[idx1], words[idx2] = words[idx2], words[idx1]
        
        return ' '.join(words)
    
    def _random_deletion(self, text: str) -> str:
        """Randomly delete words."""
        words = text.split()
        
        if len(words) <= 2:
            return text
        
        # Delete random words (but keep at least 2 words)
        num_deletions = random.randint(1, max(1, len(words) // 4))
        indices_to_delete = random.sample(range(len(words)), min(num_deletions, len(words) - 2))
        
        new_words = [word for i, word in enumerate(words) if i not in indices_to_delete]
        
        return ' '.join(new_words)


class SyntheticDataGenerator:
    """
    Main class for generating synthetic training data.
    
    Combines multiple augmentation techniques and applies quality control.
    """
    
    def __init__(
        self,
        config: AugmentationConfig,
        teacher_model: Optional[TeacherModel] = None
    ):
        self.config = config
        self.augmenters: List[BaseAugmenter] = []
        
        # Initialize augmenters based on config
        if config.use_teacher_model and teacher_model:
            self.augmenters.append(TeacherModelAugmenter(teacher_model, config))
        
        if config.use_back_translation:
            self.augmenters.append(BackTranslationAugmenter(config))
        
        # Always include rule-based augmenter
        self.augmenters.append(RuleBasedAugmenter(config))
        
        logger.info(f"Initialized SyntheticDataGenerator with {len(self.augmenters)} augmenters")
    
    def generate_synthetic_data(
        self,
        samples: List[IntentSample],
        augmentations_per_sample: int = 3
    ) -> List[IntentSample]:
        """
        Generate synthetic data from input samples.
        
        Args:
            samples: Original samples to augment
            augmentations_per_sample: Number of augmentations per sample
            
        Returns:
            List of augmented samples
        """
        all_augmented = []
        
        for sample in samples:
            sample_augmentations = []
            
            # Generate augmentations using each augmenter
            for augmenter in self.augmenters:
                try:
                    augmentations = augmenter.augment(sample, augmentations_per_sample)
                    sample_augmentations.extend(augmentations)
                except Exception as e:
                    logger.error(f"Augmentation failed for {type(augmenter).__name__}: {e}")
            
            # Apply quality control
            filtered_augmentations = self._apply_quality_control(sample, sample_augmentations)
            
            # Limit number of augmentations per sample
            if len(filtered_augmentations) > augmentations_per_sample:
                filtered_augmentations = random.sample(filtered_augmentations, augmentations_per_sample)
            
            all_augmented.extend(filtered_augmentations)
        
        logger.info(f"Generated {len(all_augmented)} synthetic samples from {len(samples)} original samples")
        return all_augmented
    
    def _apply_quality_control(
        self,
        original_sample: IntentSample,
        augmented_samples: List[IntentSample]
    ) -> List[IntentSample]:
        """Apply quality control filters to augmented samples."""
        filtered_samples = []
        
        for aug_sample in augmented_samples:
            # Length ratio check
            original_length = len(original_sample.text.split())
            aug_length = len(aug_sample.text.split())
            
            if original_length > 0:
                length_ratio = aug_length / original_length
                if (length_ratio < self.config.min_length_ratio or 
                    length_ratio > self.config.max_length_ratio):
                    continue
            
            # Duplicate check
            if self.config.filter_duplicates:
                if aug_sample.text.lower() == original_sample.text.lower():
                    continue
            
            # Basic quality checks
            if not aug_sample.text.strip():
                continue
            
            if len(aug_sample.text.split()) < 2:
                continue
            
            filtered_samples.append(aug_sample)
        
        return filtered_samples
    
    def generate_balanced_synthetic_data(
        self,
        samples_by_intent: Dict[str, List[IntentSample]],
        target_samples_per_intent: int = 100
    ) -> List[IntentSample]:
        """
        Generate balanced synthetic data to reach target samples per intent.
        
        Args:
            samples_by_intent: Dictionary mapping intents to samples
            target_samples_per_intent: Target number of samples per intent
            
        Returns:
            List of synthetic samples to balance the dataset
        """
        synthetic_samples = []
        
        for intent, intent_samples in samples_by_intent.items():
            current_count = len(intent_samples)
            
            if current_count >= target_samples_per_intent:
                continue
            
            needed_samples = target_samples_per_intent - current_count
            
            # Calculate augmentations needed per sample
            if current_count > 0:
                augmentations_per_sample = max(1, needed_samples // current_count)
                
                # Generate synthetic data for this intent
                intent_synthetic = self.generate_synthetic_data(
                    intent_samples,
                    augmentations_per_sample
                )
                
                # Limit to needed amount
                if len(intent_synthetic) > needed_samples:
                    intent_synthetic = random.sample(intent_synthetic, needed_samples)
                
                synthetic_samples.extend(intent_synthetic)
                
                logger.info(f"Generated {len(intent_synthetic)} synthetic samples for intent '{intent}'")
        
        return synthetic_samples
    
    def generate_few_shot_examples(
        self,
        intent: str,
        seed_examples: List[str],
        num_examples: int = 5
    ) -> List[str]:
        """
        Generate few-shot examples for a specific intent.
        
        Args:
            intent: Target intent
            seed_examples: Seed examples for the intent
            num_examples: Number of examples to generate
            
        Returns:
            List of generated examples
        """
        if not seed_examples:
            return []
        
        # Create temporary samples
        temp_samples = [
            IntentSample(
                text=example,
                intent=intent,
                intent_id=0,
                split="temp"
            )
            for example in seed_examples
        ]
        
        # Generate augmentations
        augmented_samples = self.generate_synthetic_data(temp_samples, num_examples)
        
        # Extract text
        generated_examples = [sample.text for sample in augmented_samples]
        
        # Combine with original and deduplicate
        all_examples = seed_examples + generated_examples
        unique_examples = []
        seen = set()
        
        for example in all_examples:
            example_lower = example.lower().strip()
            if example_lower not in seen:
                unique_examples.append(example)
                seen.add(example_lower)
        
        # Return up to requested number
        return unique_examples[:num_examples]


# Utility functions
def calculate_text_similarity(text1: str, text2: str) -> float:
    """Calculate similarity between two texts (simplified version)."""
    # This is a simplified similarity calculation
    # In practice, you would use sentence transformers or other embeddings
    
    words1 = set(text1.lower().split())
    words2 = set(text2.lower().split())
    
    if not words1 and not words2:
        return 1.0
    
    if not words1 or not words2:
        return 0.0
    
    intersection = words1.intersection(words2)
    union = words1.union(words2)
    
    return len(intersection) / len(union)


def filter_by_similarity(
    original_text: str,
    augmented_texts: List[str],
    min_similarity: float = 0.3,
    max_similarity: float = 0.9
) -> List[str]:
    """Filter augmented texts by similarity to original."""
    filtered_texts = []
    
    for aug_text in augmented_texts:
        similarity = calculate_text_similarity(original_text, aug_text)
        
        if min_similarity <= similarity <= max_similarity:
            filtered_texts.append(aug_text)
    
    return filtered_texts