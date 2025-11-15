"""
Quality Control Module for Training Data.

This module implements various quality control mechanisms for filtering
and validating training data, including semantic similarity checks,
confidence filtering, and data quality assessment.
"""

from typing import Dict, List, Tuple, Optional, Union, Any
import numpy as np
import logging
from dataclasses import dataclass
from abc import ABC, abstractmethod
import torch
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer
import re
from collections import Counter

from ..data.dataset import IntentSample
from ..data.buffer import BufferSample

logger = logging.getLogger(__name__)


@dataclass
class QualityControlConfig:
    """Configuration for quality control mechanisms."""
    # Semantic similarity
    semantic_similarity_threshold: float = 0.7
    use_sentence_bert: bool = True
    sentence_bert_model: str = "all-MiniLM-L6-v2"
    
    # Confidence filtering
    confidence_threshold: float = 0.8
    use_confidence_calibration: bool = True
    
    # Text quality
    min_text_length: int = 3
    max_text_length: int = 512
    min_word_count: int = 2
    max_word_count: int = 100
    
    # Language detection
    check_language: bool = True
    expected_language: str = "en"
    
    # Duplicate detection
    duplicate_threshold: float = 0.95
    use_fuzzy_matching: bool = True
    
    # Content filtering
    filter_profanity: bool = True
    filter_personal_info: bool = True
    
    # Statistical filtering
    use_outlier_detection: bool = True
    outlier_threshold: float = 2.0  # Standard deviations
    
    # Consistency checks
    check_intent_consistency: bool = True
    consistency_threshold: float = 0.8


class BaseQualityFilter(ABC):
    """Abstract base class for quality filters."""
    
    @abstractmethod
    def filter(self, samples: List[Union[IntentSample, BufferSample]]) -> List[Union[IntentSample, BufferSample]]:
        """Apply quality filter to samples."""
        pass
    
    @abstractmethod
    def get_filter_stats(self) -> Dict[str, Any]:
        """Get statistics about filtering."""
        pass


class SemanticSimilarityFilter(BaseQualityFilter):
    """Filter based on semantic similarity between samples."""
    
    def __init__(self, config: QualityControlConfig):
        self.config = config
        self.sentence_model = None
        self.tfidf_vectorizer = None
        self.filtered_count = 0
        self.total_count = 0
        
        if config.use_sentence_bert:
            try:
                self.sentence_model = SentenceTransformer(config.sentence_bert_model)
                logger.info(f"Loaded SentenceTransformer: {config.sentence_bert_model}")
            except Exception as e:
                logger.error(f"Failed to load SentenceTransformer: {e}")
                self.sentence_model = None
        
        if not self.sentence_model:
            # Fallback to TF-IDF
            self.tfidf_vectorizer = TfidfVectorizer(
                max_features=1000,
                stop_words='english',
                ngram_range=(1, 2)
            )
    
    def filter(self, samples: List[Union[IntentSample, BufferSample]]) -> List[Union[IntentSample, BufferSample]]:
        """Filter samples based on semantic similarity."""
        if len(samples) <= 1:
            return samples
        
        self.total_count += len(samples)
        
        # Group samples by intent
        intent_groups = {}
        for sample in samples:
            intent = sample.intent
            if intent not in intent_groups:
                intent_groups[intent] = []
            intent_groups[intent].append(sample)
        
        filtered_samples = []
        
        for intent, intent_samples in intent_groups.items():
            if len(intent_samples) <= 1:
                filtered_samples.extend(intent_samples)
                continue
            
            # Filter within each intent group
            intent_filtered = self._filter_intent_group(intent_samples)
            filtered_samples.extend(intent_filtered)
        
        self.filtered_count += (len(samples) - len(filtered_samples))
        
        logger.debug(f"Semantic similarity filter: {len(samples)} -> {len(filtered_samples)} samples")
        return filtered_samples
    
    def _filter_intent_group(self, samples: List[Union[IntentSample, BufferSample]]) -> List[Union[IntentSample, BufferSample]]:
        """Filter samples within the same intent group."""
        if len(samples) <= 1:
            return samples
        
        texts = [sample.text for sample in samples]
        
        # Calculate similarity matrix
        if self.sentence_model:
            embeddings = self.sentence_model.encode(texts)
            similarity_matrix = cosine_similarity(embeddings)
        else:
            # Fallback to TF-IDF
            tfidf_matrix = self.tfidf_vectorizer.fit_transform(texts)
            similarity_matrix = cosine_similarity(tfidf_matrix)
        
        # Find samples to keep (remove highly similar ones)
        keep_indices = set(range(len(samples)))
        
        for i in range(len(samples)):
            if i not in keep_indices:
                continue
            
            for j in range(i + 1, len(samples)):
                if j not in keep_indices:
                    continue
                
                similarity = similarity_matrix[i][j]
                
                if similarity > self.config.duplicate_threshold:
                    # Keep the sample with higher confidence or the first one
                    sample_i = samples[i]
                    sample_j = samples[j]
                    
                    confidence_i = getattr(sample_i, 'confidence', 1.0)
                    confidence_j = getattr(sample_j, 'confidence', 1.0)
                    
                    if confidence_j > confidence_i:
                        keep_indices.discard(i)
                        break
                    else:
                        keep_indices.discard(j)
        
        return [samples[i] for i in sorted(keep_indices)]
    
    def get_filter_stats(self) -> Dict[str, Any]:
        """Get filtering statistics."""
        return {
            "filter_type": "semantic_similarity",
            "total_processed": self.total_count,
            "filtered_out": self.filtered_count,
            "filter_rate": self.filtered_count / max(1, self.total_count),
            "threshold": self.config.semantic_similarity_threshold
        }


class ConfidenceFilter(BaseQualityFilter):
    """Filter based on confidence scores."""
    
    def __init__(self, config: QualityControlConfig):
        self.config = config
        self.filtered_count = 0
        self.total_count = 0
    
    def filter(self, samples: List[Union[IntentSample, BufferSample]]) -> List[Union[IntentSample, BufferSample]]:
        """Filter samples based on confidence threshold."""
        self.total_count += len(samples)
        
        filtered_samples = []
        
        for sample in samples:
            confidence = getattr(sample, 'confidence', 1.0)
            
            if confidence >= self.config.confidence_threshold:
                filtered_samples.append(sample)
            else:
                self.filtered_count += 1
        
        logger.debug(f"Confidence filter: {len(samples)} -> {len(filtered_samples)} samples")
        return filtered_samples
    
    def get_filter_stats(self) -> Dict[str, Any]:
        """Get filtering statistics."""
        return {
            "filter_type": "confidence",
            "total_processed": self.total_count,
            "filtered_out": self.filtered_count,
            "filter_rate": self.filtered_count / max(1, self.total_count),
            "threshold": self.config.confidence_threshold
        }


class TextQualityFilter(BaseQualityFilter):
    """Filter based on text quality metrics."""
    
    def __init__(self, config: QualityControlConfig):
        self.config = config
        self.filtered_count = 0
        self.total_count = 0
        
        # Compile regex patterns
        self.email_pattern = re.compile(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b')
        self.phone_pattern = re.compile(r'\b\d{3}[-.]?\d{3}[-.]?\d{4}\b')
        self.profanity_words = self._load_profanity_list()
    
    def _load_profanity_list(self) -> set:
        """Load profanity word list (simplified)."""
        # In a real implementation, load from a comprehensive profanity database
        return {
            "damn", "hell", "shit", "fuck", "bitch", "ass", "bastard",
            "crap", "piss", "dick", "cock", "pussy", "whore", "slut"
        }
    
    def filter(self, samples: List[Union[IntentSample, BufferSample]]) -> List[Union[IntentSample, BufferSample]]:
        """Filter samples based on text quality."""
        self.total_count += len(samples)
        
        filtered_samples = []
        
        for sample in samples:
            if self._is_high_quality_text(sample.text):
                filtered_samples.append(sample)
            else:
                self.filtered_count += 1
        
        logger.debug(f"Text quality filter: {len(samples)} -> {len(filtered_samples)} samples")
        return filtered_samples
    
    def _is_high_quality_text(self, text: str) -> bool:
        """Check if text meets quality criteria."""
        # Length checks
        if len(text) < self.config.min_text_length or len(text) > self.config.max_text_length:
            return False
        
        # Word count checks
        words = text.split()
        if len(words) < self.config.min_word_count or len(words) > self.config.max_word_count:
            return False
        
        # Check for personal information
        if self.config.filter_personal_info:
            if self.email_pattern.search(text) or self.phone_pattern.search(text):
                return False
        
        # Check for profanity
        if self.config.filter_profanity:
            text_lower = text.lower()
            if any(word in text_lower for word in self.profanity_words):
                return False
        
        # Check for excessive repetition
        if self._has_excessive_repetition(text):
            return False
        
        # Check for meaningful content
        if not self._has_meaningful_content(text):
            return False
        
        return True
    
    def _has_excessive_repetition(self, text: str) -> bool:
        """Check for excessive character or word repetition."""
        # Check for repeated characters
        if re.search(r'(.)\1{4,}', text):  # 5+ repeated characters
            return True
        
        # Check for repeated words
        words = text.lower().split()
        word_counts = Counter(words)
        
        # If any word appears more than 3 times in a short text
        if len(words) <= 10 and any(count > 3 for count in word_counts.values()):
            return True
        
        return False
    
    def _has_meaningful_content(self, text: str) -> bool:
        """Check if text has meaningful content."""
        # Remove punctuation and check if there are actual words
        words = re.findall(r'\b[a-zA-Z]+\b', text.lower())
        
        if len(words) == 0:
            return False
        
        # Check for stop words or common words (indicates natural language)
        common_words = {
            'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for',
            'of', 'with', 'by', 'is', 'are', 'was', 'were', 'be', 'been', 'have',
            'has', 'had', 'do', 'does', 'did', 'will', 'would', 'could', 'should',
            'can', 'may', 'might', 'must', 'i', 'you', 'he', 'she', 'it', 'we',
            'they', 'my', 'your', 'his', 'her', 'its', 'our', 'their'
        }
        
        # At least one common word should be present
        return any(word in common_words for word in words)
    
    def get_filter_stats(self) -> Dict[str, Any]:
        """Get filtering statistics."""
        return {
            "filter_type": "text_quality",
            "total_processed": self.total_count,
            "filtered_out": self.filtered_count,
            "filter_rate": self.filtered_count / max(1, self.total_count)
        }


class OutlierDetectionFilter(BaseQualityFilter):
    """Filter based on statistical outlier detection."""
    
    def __init__(self, config: QualityControlConfig):
        self.config = config
        self.filtered_count = 0
        self.total_count = 0
    
    def filter(self, samples: List[Union[IntentSample, BufferSample]]) -> List[Union[IntentSample, BufferSample]]:
        """Filter statistical outliers."""
        if len(samples) < 10:  # Need sufficient samples for outlier detection
            return samples
        
        self.total_count += len(samples)
        
        # Calculate text features
        features = []
        for sample in samples:
            text_features = self._extract_text_features(sample.text)
            features.append(text_features)
        
        features = np.array(features)
        
        # Detect outliers using z-score
        outlier_mask = self._detect_outliers_zscore(features)
        
        filtered_samples = []
        for i, sample in enumerate(samples):
            if not outlier_mask[i]:
                filtered_samples.append(sample)
            else:
                self.filtered_count += 1
        
        logger.debug(f"Outlier detection filter: {len(samples)} -> {len(filtered_samples)} samples")
        return filtered_samples
    
    def _extract_text_features(self, text: str) -> List[float]:
        """Extract numerical features from text."""
        words = text.split()
        
        features = [
            len(text),  # Character count
            len(words),  # Word count
            np.mean([len(word) for word in words]) if words else 0,  # Average word length
            len(set(words)) / max(1, len(words)),  # Lexical diversity
            text.count('!') + text.count('?'),  # Exclamation/question marks
            sum(1 for c in text if c.isupper()) / max(1, len(text)),  # Uppercase ratio
            text.count(' ') / max(1, len(text)),  # Space ratio
        ]
        
        return features
    
    def _detect_outliers_zscore(self, features: np.ndarray) -> np.ndarray:
        """Detect outliers using z-score method."""
        # Calculate z-scores
        mean = np.mean(features, axis=0)
        std = np.std(features, axis=0)
        
        # Avoid division by zero
        std = np.where(std == 0, 1, std)
        
        z_scores = np.abs((features - mean) / std)
        
        # A sample is an outlier if any feature has z-score > threshold
        outlier_mask = np.any(z_scores > self.config.outlier_threshold, axis=1)
        
        return outlier_mask
    
    def get_filter_stats(self) -> Dict[str, Any]:
        """Get filtering statistics."""
        return {
            "filter_type": "outlier_detection",
            "total_processed": self.total_count,
            "filtered_out": self.filtered_count,
            "filter_rate": self.filtered_count / max(1, self.total_count),
            "threshold": self.config.outlier_threshold
        }


class QualityControlManager:
    """
    Main quality control manager that orchestrates multiple filters.
    
    This class applies various quality control mechanisms to ensure
    high-quality training data for the adaptive learning system.
    """
    
    def __init__(self, config: QualityControlConfig):
        self.config = config
        self.filters: List[BaseQualityFilter] = []
        
        # Initialize filters based on configuration
        self.filters.append(TextQualityFilter(config))
        self.filters.append(ConfidenceFilter(config))
        self.filters.append(SemanticSimilarityFilter(config))
        
        if config.use_outlier_detection:
            self.filters.append(OutlierDetectionFilter(config))
        
        logger.info(f"Initialized QualityControlManager with {len(self.filters)} filters")
    
    def apply_quality_control(
        self,
        samples: List[Union[IntentSample, BufferSample]]
    ) -> Tuple[List[Union[IntentSample, BufferSample]], Dict[str, Any]]:
        """
        Apply all quality control filters to samples.
        
        Args:
            samples: Input samples to filter
            
        Returns:
            Tuple of (filtered_samples, filter_statistics)
        """
        if not samples:
            return samples, {}
        
        original_count = len(samples)
        current_samples = samples.copy()
        
        # Apply each filter sequentially
        for filter_obj in self.filters:
            current_samples = filter_obj.filter(current_samples)
        
        # Collect statistics
        statistics = {
            "original_count": original_count,
            "final_count": len(current_samples),
            "total_filtered": original_count - len(current_samples),
            "filter_rate": (original_count - len(current_samples)) / max(1, original_count),
            "filter_stats": [filter_obj.get_filter_stats() for filter_obj in self.filters]
        }
        
        logger.info(f"Quality control: {original_count} -> {len(current_samples)} samples "
                   f"({statistics['filter_rate']:.2%} filtered)")
        
        return current_samples, statistics
    
    def semantic_similarity_filter(
        self,
        original: str,
        paraphrases: List[str],
        threshold: Optional[float] = None
    ) -> List[str]:
        """
        Filter paraphrases based on semantic similarity to original.
        
        Args:
            original: Original text
            paraphrases: List of paraphrased texts
            threshold: Similarity threshold (uses config default if None)
            
        Returns:
            Filtered list of paraphrases
        """
        if not paraphrases:
            return []
        
        threshold = threshold or self.config.semantic_similarity_threshold
        
        # Create temporary samples for filtering
        temp_samples = [IntentSample(text=original, intent="temp", intent_id=0)]
        temp_samples.extend([
            IntentSample(text=para, intent="temp", intent_id=0) 
            for para in paraphrases
        ])
        
        # Apply semantic similarity filter
        similarity_filter = SemanticSimilarityFilter(self.config)
        filtered_samples = similarity_filter.filter(temp_samples)
        
        # Extract paraphrases (exclude original)
        filtered_paraphrases = [
            sample.text for sample in filtered_samples[1:]  # Skip original
        ]
        
        return filtered_paraphrases
    
    def confidence_filter(
        self,
        samples: List[Union[IntentSample, BufferSample]],
        threshold: Optional[float] = None
    ) -> List[Union[IntentSample, BufferSample]]:
        """
        Filter samples based on confidence threshold.
        
        Args:
            samples: Input samples
            threshold: Confidence threshold (uses config default if None)
            
        Returns:
            Filtered samples
        """
        threshold = threshold or self.config.confidence_threshold
        
        filtered_samples = []
        for sample in samples:
            confidence = getattr(sample, 'confidence', 1.0)
            if confidence >= threshold:
                filtered_samples.append(sample)
        
        return filtered_samples
    
    def validate_sample_quality(self, sample: Union[IntentSample, BufferSample]) -> Dict[str, Any]:
        """
        Validate the quality of a single sample.
        
        Args:
            sample: Sample to validate
            
        Returns:
            Dictionary with validation results
        """
        validation_results = {
            "is_valid": True,
            "issues": [],
            "quality_score": 1.0
        }
        
        # Apply individual checks
        text_filter = TextQualityFilter(self.config)
        if not text_filter._is_high_quality_text(sample.text):
            validation_results["is_valid"] = False
            validation_results["issues"].append("text_quality")
            validation_results["quality_score"] *= 0.5
        
        # Check confidence
        confidence = getattr(sample, 'confidence', 1.0)
        if confidence < self.config.confidence_threshold:
            validation_results["is_valid"] = False
            validation_results["issues"].append("low_confidence")
            validation_results["quality_score"] *= confidence
        
        return validation_results
    
    def get_quality_report(self) -> Dict[str, Any]:
        """Get comprehensive quality control report."""
        report = {
            "config": self.config.__dict__,
            "active_filters": [type(f).__name__ for f in self.filters],
            "filter_statistics": [f.get_filter_stats() for f in self.filters]
        }
        
        return report


# Utility functions for quality assessment
def calculate_semantic_similarity(text1: str, text2: str, model: Optional[SentenceTransformer] = None) -> float:
    """Calculate semantic similarity between two texts."""
    if model is None:
        # Fallback to simple word overlap
        words1 = set(text1.lower().split())
        words2 = set(text2.lower().split())
        
        if not words1 and not words2:
            return 1.0
        if not words1 or not words2:
            return 0.0
        
        intersection = words1.intersection(words2)
        union = words1.union(words2)
        return len(intersection) / len(union)
    
    # Use sentence transformer
    embeddings = model.encode([text1, text2])
    similarity = cosine_similarity([embeddings[0]], [embeddings[1]])[0][0]
    return float(similarity)


def assess_text_complexity(text: str) -> Dict[str, float]:
    """Assess various complexity metrics of text."""
    words = text.split()
    sentences = re.split(r'[.!?]+', text)
    
    metrics = {
        "word_count": len(words),
        "sentence_count": len([s for s in sentences if s.strip()]),
        "avg_word_length": np.mean([len(word) for word in words]) if words else 0,
        "lexical_diversity": len(set(words)) / max(1, len(words)),
        "punctuation_ratio": sum(1 for c in text if c in '.,!?;:') / max(1, len(text))
    }
    
    return metrics