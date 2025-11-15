"""
Inference Pipeline for Adaptive Self-Learning Framework.

This module implements the main inference pipeline that orchestrates
the interaction between student and teacher models based on confidence gating.
"""

from typing import Dict, List, Tuple, Optional, Union, Any, Callable
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
import asyncio
from concurrent.futures import ThreadPoolExecutor
import json

import torch
import numpy as np
from transformers import pipeline

from ..models.student_model import StudentModel, StudentModelConfig
from ..models.teacher_model import TeacherModel, TeacherModelConfig
from ..models.confidence_estimator import ConfidenceEstimator, ConfidenceConfig
from .confidence_gating import ConfidenceGate, ConfidenceGatingConfig, GatingDecision, EscalationDecision
from ..data.dataset import IntentSample
from ..utils.metrics import MetricsTracker

logger = logging.getLogger(__name__)


@dataclass
class PipelineConfig:
    """Configuration for the inference pipeline."""
    # Model configurations
    student_config: StudentModelConfig = None
    teacher_config: TeacherModelConfig = None
    confidence_config: ConfidenceConfig = None
    gating_config: ConfidenceGatingConfig = None
    
    # Pipeline settings
    max_batch_size: int = 32
    timeout_seconds: float = 30.0
    enable_async_processing: bool = True
    max_concurrent_requests: int = 10
    
    # Caching
    enable_response_caching: bool = True
    cache_size: int = 1000
    cache_ttl_seconds: int = 3600
    
    # Fallback behavior
    fallback_to_student_on_error: bool = True
    default_confidence_threshold: float = 0.5
    
    # Monitoring and logging
    enable_detailed_logging: bool = True
    log_predictions: bool = True
    track_latency: bool = True
    
    # Model paths
    student_model_path: Optional[str] = None
    teacher_model_path: Optional[str] = None
    
    def __post_init__(self):
        if self.student_config is None:
            self.student_config = StudentModelConfig()
        if self.teacher_config is None:
            self.teacher_config = TeacherModelConfig()
        if self.confidence_config is None:
            self.confidence_config = ConfidenceConfig()
        if self.gating_config is None:
            self.gating_config = ConfidenceGatingConfig()


@dataclass
class PredictionRequest:
    """Request for intent prediction."""
    text: str
    request_id: Optional[str] = None
    context: Optional[Dict[str, Any]] = None
    user_id: Optional[str] = None
    session_id: Optional[str] = None
    timestamp: float = field(default_factory=time.time)
    
    # Processing options
    force_teacher: bool = False
    force_student: bool = False
    return_alternatives: bool = False
    max_alternatives: int = 3


@dataclass
class PredictionResponse:
    """Response from intent prediction."""
    # Primary prediction
    predicted_intent: str
    confidence_score: float
    
    # Decision information
    model_used: str  # "student" or "teacher"
    escalation_decision: EscalationDecision
    escalation_reason: str
    
    # Alternative predictions
    alternatives: List[Dict[str, Any]] = field(default_factory=list)
    
    # Metadata
    processing_time_ms: float = 0.0
    request_id: Optional[str] = None
    timestamp: float = field(default_factory=time.time)
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    # Raw outputs (optional)
    raw_student_output: Optional[Dict[str, Any]] = None
    raw_teacher_output: Optional[Dict[str, Any]] = None


class ResponseCache:
    """Simple in-memory cache for prediction responses."""
    
    def __init__(self, max_size: int = 1000, ttl_seconds: int = 3600):
        self.max_size = max_size
        self.ttl_seconds = ttl_seconds
        self.cache = {}
        self.access_times = {}
    
    def _generate_key(self, text: str, context: Optional[Dict[str, Any]] = None) -> str:
        """Generate cache key from text and context."""
        context_str = json.dumps(context or {}, sort_keys=True)
        return f"{hash(text)}_{hash(context_str)}"
    
    def get(self, text: str, context: Optional[Dict[str, Any]] = None) -> Optional[PredictionResponse]:
        """Get cached response if available and not expired."""
        key = self._generate_key(text, context)
        
        if key not in self.cache:
            return None
        
        # Check if expired
        if time.time() - self.access_times[key] > self.ttl_seconds:
            del self.cache[key]
            del self.access_times[key]
            return None
        
        # Update access time
        self.access_times[key] = time.time()
        return self.cache[key]
    
    def put(self, text: str, response: PredictionResponse, context: Optional[Dict[str, Any]] = None):
        """Cache a prediction response."""
        key = self._generate_key(text, context)
        
        # Evict oldest if at capacity
        if len(self.cache) >= self.max_size:
            oldest_key = min(self.access_times.keys(), key=lambda k: self.access_times[k])
            del self.cache[oldest_key]
            del self.access_times[oldest_key]
        
        self.cache[key] = response
        self.access_times[key] = time.time()
    
    def clear(self):
        """Clear all cached responses."""
        self.cache.clear()
        self.access_times.clear()


class AdaptiveInferencePipeline:
    """
    Main inference pipeline implementing adaptive student-teacher framework.
    
    This class orchestrates the complete prediction workflow including:
    - Student model inference
    - Confidence-based escalation
    - Teacher model consultation
    - Response caching and optimization
    """
    
    def __init__(
        self,
        config: PipelineConfig,
        intent_labels: List[str],
        device: Optional[torch.device] = None
    ):
        self.config = config
        self.intent_labels = intent_labels
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Initialize components
        self.student_model = None
        self.teacher_model = None
        self.confidence_estimator = None
        self.confidence_gate = None
        self.response_cache = None
        self.metrics_tracker = None
        
        # Threading for async processing
        self.executor = ThreadPoolExecutor(max_workers=config.max_concurrent_requests)
        
        # Statistics
        self.stats = {
            "total_requests": 0,
            "student_predictions": 0,
            "teacher_escalations": 0,
            "cache_hits": 0,
            "errors": 0,
            "avg_latency_ms": 0.0
        }
        
        self._initialize_components()
        
        logger.info("AdaptiveInferencePipeline initialized successfully")
    
    def _initialize_components(self):
        """Initialize all pipeline components."""
        # Initialize student model
        self.student_model = StudentModel(
            config=self.config.student_config,
            num_labels=len(self.intent_labels),
            device=self.device
        )
        
        # Load student model if path provided
        if self.config.student_model_path:
            self.student_model.load_checkpoint(self.config.student_model_path)
        
        # Initialize teacher model
        self.teacher_model = TeacherModel(self.config.teacher_config)
        
        # Initialize confidence estimator
        self.confidence_estimator = ConfidenceEstimator(
            config=self.config.confidence_config,
            model=self.student_model.model,
            tokenizer=self.student_model.tokenizer
        )
        
        # Initialize confidence gate
        self.confidence_gate = ConfidenceGate(self.config.gating_config)
        
        # Initialize response cache
        if self.config.enable_response_caching:
            self.response_cache = ResponseCache(
                max_size=self.config.cache_size,
                ttl_seconds=self.config.cache_ttl_seconds
            )
        
        # Initialize metrics tracker
        self.metrics_tracker = MetricsTracker()
        
        logger.info("All pipeline components initialized")
    
    def predict(self, request: PredictionRequest) -> PredictionResponse:
        """
        Main prediction method implementing the adaptive pipeline.
        
        Args:
            request: Prediction request with text and context
            
        Returns:
            PredictionResponse with prediction and metadata
        """
        start_time = time.time()
        
        try:
            # Check cache first
            if self.config.enable_response_caching and self.response_cache:
                cached_response = self.response_cache.get(request.text, request.context)
                if cached_response:
                    self.stats["cache_hits"] += 1
                    cached_response.request_id = request.request_id
                    return cached_response
            
            # Handle forced model selection
            if request.force_teacher:
                response = self._predict_with_teacher(request)
            elif request.force_student:
                response = self._predict_with_student(request)
            else:
                # Normal adaptive pipeline
                response = self._predict_adaptive(request)
            
            # Calculate processing time
            processing_time = (time.time() - start_time) * 1000
            response.processing_time_ms = processing_time
            response.request_id = request.request_id
            
            # Cache response
            if self.config.enable_response_caching and self.response_cache:
                self.response_cache.put(request.text, response, request.context)
            
            # Update statistics
            self._update_stats(response, processing_time)
            
            # Log prediction if enabled
            if self.config.log_predictions:
                self._log_prediction(request, response)
            
            return response
            
        except Exception as e:
            logger.error(f"Prediction failed for request {request.request_id}: {e}")
            self.stats["errors"] += 1
            
            # Return fallback response
            return self._create_fallback_response(request, str(e))
    
    def _predict_adaptive(self, request: PredictionRequest) -> PredictionResponse:
        """Implement the adaptive prediction pipeline."""
        # Step 1: Get student prediction
        student_result = self._get_student_prediction(request)
        
        # Step 2: Make escalation decision
        gating_decision = self.confidence_gate.should_escalate(
            confidence_score=student_result["confidence"],
            prediction_logits=student_result.get("logits"),
            prediction_probabilities=student_result.get("probabilities"),
            context=request.context
        )
        
        # Step 3: Execute based on decision
        if gating_decision.decision == EscalationDecision.ESCALATE_TO_TEACHER:
            # Escalate to teacher
            teacher_result = self._get_teacher_prediction(request)
            
            if teacher_result:
                # Use teacher prediction
                response = PredictionResponse(
                    predicted_intent=teacher_result["intent"],
                    confidence_score=teacher_result["confidence"],
                    model_used="teacher",
                    escalation_decision=gating_decision.decision,
                    escalation_reason=gating_decision.escalation_reason,
                    raw_student_output=student_result,
                    raw_teacher_output=teacher_result,
                    metadata=gating_decision.metadata
                )
                
                self.stats["teacher_escalations"] += 1
            else:
                # Fallback to student if teacher fails
                response = self._create_student_response(request, student_result, gating_decision)
                response.metadata["teacher_fallback"] = True
        else:
            # Use student prediction
            response = self._create_student_response(request, student_result, gating_decision)
            self.stats["student_predictions"] += 1
        
        # Add alternatives if requested
        if request.return_alternatives:
            response.alternatives = self._get_alternative_predictions(
                student_result, 
                request.max_alternatives
            )
        
        return response
    
    def _get_student_prediction(self, request: PredictionRequest) -> Dict[str, Any]:
        """Get prediction from student model."""
        try:
            # Get basic prediction
            predicted_intent, confidence = self.student_model.predict(request.text)
            
            # Get detailed outputs for confidence estimation
            logits, probabilities = self.student_model.predict_with_logits(request.text)
            
            # Get advanced confidence scores
            confidence_scores = self.confidence_estimator.estimate_confidence(
                text=request.text,
                logits=logits,
                probabilities=probabilities
            )
            
            return {
                "intent": predicted_intent,
                "confidence": confidence,
                "logits": logits,
                "probabilities": probabilities,
                "confidence_scores": confidence_scores,
                "model": "student"
            }
            
        except Exception as e:
            logger.error(f"Student prediction failed: {e}")
            raise
    
    def _get_teacher_prediction(self, request: PredictionRequest) -> Optional[Dict[str, Any]]:
        """Get prediction from teacher model."""
        try:
            # Prepare context for teacher
            existing_intents = self.intent_labels
            seed_examples = self._get_seed_examples()
            
            # Get teacher prediction
            teacher_result = self.teacher_model.classify_with_reasoning(
                utterance=request.text,
                history=[],  # No conversation history in this implementation
                existing_intents=existing_intents,
                seed_examples=seed_examples
            )
            
            if teacher_result:
                return {
                    "intent": teacher_result["intent"],
                    "confidence": teacher_result["confidence"],
                    "reasoning": teacher_result.get("reasoning", ""),
                    "paraphrases": teacher_result.get("paraphrases", []),
                    "model": "teacher"
                }
            
            return None
            
        except Exception as e:
            logger.error(f"Teacher prediction failed: {e}")
            return None
    
    def _predict_with_student(self, request: PredictionRequest) -> PredictionResponse:
        """Force prediction using only student model."""
        student_result = self._get_student_prediction(request)
        
        gating_decision = GatingDecision(
            decision=EscalationDecision.USE_STUDENT,
            confidence_score=student_result["confidence"],
            escalation_reason="forced_student"
        )
        
        response = self._create_student_response(request, student_result, gating_decision)
        self.stats["student_predictions"] += 1
        
        return response
    
    def _predict_with_teacher(self, request: PredictionRequest) -> PredictionResponse:
        """Force prediction using only teacher model."""
        teacher_result = self._get_teacher_prediction(request)
        
        if teacher_result:
            response = PredictionResponse(
                predicted_intent=teacher_result["intent"],
                confidence_score=teacher_result["confidence"],
                model_used="teacher",
                escalation_decision=EscalationDecision.ESCALATE_TO_TEACHER,
                escalation_reason="forced_teacher",
                raw_teacher_output=teacher_result
            )
            self.stats["teacher_escalations"] += 1
        else:
            # Fallback to student if teacher fails
            student_result = self._get_student_prediction(request)
            gating_decision = GatingDecision(
                decision=EscalationDecision.USE_STUDENT,
                confidence_score=student_result["confidence"],
                escalation_reason="teacher_failure_fallback"
            )
            response = self._create_student_response(request, student_result, gating_decision)
            response.metadata["teacher_failure"] = True
        
        return response
    
    def _create_student_response(
        self,
        request: PredictionRequest,
        student_result: Dict[str, Any],
        gating_decision: GatingDecision
    ) -> PredictionResponse:
        """Create response from student model result."""
        return PredictionResponse(
            predicted_intent=student_result["intent"],
            confidence_score=student_result["confidence"],
            model_used="student",
            escalation_decision=gating_decision.decision,
            escalation_reason=gating_decision.escalation_reason,
            raw_student_output=student_result,
            metadata=gating_decision.metadata
        )
    
    def _get_alternative_predictions(
        self,
        student_result: Dict[str, Any],
        max_alternatives: int
    ) -> List[Dict[str, Any]]:
        """Get alternative predictions from student model."""
        alternatives = []
        
        if "probabilities" in student_result:
            probs = student_result["probabilities"]
            
            # Get top-k predictions
            top_k_indices = torch.topk(probs, min(max_alternatives + 1, len(probs))).indices
            
            for i, idx in enumerate(top_k_indices[1:]):  # Skip the top prediction
                if i >= max_alternatives:
                    break
                
                intent = self.intent_labels[idx.item()]
                confidence = probs[idx].item()
                
                alternatives.append({
                    "intent": intent,
                    "confidence": confidence,
                    "rank": i + 2
                })
        
        return alternatives
    
    def _get_seed_examples(self) -> Dict[str, List[str]]:
        """Get seed examples for teacher model (placeholder implementation)."""
        # In a real implementation, this would retrieve examples from a database
        # or configuration file
        return {}
    
    def _create_fallback_response(self, request: PredictionRequest, error_msg: str) -> PredictionResponse:
        """Create fallback response when prediction fails."""
        return PredictionResponse(
            predicted_intent="unknown",
            confidence_score=0.0,
            model_used="fallback",
            escalation_decision=EscalationDecision.UNCERTAIN,
            escalation_reason="prediction_error",
            request_id=request.request_id,
            metadata={"error": error_msg}
        )
    
    def _update_stats(self, response: PredictionResponse, processing_time: float):
        """Update pipeline statistics."""
        self.stats["total_requests"] += 1
        
        # Update average latency
        total_time = self.stats["avg_latency_ms"] * (self.stats["total_requests"] - 1) + processing_time
        self.stats["avg_latency_ms"] = total_time / self.stats["total_requests"]
    
    def _log_prediction(self, request: PredictionRequest, response: PredictionResponse):
        """Log prediction details."""
        log_data = {
            "request_id": request.request_id,
            "text": request.text[:100] + "..." if len(request.text) > 100 else request.text,
            "predicted_intent": response.predicted_intent,
            "confidence": response.confidence_score,
            "model_used": response.model_used,
            "escalation_reason": response.escalation_reason,
            "processing_time_ms": response.processing_time_ms
        }
        
        logger.info(f"Prediction: {log_data}")
    
    # Batch processing methods
    def predict_batch(self, requests: List[PredictionRequest]) -> List[PredictionResponse]:
        """Process multiple requests in batch."""
        if not requests:
            return []
        
        # Split into smaller batches if needed
        batch_size = min(len(requests), self.config.max_batch_size)
        responses = []
        
        for i in range(0, len(requests), batch_size):
            batch = requests[i:i + batch_size]
            
            if self.config.enable_async_processing:
                batch_responses = self._process_batch_async(batch)
            else:
                batch_responses = [self.predict(req) for req in batch]
            
            responses.extend(batch_responses)
        
        return responses
    
    def _process_batch_async(self, requests: List[PredictionRequest]) -> List[PredictionResponse]:
        """Process batch of requests asynchronously."""
        futures = []
        
        for request in requests:
            future = self.executor.submit(self.predict, request)
            futures.append(future)
        
        responses = []
        for future in futures:
            try:
                response = future.result(timeout=self.config.timeout_seconds)
                responses.append(response)
            except Exception as e:
                logger.error(f"Async prediction failed: {e}")
                # Create error response
                error_response = PredictionResponse(
                    predicted_intent="error",
                    confidence_score=0.0,
                    model_used="error",
                    escalation_decision=EscalationDecision.UNCERTAIN,
                    escalation_reason="async_timeout",
                    metadata={"error": str(e)}
                )
                responses.append(error_response)
        
        return responses
    
    # Feedback and learning methods
    def provide_feedback(
        self,
        request: PredictionRequest,
        response: PredictionResponse,
        actual_intent: str,
        is_correct: bool
    ):
        """Provide feedback for continuous learning."""
        # Update confidence gate with performance feedback
        gating_decision = GatingDecision(
            decision=response.escalation_decision,
            confidence_score=response.confidence_score,
            escalation_reason=response.escalation_reason
        )
        
        self.confidence_gate.update_performance_feedback(
            decision=gating_decision,
            actual_label=actual_intent,
            predicted_label=response.predicted_intent,
            is_correct=is_correct
        )
        
        # Update metrics tracker
        self.metrics_tracker.update_prediction_metrics(
            predicted=response.predicted_intent,
            actual=actual_intent,
            confidence=response.confidence_score
        )
    
    # Monitoring and statistics methods
    def get_statistics(self) -> Dict[str, Any]:
        """Get comprehensive pipeline statistics."""
        stats = {
            "pipeline_stats": self.stats.copy(),
            "gating_stats": self.confidence_gate.get_statistics(),
            "cache_stats": {
                "cache_size": len(self.response_cache.cache) if self.response_cache else 0,
                "cache_hits": self.stats["cache_hits"]
            }
        }
        
        return stats
    
    def reset_statistics(self):
        """Reset all pipeline statistics."""
        self.stats = {
            "total_requests": 0,
            "student_predictions": 0,
            "teacher_escalations": 0,
            "cache_hits": 0,
            "errors": 0,
            "avg_latency_ms": 0.0
        }
        
        self.confidence_gate.reset_statistics()
        
        if self.response_cache:
            self.response_cache.clear()
    
    def health_check(self) -> Dict[str, Any]:
        """Perform health check on all components."""
        health_status = {
            "pipeline": "healthy",
            "student_model": "unknown",
            "teacher_model": "unknown",
            "confidence_gate": "healthy",
            "cache": "healthy" if self.response_cache else "disabled"
        }
        
        try:
            # Test student model
            test_result = self.student_model.predict("test")
            health_status["student_model"] = "healthy"
        except Exception as e:
            health_status["student_model"] = f"error: {e}"
        
        try:
            # Test teacher model (lightweight check)
            if hasattr(self.teacher_model, 'client') and self.teacher_model.client:
                health_status["teacher_model"] = "healthy"
            else:
                health_status["teacher_model"] = "not_configured"
        except Exception as e:
            health_status["teacher_model"] = f"error: {e}"
        
        return health_status
    
    def shutdown(self):
        """Gracefully shutdown the pipeline."""
        logger.info("Shutting down inference pipeline")
        
        # Shutdown thread pool
        self.executor.shutdown(wait=True)
        
        # Clear cache
        if self.response_cache:
            self.response_cache.clear()
        
        logger.info("Pipeline shutdown complete")


# Utility functions
def create_pipeline_from_config(
    config_path: Union[str, Path],
    intent_labels: List[str],
    device: Optional[torch.device] = None
) -> AdaptiveInferencePipeline:
    """Create pipeline from configuration file."""
    import yaml
    
    with open(config_path, 'r') as f:
        config_dict = yaml.safe_load(f)
    
    config = PipelineConfig(**config_dict)
    return AdaptiveInferencePipeline(config, intent_labels, device)


async def async_predict(
    pipeline: AdaptiveInferencePipeline,
    request: PredictionRequest
) -> PredictionResponse:
    """Async wrapper for prediction."""
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(None, pipeline.predict, request)