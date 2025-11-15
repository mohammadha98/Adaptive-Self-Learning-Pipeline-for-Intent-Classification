"""
Teacher Model Implementation using GPT-4 API for Intent Classification.

This module implements the teacher model that provides high-quality labels and
generates synthetic training data for the student model in the adaptive learning framework.
"""

from typing import Dict, List, Optional, Union, Any
import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path

import openai
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type
import yaml

logger = logging.getLogger(__name__)


@dataclass
class TeacherModelConfig:
    """Configuration for the Teacher Model."""
    model_name: str = "gpt-4"
    api_key: Optional[str] = None
    temperature: float = 0.3
    max_tokens: int = 1024
    top_p: float = 0.9
    frequency_penalty: float = 0.0
    presence_penalty: float = 0.0
    num_paraphrases: int = 5
    confidence_threshold: float = 0.8
    max_retries: int = 3
    timeout_seconds: int = 30


class TeacherModel:
    """
    GPT-4 based Teacher Model for Intent Classification and Data Generation.
    
    This model serves as the high-quality oracle in the teacher-student framework,
    providing accurate labels and generating synthetic training data when the
    student model has low confidence.
    """
    
    def __init__(
        self,
        config: TeacherModelConfig,
        prompt_templates: Optional[Dict[str, str]] = None
    ):
        """
        Initialize the Teacher Model.
        
        Args:
            config: Configuration object for the model
            prompt_templates: Dictionary of prompt templates
        """
        self.config = config
        self.prompt_templates = prompt_templates or {}
        
        # Initialize OpenAI client
        if config.api_key:
            openai.api_key = config.api_key
        
        # Load default prompts if not provided
        if not self.prompt_templates:
            self._load_default_prompts()
        
        logger.info(f"Initialized TeacherModel with model: {config.model_name}")
    
    def _load_default_prompts(self):
        """Load default prompt templates from config file."""
        try:
            config_path = Path(__file__).parent.parent.parent / "config" / "teacher_prompts.yaml"
            if config_path.exists():
                with open(config_path, 'r', encoding='utf-8') as f:
                    prompts = yaml.safe_load(f)
                    self.prompt_templates = prompts
                logger.info("Loaded prompt templates from config file")
            else:
                logger.warning("Prompt config file not found, using minimal defaults")
                self._set_minimal_prompts()
        except Exception as e:
            logger.error(f"Error loading prompts: {e}")
            self._set_minimal_prompts()
    
    def _set_minimal_prompts(self):
        """Set minimal default prompts if config loading fails."""
        self.prompt_templates = {
            "classification_prompt": """
            Classify the intent of this utterance: "{utterance}"
            
            Existing intents: {existing_intents}
            
            Respond with JSON: {{"intent": "label", "confidence": 0.95, "justification": "reason"}}
            """,
            "paraphrase_generation_prompt": """
            Generate {num_paraphrases} paraphrases for: "{utterance}"
            Intent: {intent}
            
            Respond with JSON: {{"paraphrases": ["para1", "para2", ...]}}
            """
        }
    
    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=4, max=10),
        retry=retry_if_exception_type((openai.RateLimitError, openai.APITimeoutError))
    )
    def _call_openai_api(self, messages: List[Dict[str, str]], **kwargs) -> str:
        """
        Make a call to the OpenAI API with retry logic.
        
        Args:
            messages: List of message dictionaries
            **kwargs: Additional API parameters
            
        Returns:
            API response content
        """
        try:
            response = openai.ChatCompletion.create(
                model=self.config.model_name,
                messages=messages,
                temperature=self.config.temperature,
                max_tokens=self.config.max_tokens,
                top_p=self.config.top_p,
                frequency_penalty=self.config.frequency_penalty,
                presence_penalty=self.config.presence_penalty,
                timeout=self.config.timeout_seconds,
                **kwargs
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            logger.error(f"OpenAI API call failed: {e}")
            raise
    
    def classify_with_reasoning(
        self,
        utterance: str,
        existing_intents: List[str],
        seed_examples: Optional[Dict[str, List[str]]] = None,
        conversation_history: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        """
        Classify utterance with detailed reasoning and confidence.
        
        Args:
            utterance: Input text to classify
            existing_intents: List of known intent labels
            seed_examples: Optional examples for each intent
            conversation_history: Optional conversation context
            
        Returns:
            Dictionary with intent, confidence, justification, and paraphrases
        """
        # Prepare context
        existing_intents_str = ", ".join(existing_intents) if existing_intents else "None"
        seed_examples_str = self._format_seed_examples(seed_examples) if seed_examples else "None"
        history_str = "\n".join(conversation_history) if conversation_history else "None"
        
        # Format prompt
        prompt = self.prompt_templates.get("classification_prompt", "").format(
            utterance=utterance,
            existing_intents=existing_intents_str,
            seed_examples=seed_examples_str,
            conversation_history=history_str
        )
        
        messages = [
            {"role": "system", "content": "You are an expert intent classifier. Always respond with valid JSON."},
            {"role": "user", "content": prompt}
        ]
        
        try:
            response = self._call_openai_api(messages)
            result = self._parse_json_response(response)
            
            # Validate and enhance result
            if not self._validate_classification_result(result):
                logger.warning(f"Invalid classification result: {result}")
                return self._create_fallback_result(utterance, existing_intents)
            
            # Generate paraphrases if not included
            if "paraphrases" not in result or not result["paraphrases"]:
                paraphrases = self.generate_paraphrases(
                    utterance, 
                    result["intent"], 
                    self.config.num_paraphrases
                )
                result["paraphrases"] = paraphrases
            
            return result
            
        except Exception as e:
            logger.error(f"Classification failed: {e}")
            return self._create_fallback_result(utterance, existing_intents)
    
    def generate_paraphrases(
        self,
        utterance: str,
        intent: str,
        num_paraphrases: int = None
    ) -> List[str]:
        """
        Generate paraphrases for the given utterance while preserving intent.
        
        Args:
            utterance: Original utterance
            intent: Intent label to preserve
            num_paraphrases: Number of paraphrases to generate
            
        Returns:
            List of paraphrases
        """
        num_paraphrases = num_paraphrases or self.config.num_paraphrases
        
        prompt = self.prompt_templates.get("paraphrase_generation_prompt", "").format(
            utterance=utterance,
            intent=intent,
            num_paraphrases=num_paraphrases
        )
        
        messages = [
            {"role": "system", "content": "You are a creative language model specialized in generating diverse paraphrases."},
            {"role": "user", "content": prompt}
        ]
        
        try:
            response = self._call_openai_api(messages)
            result = self._parse_json_response(response)
            
            if "paraphrases" in result and isinstance(result["paraphrases"], list):
                return result["paraphrases"][:num_paraphrases]
            else:
                logger.warning("Invalid paraphrase response format")
                return []
                
        except Exception as e:
            logger.error(f"Paraphrase generation failed: {e}")
            return []
    
    def validate_intent(
        self,
        utterance: str,
        predicted_intent: str,
        existing_intents: List[str],
        confidence_threshold: float = None
    ) -> Dict[str, Any]:
        """
        Validate whether the predicted intent is appropriate.
        
        Args:
            utterance: Original utterance
            predicted_intent: Predicted intent to validate
            existing_intents: List of known intents
            confidence_threshold: Threshold for validation
            
        Returns:
            Validation result with is_valid, confidence, reasoning
        """
        threshold = confidence_threshold or self.config.confidence_threshold
        
        prompt = self.prompt_templates.get("intent_validation_prompt", "").format(
            utterance=utterance,
            predicted_intent=predicted_intent,
            existing_intents=", ".join(existing_intents),
            confidence_threshold=threshold
        )
        
        messages = [
            {"role": "system", "content": "You are a quality assurance system for intent classification."},
            {"role": "user", "content": prompt}
        ]
        
        try:
            response = self._call_openai_api(messages)
            result = self._parse_json_response(response)
            
            # Ensure required fields
            if not all(key in result for key in ["is_valid", "confidence", "reasoning"]):
                logger.warning("Incomplete validation response")
                return {
                    "is_valid": True,  # Default to valid if uncertain
                    "confidence": 0.5,
                    "reasoning": "Validation response incomplete",
                    "suggested_intent": None
                }
            
            return result
            
        except Exception as e:
            logger.error(f"Intent validation failed: {e}")
            return {
                "is_valid": True,
                "confidence": 0.5,
                "reasoning": f"Validation error: {e}",
                "suggested_intent": None
            }
    
    def generate_few_shot_examples(
        self,
        intent: str,
        intent_description: str,
        existing_examples: List[str] = None,
        num_examples: int = 5
    ) -> List[Dict[str, str]]:
        """
        Generate few-shot training examples for a specific intent.
        
        Args:
            intent: Intent label
            intent_description: Description of the intent
            existing_examples: Existing examples to avoid duplication
            num_examples: Number of examples to generate
            
        Returns:
            List of example dictionaries with utterance and intent
        """
        existing_str = "\n".join(existing_examples) if existing_examples else "None"
        
        prompt = self.prompt_templates.get("few_shot_examples_prompt", "").format(
            intent=intent,
            intent_description=intent_description,
            existing_examples=existing_str,
            num_examples=num_examples
        )
        
        messages = [
            {"role": "system", "content": "You are a training data generator for intent classification."},
            {"role": "user", "content": prompt}
        ]
        
        try:
            response = self._call_openai_api(messages)
            result = self._parse_json_response(response)
            
            if "examples" in result and isinstance(result["examples"], list):
                return result["examples"][:num_examples]
            else:
                logger.warning("Invalid few-shot examples response format")
                return []
                
        except Exception as e:
            logger.error(f"Few-shot example generation failed: {e}")
            return []
    
    def _parse_json_response(self, response: str) -> Dict[str, Any]:
        """
        Parse JSON response from the API.
        
        Args:
            response: Raw API response
            
        Returns:
            Parsed JSON dictionary
        """
        try:
            # Try to find JSON in the response
            start_idx = response.find('{')
            end_idx = response.rfind('}') + 1
            
            if start_idx != -1 and end_idx != 0:
                json_str = response[start_idx:end_idx]
                return json.loads(json_str)
            else:
                # If no JSON found, try parsing the entire response
                return json.loads(response)
                
        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse JSON response: {e}")
            logger.debug(f"Raw response: {response}")
            raise ValueError(f"Invalid JSON response: {response}")
    
    def _format_seed_examples(self, seed_examples: Dict[str, List[str]]) -> str:
        """Format seed examples for prompt inclusion."""
        formatted = []
        for intent, examples in seed_examples.items():
            examples_str = "\n  ".join(examples[:3])  # Limit to 3 examples per intent
            formatted.append(f"{intent}:\n  {examples_str}")
        return "\n\n".join(formatted)
    
    def _validate_classification_result(self, result: Dict[str, Any]) -> bool:
        """Validate that classification result has required fields."""
        required_fields = ["intent", "confidence"]
        return all(field in result for field in required_fields)
    
    def _create_fallback_result(self, utterance: str, existing_intents: List[str]) -> Dict[str, Any]:
        """Create a fallback result when classification fails."""
        return {
            "intent": existing_intents[0] if existing_intents else "unknown",
            "confidence": 0.1,  # Low confidence for fallback
            "justification": "Fallback result due to API failure",
            "paraphrases": []
        }


# TODO: Implement advanced features
# - Add support for multiple LLM providers (Anthropic Claude, etc.)
# - Implement prompt optimization and A/B testing
# - Add caching mechanism for repeated queries
# - Implement cost tracking and budget management
# - Add support for fine-tuned models
# - Implement chain-of-thought reasoning for complex intents