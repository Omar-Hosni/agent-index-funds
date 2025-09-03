"""
Enterprise-Grade Index Fund AI Agent
=====================================

Advanced AI agent for stock market index fund operations using state-of-the-art
NLP techniques including semantic embeddings, few-shot learning, and structured
output generation for enterprise financial applications.

Author: AI Assistant
Version: 1.0.0
"""

import json
import re
import logging
import asyncio
import aiohttp
from typing import Dict, List, Optional, Union, Tuple, Any
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import spacy
from pydantic import BaseModel, Field, validator


# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class IntentType(Enum):
    CREATE_INDEX = "create_index"
    GET_INDEX_STATUS = "get_index_status"
    UPDATE_INDEX = "update_index"
    DELETE_INDEX = "delete_index"
    UNKNOWN = "unknown"


class IndexType(Enum):
    SP500 = "sp500"
    NASDAQ = "nasdaq"
    DOW_JONES = "dow_jones"
    RUSSELL_2000 = "russell_2000"
    FTSE_100 = "ftse_100"
    NIKKEI = "nikkei"
    EMERGING_MARKETS = "emerging_markets"
    SECTOR_TECH = "sector_tech"
    SECTOR_HEALTHCARE = "sector_healthcare"
    ESG_FOCUSED = "esg_focused"


class RiskTolerance(Enum):
    CONSERVATIVE = "conservative"
    MODERATE = "moderate"
    AGGRESSIVE = "aggressive"
    VERY_AGGRESSIVE = "very_aggressive"


@dataclass
class IndexFundParameters:
    """Structured parameters for index fund operations"""
    initial_investment: Optional[float] = None
    monthly_contribution: Optional[float] = None
    index_type: Optional[IndexType] = None
    risk_tolerance: Optional[RiskTolerance] = None
    rebalancing_frequency: Optional[str] = None
    auto_reinvest_dividends: bool = True
    tax_loss_harvesting: bool = False
    minimum_investment: float = 1000.0
    expense_ratio_limit: Optional[float] = None
    geographic_focus: Optional[str] = None
    sector_exclusions: List[str] = field(default_factory=list)
    esg_criteria: bool = False
    target_date: Optional[datetime] = None
    
    def validate(self) -> List[str]:
        """Validate parameters and return list of validation errors"""
        errors = []
        
        if self.initial_investment and self.initial_investment < self.minimum_investment:
            errors.append(f"Initial investment must be at least ${self.minimum_investment:,.2f}")
            
        if self.monthly_contribution and self.monthly_contribution < 0:
            errors.append("Monthly contribution cannot be negative")
            
        if self.expense_ratio_limit and (self.expense_ratio_limit < 0 or self.expense_ratio_limit > 2.0):
            errors.append("Expense ratio limit must be between 0% and 2.0%")
            
        return errors


@dataclass
class AnalysisResult:
    """Result of prompt analysis"""
    intent: IntentType
    confidence: float
    parameters: IndexFundParameters
    extracted_entities: Dict[str, Any]
    reasoning: str
    suggestions: List[str] = field(default_factory=list)


class AdvancedNLPProcessor:
    """
    Advanced NLP processor using semantic embeddings and contextual understanding
    """
    
    def __init__(self):
        self.sentence_model = None
        self.nlp = None
        self._initialize_models()
        self._setup_intent_examples()
        
    def _initialize_models(self):
        """Initialize NLP models with error handling for corporate environments"""
        try:
            # Use a lightweight, enterprise-friendly sentence transformer
            self.sentence_model = SentenceTransformer('all-MiniLM-L6-v2')
            logger.info("Loaded SentenceTransformer model successfully")
        except Exception as e:
            logger.warning(f"Could not load SentenceTransformer: {e}")
            self.sentence_model = None
            
        try:
            # Load spaCy for NER and linguistic features
            self.nlp = spacy.load("en_core_web_sm")
            logger.info("Loaded spaCy model successfully")
        except Exception as e:
            logger.warning(f"Could not load spaCy model: {e}")
            # Fallback to basic processing
            self.nlp = None
    
    def _setup_intent_examples(self):
        """Setup few-shot learning examples for intent classification"""
        self.intent_examples = {
            IntentType.CREATE_INDEX: [
                "Create a new S&P 500 index fund with $10000 initial investment",
                "I want to start investing in a technology index fund",
                "Set up an ESG-focused index portfolio with monthly contributions",
                "Open a new emerging markets index with aggressive risk tolerance",
                "Initialize a Dow Jones index fund for my retirement account"
            ],
            IntentType.GET_INDEX_STATUS: [
                "What's the current performance of my index fund?",
                "Show me the status of my S&P 500 investment",
                "How is my technology index performing today?",
                "Get the latest returns on my portfolio",
                "Check the balance and holdings of my index fund"
            ],
            IntentType.UPDATE_INDEX: [
                "Increase my monthly contribution to $500",
                "Change my risk tolerance to conservative",
                "Switch from quarterly to monthly rebalancing",
                "Update my investment amount to $15000",
                "Modify my index fund settings"
            ],
            IntentType.DELETE_INDEX: [
                "Close my index fund account",
                "Liquidate my S&P 500 position",
                "Cancel my index fund investment",
                "Sell all holdings in my portfolio",
                "Terminate my index fund"
            ]
        }
        
        # Precompute embeddings for few-shot examples
        if self.sentence_model:
            self.intent_embeddings = {}
            for intent, examples in self.intent_examples.items():
                embeddings = self.sentence_model.encode(examples)
                self.intent_embeddings[intent] = embeddings
    
    def classify_intent(self, text: str) -> Tuple[IntentType, float]:
        """
        Classify intent using semantic similarity with few-shot examples
        """
        if not self.sentence_model:
            # Fallback to keyword-based classification
            return self._fallback_intent_classification(text)
        
        text_embedding = self.sentence_model.encode([text])
        best_intent = IntentType.UNKNOWN
        best_score = 0.0
        
        for intent, examples_embeddings in self.intent_embeddings.items():
            similarities = cosine_similarity(text_embedding, examples_embeddings)
            max_similarity = np.max(similarities)
            
            if max_similarity > best_score:
                best_score = max_similarity
                best_intent = intent
        
        # Apply confidence threshold
        confidence = best_score if best_score > 0.6 else 0.0
        if confidence < 0.6:
            best_intent = IntentType.UNKNOWN
            
        return best_intent, confidence
    
    def _fallback_intent_classification(self, text: str) -> Tuple[IntentType, float]:
        """Fallback keyword-based intent classification"""
        text_lower = text.lower()
        
        create_keywords = ['create', 'start', 'open', 'new', 'begin', 'initialize', 'setup']
        status_keywords = ['status', 'performance', 'show', 'check', 'current', 'balance']
        update_keywords = ['update', 'change', 'modify', 'increase', 'decrease', 'switch']
        delete_keywords = ['close', 'cancel', 'delete', 'liquidate', 'sell', 'terminate']
        
        scores = {
            IntentType.CREATE_INDEX: sum(1 for kw in create_keywords if kw in text_lower),
            IntentType.GET_INDEX_STATUS: sum(1 for kw in status_keywords if kw in text_lower),
            IntentType.UPDATE_INDEX: sum(1 for kw in update_keywords if kw in text_lower),
            IntentType.DELETE_INDEX: sum(1 for kw in delete_keywords if kw in text_lower)
        }
        
        best_intent = max(scores, key=scores.get)
        confidence = scores[best_intent] / max(len(text_lower.split()), 1)
        
        return best_intent, min(confidence, 1.0)


class FinancialEntityExtractor:
    """
    Specialized entity extractor for financial parameters using regex, NER, and domain knowledge
    """
    
    def __init__(self):
        self.currency_patterns = {
            'amount': re.compile(r'\$?([0-9,]+(?:\.[0-9]{2})?)\s?(?:dollars?|USD|k|thousand|M|million|B|billion)?', re.IGNORECASE),
            'percentage': re.compile(r'([0-9]+(?:\.[0-9]+)?)\s?%', re.IGNORECASE),
        }
        
        self.index_mappings = {
            's&p 500': IndexType.SP500,
            'sp500': IndexType.SP500,
            's&p500': IndexType.SP500,
            'nasdaq': IndexType.NASDAQ,
            'technology': IndexType.SECTOR_TECH,
            'tech': IndexType.SECTOR_TECH,
            'dow jones': IndexType.DOW_JONES,
            'dow': IndexType.DOW_JONES,
            'russell 2000': IndexType.RUSSELL_2000,
            'small cap': IndexType.RUSSELL_2000,
            'emerging markets': IndexType.EMERGING_MARKETS,
            'healthcare': IndexType.SECTOR_HEALTHCARE,
            'esg': IndexType.ESG_FOCUSED,
            'sustainable': IndexType.ESG_FOCUSED,
        }
        
        self.risk_mappings = {
            'conservative': RiskTolerance.CONSERVATIVE,
            'low risk': RiskTolerance.CONSERVATIVE,
            'moderate': RiskTolerance.MODERATE,
            'balanced': RiskTolerance.MODERATE,
            'aggressive': RiskTolerance.AGGRESSIVE,
            'high risk': RiskTolerance.AGGRESSIVE,
            'very aggressive': RiskTolerance.VERY_AGGRESSIVE,
        }
    
    def extract_financial_amounts(self, text: str) -> Dict[str, float]:
        """Extract monetary amounts with intelligent parsing"""
        amounts = {}
        
        # Find all monetary amounts
        amount_matches = self.currency_patterns['amount'].findall(text.lower())
        
        for match in amount_matches:
            try:
                # Clean and parse amount
                clean_amount = match.replace(',', '')
                amount = float(clean_amount)
                
                # Handle suffixes (k, M, B)
                if 'k' in text.lower() or 'thousand' in text.lower():
                    amount *= 1000
                elif 'm' in text.lower() or 'million' in text.lower():
                    amount *= 1000000
                elif 'b' in text.lower() or 'billion' in text.lower():
                    amount *= 1000000000
                
                # Context-aware assignment
                context = text.lower()
                if 'initial' in context or 'start' in context or 'first' in context:
                    amounts['initial_investment'] = amount
                elif 'monthly' in context or 'month' in context:
                    amounts['monthly_contribution'] = amount
                elif not amounts:  # First amount found
                    amounts['initial_investment'] = amount
                    
            except ValueError:
                continue
                
        return amounts
    
    def extract_index_type(self, text: str) -> Optional[IndexType]:
        """Extract index type using fuzzy matching"""
        text_lower = text.lower()
        
        # Direct mapping
        for phrase, index_type in self.index_mappings.items():
            if phrase in text_lower:
                return index_type
        
        # Fuzzy matching for common variations
        if any(word in text_lower for word in ['500', 'standard', 'poor']):
            return IndexType.SP500
        
        return None
    
    def extract_risk_tolerance(self, text: str) -> Optional[RiskTolerance]:
        """Extract risk tolerance from text"""
        text_lower = text.lower()
        
        for phrase, risk_level in self.risk_mappings.items():
            if phrase in text_lower:
                return risk_level
                
        return None
    
    def extract_frequencies(self, text: str) -> Optional[str]:
        """Extract rebalancing frequency"""
        text_lower = text.lower()
        
        if 'monthly' in text_lower:
            return 'monthly'
        elif 'quarterly' in text_lower:
            return 'quarterly'
        elif 'annually' in text_lower or 'yearly' in text_lower:
            return 'annually'
        elif 'semi-annually' in text_lower:
            return 'semi-annually'
            
        return None


class IndexFundAIAgent:
    """
    Main AI agent class orchestrating NLP processing and API interactions
    """
    
    def __init__(self, api_base_url: str = "https://api.example.com", api_key: Optional[str] = None):
        self.api_base_url = api_base_url.rstrip('/')
        self.api_key = api_key
        self.nlp_processor = AdvancedNLPProcessor()
        self.entity_extractor = FinancialEntityExtractor()
        
        # Session for connection pooling
        self.session = None
        
    async def __aenter__(self):
        """Async context manager entry"""
        connector = aiohttp.TCPConnector(limit=10, limit_per_host=5)
        timeout = aiohttp.ClientTimeout(total=30)
        
        headers = {'Content-Type': 'application/json'}
        if self.api_key:
            headers['Authorization'] = f'Bearer {self.api_key}'
            
        self.session = aiohttp.ClientSession(
            connector=connector,
            timeout=timeout,
            headers=headers
        )
        return self
        
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Async context manager exit"""
        if self.session:
            await self.session.close()
    
    def analyze_prompt(self, prompt: str) -> AnalysisResult:
        """
        Comprehensive prompt analysis using advanced NLP techniques
        """
        logger.info(f"Analyzing prompt: {prompt[:100]}...")
        
        # Intent classification
        intent, confidence = self.nlp_processor.classify_intent(prompt)
        
        # Parameter extraction
        parameters = IndexFundParameters()
        extracted_entities = {}
        
        # Extract financial amounts
        amounts = self.entity_extractor.extract_financial_amounts(prompt)
        if 'initial_investment' in amounts:
            parameters.initial_investment = amounts['initial_investment']
            extracted_entities['initial_investment'] = amounts['initial_investment']
        if 'monthly_contribution' in amounts:
            parameters.monthly_contribution = amounts['monthly_contribution']
            extracted_entities['monthly_contribution'] = amounts['monthly_contribution']
        
        # Extract index type
        index_type = self.entity_extractor.extract_index_type(prompt)
        if index_type:
            parameters.index_type = index_type
            extracted_entities['index_type'] = index_type.value
        
        # Extract risk tolerance
        risk_tolerance = self.entity_extractor.extract_risk_tolerance(prompt)
        if risk_tolerance:
            parameters.risk_tolerance = risk_tolerance
            extracted_entities['risk_tolerance'] = risk_tolerance.value
        
        # Extract rebalancing frequency
        frequency = self.entity_extractor.extract_frequencies(prompt)
        if frequency:
            parameters.rebalancing_frequency = frequency
            extracted_entities['rebalancing_frequency'] = frequency
        
        # Advanced feature extraction
        self._extract_advanced_features(prompt, parameters, extracted_entities)
        
        # Generate reasoning
        reasoning = self._generate_reasoning(prompt, intent, parameters, confidence)
        
        # Generate suggestions
        suggestions = self._generate_suggestions(intent, parameters)
        
        return AnalysisResult(
            intent=intent,
            confidence=confidence,
            parameters=parameters,
            extracted_entities=extracted_entities,
            reasoning=reasoning,
            suggestions=suggestions
        )
    
    def _extract_advanced_features(self, prompt: str, parameters: IndexFundParameters, entities: Dict):
        """Extract advanced financial features using domain knowledge"""
        prompt_lower = prompt.lower()
        
        # ESG/Sustainable investing
        if any(term in prompt_lower for term in ['esg', 'sustainable', 'ethical', 'green', 'responsible']):
            parameters.esg_criteria = True
            entities['esg_criteria'] = True
        
        # Tax optimization
        if any(term in prompt_lower for term in ['tax loss', 'tax efficient', 'tax optimization']):
            parameters.tax_loss_harvesting = True
            entities['tax_loss_harvesting'] = True
        
        # Geographic focus
        geographic_terms = {
            'international': 'international',
            'global': 'global', 
            'emerging': 'emerging_markets',
            'european': 'europe',
            'asian': 'asia',
            'domestic': 'domestic'
        }
        
        for term, focus in geographic_terms.items():
            if term in prompt_lower:
                parameters.geographic_focus = focus
                entities['geographic_focus'] = focus
                break
        
        # Sector exclusions
        exclusion_terms = ['exclude', 'avoid', 'no ', 'without']
        sectors = ['tobacco', 'alcohol', 'weapons', 'gambling', 'fossil fuel', 'oil', 'coal']
        
        if any(excl in prompt_lower for excl in exclusion_terms):
            for sector in sectors:
                if sector in prompt_lower:
                    parameters.sector_exclusions.append(sector)
        
        if parameters.sector_exclusions:
            entities['sector_exclusions'] = parameters.sector_exclusions
    
    def _generate_reasoning(self, prompt: str, intent: IntentType, 
                          parameters: IndexFundParameters, confidence: float) -> str:
        """Generate human-readable reasoning for the analysis"""
        reasoning_parts = [
            f"Intent classified as '{intent.value}' with {confidence:.1%} confidence."
        ]
        
        if parameters.initial_investment:
            reasoning_parts.append(f"Detected initial investment amount: ${parameters.initial_investment:,.2f}")
        
        if parameters.index_type:
            reasoning_parts.append(f"Identified index type: {parameters.index_type.value}")
        
        if parameters.risk_tolerance:
            reasoning_parts.append(f"Risk tolerance specified: {parameters.risk_tolerance.value}")
        
        if parameters.monthly_contribution:
            reasoning_parts.append(f"Monthly contribution: ${parameters.monthly_contribution:,.2f}")
        
        return " ".join(reasoning_parts)
    
    def _generate_suggestions(self, intent: IntentType, parameters: IndexFundParameters) -> List[str]:
        """Generate actionable suggestions based on the analysis"""
        suggestions = []
        
        if intent == IntentType.CREATE_INDEX:
            if not parameters.initial_investment:
                suggestions.append("Consider specifying an initial investment amount")
            elif parameters.initial_investment < 1000:
                suggestions.append("Minimum investment typically starts at $1,000")
            
            if not parameters.index_type:
                suggestions.append("Specify which index you'd like to track (e.g., S&P 500, NASDAQ)")
            
            if not parameters.risk_tolerance:
                suggestions.append("Consider specifying your risk tolerance (conservative, moderate, aggressive)")
                
        elif intent == IntentType.UNKNOWN:
            suggestions.extend([
                "Try being more specific about what you want to do",
                "Examples: 'Create an S&P 500 fund' or 'Check my fund status'"
            ])
        
        return suggestions
    
    async def execute_api_call(self, analysis_result: AnalysisResult) -> Dict[str, Any]:
        """
        Execute appropriate API call based on analysis result
        """
        if not self.session:
            raise RuntimeError("Agent must be used as async context manager")
        
        intent = analysis_result.intent
        parameters = analysis_result.parameters
        
        try:
            if intent == IntentType.CREATE_INDEX:
                return await self._create_index_fund(parameters)
            elif intent == IntentType.GET_INDEX_STATUS:
                return await self._get_index_status(parameters)
            elif intent == IntentType.UPDATE_INDEX:
                return await self._update_index_fund(parameters)
            elif intent == IntentType.DELETE_INDEX:
                return await self._delete_index_fund(parameters)
            else:
                return {
                    'success': False,
                    'error': f'Cannot execute API call for intent: {intent.value}',
                    'suggestions': analysis_result.suggestions
                }
                
        except Exception as e:
            logger.error(f"API call failed: {e}")
            return {
                'success': False,
                'error': str(e),
                'api_endpoint': self._get_endpoint_for_intent(intent)
            }
    
    async def _create_index_fund(self, parameters: IndexFundParameters) -> Dict[str, Any]:
        """Create index fund via API"""
        # Validate parameters
        validation_errors = parameters.validate()
        if validation_errors:
            return {
                'success': False,
                'error': 'Parameter validation failed',
                'validation_errors': validation_errors
            }
        
        payload = {
            'index_type': parameters.index_type.value if parameters.index_type else 'sp500',
            'initial_investment': parameters.initial_investment or 10000,
            'monthly_contribution': parameters.monthly_contribution or 0,
            'risk_tolerance': parameters.risk_tolerance.value if parameters.risk_tolerance else 'moderate',
            'rebalancing_frequency': parameters.rebalancing_frequency or 'quarterly',
            'auto_reinvest_dividends': parameters.auto_reinvest_dividends,
            'tax_loss_harvesting': parameters.tax_loss_harvesting,
            'esg_criteria': parameters.esg_criteria,
            'geographic_focus': parameters.geographic_focus,
            'sector_exclusions': parameters.sector_exclusions,
            'timestamp': datetime.utcnow().isoformat()
        }
        
        endpoint = f"{self.api_base_url}/api/create-index"
        
        async with self.session.post(endpoint, json=payload) as response:
            result = await response.json()
            
            return {
                'success': response.status == 200,
                'api_endpoint': endpoint,
                'api_method': 'POST',
                'payload': payload,
                'response': result,
                'status_code': response.status
            }
    
    async def _get_index_status(self, parameters: IndexFundParameters) -> Dict[str, Any]:
        """Get index fund status via API"""
        endpoint = f"{self.api_base_url}/api/get-index"
        
        # Add query parameters if needed
        params = {}
        if parameters.index_type:
            params['index_type'] = parameters.index_type.value
        
        async with self.session.get(endpoint, params=params) as response:
            result = await response.json()
            
            return {
                'success': response.status == 200,
                'api_endpoint': endpoint,
                'api_method': 'GET',
                'params': params,
                'response': result,
                'status_code': response.status
            }
    
    async def _update_index_fund(self, parameters: IndexFundParameters) -> Dict[str, Any]:
        """Update index fund via API"""
        payload = {}
        
        # Only include non-None parameters in update
        if parameters.monthly_contribution is not None:
            payload['monthly_contribution'] = parameters.monthly_contribution
        if parameters.risk_tolerance is not None:
            payload['risk_tolerance'] = parameters.risk_tolerance.value
        if parameters.rebalancing_frequency is not None:
            payload['rebalancing_frequency'] = parameters.rebalancing_frequency
        
        endpoint = f"{self.api_base_url}/api/update-index"
        
        async with self.session.put(endpoint, json=payload) as response:
            result = await response.json()
            
            return {
                'success': response.status == 200,
                'api_endpoint': endpoint,
                'api_method': 'PUT', 
                'payload': payload,
                'response': result,
                'status_code': response.status
            }
    
    async def _delete_index_fund(self, parameters: IndexFundParameters) -> Dict[str, Any]:
        """Delete index fund via API"""
        endpoint = f"{self.api_base_url}/api/delete-index"
        
        async with self.session.delete(endpoint) as response:
            result = await response.json()
            
            return {
                'success': response.status == 200,
                'api_endpoint': endpoint,
                'api_method': 'DELETE',
                'response': result,
                'status_code': response.status
            }
    
    def _get_endpoint_for_intent(self, intent: IntentType) -> str:
        """Get API endpoint for given intent"""
        endpoint_mapping = {
            IntentType.CREATE_INDEX: "/api/create-index",
            IntentType.GET_INDEX_STATUS: "/api/get-index",
            IntentType.UPDATE_INDEX: "/api/update-index", 
            IntentType.DELETE_INDEX: "/api/delete-index"
        }
        return endpoint_mapping.get(intent, "/api/unknown")


# Convenience functions for easy integration
async def process_user_prompt(prompt: str, api_base_url: str = "https://api.example.com", 
                            api_key: Optional[str] = None) -> Dict[str, Any]:
    """
    High-level function to process user prompt and execute appropriate API call
    
    Args:
        prompt: User's natural language prompt
        api_base_url: Base URL for the API
        api_key: Optional API key for authentication
    
    Returns:
        Dictionary containing analysis results and API response
    """
    async with IndexFundAIAgent(api_base_url, api_key) as agent:
        # Analyze the prompt
        analysis = agent.analyze_prompt(prompt)
        
        # Execute API call if intent is actionable
        api_result = None
        if analysis.intent != IntentType.UNKNOWN:
            api_result = await agent.execute_api_call(analysis)
        
        return {
            'analysis': {
                'intent': analysis.intent.value,
                'confidence': analysis.confidence,
                'parameters': {
                    'initial_investment': analysis.parameters.initial_investment,
                    'monthly_contribution': analysis.parameters.monthly_contribution,
                    'index_type': analysis.parameters.index_type.value if analysis.parameters.index_type else None,
                    'risk_tolerance': analysis.parameters.risk_tolerance.value if analysis.parameters.risk_tolerance else None,
                    'rebalancing_frequency': analysis.parameters.rebalancing_frequency,
                    'esg_criteria': analysis.parameters.esg_criteria,
                    'tax_loss_harvesting': analysis.parameters.tax_loss_harvesting,
                    'geographic_focus': analysis.parameters.geographic_focus,
                    'sector_exclusions': analysis.parameters.sector_exclusions
                },
                'extracted_entities': analysis.extracted_entities,
                'reasoning': analysis.reasoning,
                'suggestions': analysis.suggestions
            },
            'api_result': api_result,
            'timestamp': datetime.utcnow().isoformat()
        }


# Example usage and testing
if __name__ == "__main__":
    async def demo():
        """Demonstration of the AI agent capabilities"""
        
        # Test prompts
        test_prompts = [
            "Create an S&P 500 index fund with $25,000 initial investment and $1,000 monthly contributions",
            "I want to start a sustainable ESG technology index with moderate risk tolerance",
            "What's the current performance of my index fund?",
            "Increase my monthly contribution to $750 and switch to aggressive risk level",
            "Set up an emerging markets index avoiding tobacco and weapons sectors",
            "Close my existing index fund and liquidate all positions"
        ]
        
        for prompt in test_prompts:
            print(f"\n{'='*60}")
            print(f"PROMPT: {prompt}")
            print('='*60)
            
            try:
                result = await process_user_prompt(
                    prompt=prompt,
                    api_base_url="https://api.indexfunds.example.com",
                    api_key="demo_api_key_123"
                )
                
                analysis = result['analysis']
                print(f"Intent: {analysis['intent']} (confidence: {analysis['confidence']:.1%})")
                print(f"Reasoning: {analysis['reasoning']}")
                
                if analysis['parameters']:
                    print("\nExtracted Parameters:")
                    for key, value in analysis['parameters'].items():
                        if value is not None:
                            print(f"  {key}: {value}")
                
                if analysis['suggestions']:
                    print(f"\nSuggestions: {', '.join(analysis['suggestions'])}")
                
                if result['api_result']:
                    api_res = result['api_result']
                    print(f"\nAPI Call: {api_res['api_method']} {api_res['api_endpoint']}")
                    print(f"Success: {api_res['success']}")
                    
            except Exception as e:
                print(f"Error processing prompt: {e}")
    
    # Run demo
    asyncio.run(demo())
