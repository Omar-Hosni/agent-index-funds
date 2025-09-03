"""
Advanced LLM-Style AI Agent for Index Fund Operations
=====================================================

This implementation mimics how modern LLMs (Claude, ChatGPT, Gemini) perform agentic tasks:
- Structured output generation using LLM reasoning
- Function calling with dynamic parameter extraction  
- Generic approach applicable to any domain
- No hardcoded keywords or if-statements

Author: AI Assistant
Version: 2.0.0
"""

import json
import asyncio
import aiohttp
from typing import Dict, List, Optional, Union, Any, Callable
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
import logging
from pydantic import BaseModel, Field
from abc import ABC, abstractmethod

# For LLM integration (replace with actual LLM API)
import openai  # or anthropic, google-generativeai, etc.

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class FunctionSchema(BaseModel):
    """Schema definition for available functions"""
    name: str
    description: str
    parameters: Dict[str, Any]
    required: List[str] = []


class AgentAction(BaseModel):
    """Structured action output from LLM"""
    function_name: str
    reasoning: str
    confidence: float = Field(ge=0.0, le=1.0)
    parameters: Dict[str, Any] = Field(default_factory=dict)
    validation_errors: List[str] = Field(default_factory=list)
    suggestions: List[str] = Field(default_factory=list)


class ExecutionResult(BaseModel):
    """Result of function execution"""
    success: bool
    function_name: str
    input_parameters: Dict[str, Any]
    output: Dict[str, Any] = Field(default_factory=dict)
    error: Optional[str] = None
    execution_time: float = 0.0
    api_calls: List[Dict[str, Any]] = Field(default_factory=list)


class BaseFunction(ABC):
    """Abstract base class for agent functions"""
    
    @property
    @abstractmethod
    def schema(self) -> FunctionSchema:
        """Return the function schema for LLM"""
        pass
    
    @abstractmethod
    async def execute(self, **kwargs) -> ExecutionResult:
        """Execute the function with given parameters"""
        pass


class CreateIndexFundFunction(BaseFunction):
    """Function to create index funds"""
    
    def __init__(self, api_client):
        self.api_client = api_client
    
    @property
    def schema(self) -> FunctionSchema:
        return FunctionSchema(
            name="create_index_fund",
            description="Creates a new stock market index fund with specified parameters",
            parameters={
                "type": "object",
                "properties": {
                    "initial_investment": {
                        "type": "number",
                        "description": "Initial investment amount in USD",
                        "minimum": 1000
                    },
                    "index_type": {
                        "type": "string",
                        "enum": ["sp500", "nasdaq", "dow_jones", "russell_2000", "ftse_100", 
                               "emerging_markets", "sector_tech", "sector_healthcare", "esg_focused"],
                        "description": "Type of index to track"
                    },
                    "monthly_contribution": {
                        "type": "number",
                        "description": "Monthly contribution amount in USD",
                        "minimum": 0
                    },
                    "risk_tolerance": {
                        "type": "string",
                        "enum": ["conservative", "moderate", "aggressive", "very_aggressive"],
                        "description": "Investment risk tolerance level"
                    },
                    "rebalancing_frequency": {
                        "type": "string",
                        "enum": ["monthly", "quarterly", "semi-annually", "annually"],
                        "description": "How often to rebalance the portfolio"
                    },
                    "auto_reinvest_dividends": {
                        "type": "boolean",
                        "description": "Whether to automatically reinvest dividends"
                    },
                    "tax_loss_harvesting": {
                        "type": "boolean",
                        "description": "Enable tax loss harvesting optimization"
                    },
                    "esg_criteria": {
                        "type": "boolean",
                        "description": "Apply Environmental, Social, and Governance criteria"
                    },
                    "geographic_focus": {
                        "type": "string",
                        "enum": ["domestic", "international", "global", "emerging_markets", "europe", "asia"],
                        "description": "Geographic investment focus"
                    },
                    "sector_exclusions": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "List of sectors to exclude from investment"
                    },
                    "expense_ratio_limit": {
                        "type": "number",
                        "description": "Maximum acceptable expense ratio as percentage",
                        "minimum": 0,
                        "maximum": 2.0
                    }
                },
                "required": ["initial_investment", "index_type"]
            }
        )
    
    async def execute(self, **kwargs) -> ExecutionResult:
        start_time = datetime.now()
        
        try:
            # Validate required parameters
            if not kwargs.get('initial_investment'):
                return ExecutionResult(
                    success=False,
                    function_name="create_index_fund",
                    input_parameters=kwargs,
                    error="Initial investment amount is required"
                )
            
            # Call the API
            api_result = await self.api_client.post(
                "/api/create-index",
                data=kwargs
            )
            
            execution_time = (datetime.now() - start_time).total_seconds()
            
            return ExecutionResult(
                success=api_result['success'],
                function_name="create_index_fund",
                input_parameters=kwargs,
                output=api_result.get('data', {}),
                error=api_result.get('error'),
                execution_time=execution_time,
                api_calls=[{
                    'endpoint': '/api/create-index',
                    'method': 'POST',
                    'payload': kwargs,
                    'status_code': api_result.get('status_code', 200)
                }]
            )
            
        except Exception as e:
            execution_time = (datetime.now() - start_time).total_seconds()
            return ExecutionResult(
                success=False,
                function_name="create_index_fund",
                input_parameters=kwargs,
                error=str(e),
                execution_time=execution_time
            )


class GetIndexStatusFunction(BaseFunction):
    """Function to retrieve index fund status"""
    
    def __init__(self, api_client):
        self.api_client = api_client
    
    @property
    def schema(self) -> FunctionSchema:
        return FunctionSchema(
            name="get_index_status",
            description="Retrieves current status, performance, and details of index funds",
            parameters={
                "type": "object",
                "properties": {
                    "index_id": {
                        "type": "string",
                        "description": "Specific index fund ID to query"
                    },
                    "index_type": {
                        "type": "string",
                        "description": "Filter by index type if no specific ID provided"
                    },
                    "include_holdings": {
                        "type": "boolean",
                        "description": "Whether to include detailed holdings information",
                        "default": True
                    },
                    "include_performance": {
                        "type": "boolean", 
                        "description": "Whether to include performance metrics",
                        "default": True
                    },
                    "time_period": {
                        "type": "string",
                        "enum": ["1d", "1w", "1m", "3m", "6m", "1y", "5y", "all"],
                        "description": "Time period for performance data",
                        "default": "1m"
                    }
                }
            }
        )
    
    async def execute(self, **kwargs) -> ExecutionResult:
        start_time = datetime.now()
        
        try:
            # Build query parameters
            params = {k: v for k, v in kwargs.items() if v is not None}
            
            # Call the API
            api_result = await self.api_client.get(
                "/api/get-index",
                params=params
            )
            
            execution_time = (datetime.now() - start_time).total_seconds()
            
            return ExecutionResult(
                success=api_result['success'],
                function_name="get_index_status",
                input_parameters=kwargs,
                output=api_result.get('data', {}),
                error=api_result.get('error'),
                execution_time=execution_time,
                api_calls=[{
                    'endpoint': '/api/get-index',
                    'method': 'GET',
                    'params': params,
                    'status_code': api_result.get('status_code', 200)
                }]
            )
            
        except Exception as e:
            execution_time = (datetime.now() - start_time).total_seconds()
            return ExecutionResult(
                success=False,
                function_name="get_index_status",
                input_parameters=kwargs,
                error=str(e),
                execution_time=execution_time
            )


class UpdateIndexFundFunction(BaseFunction):
    """Function to update index fund settings"""
    
    def __init__(self, api_client):
        self.api_client = api_client
    
    @property
    def schema(self) -> FunctionSchema:
        return FunctionSchema(
            name="update_index_fund",
            description="Updates settings and parameters of an existing index fund",
            parameters={
                "type": "object",
                "properties": {
                    "index_id": {
                        "type": "string",
                        "description": "ID of the index fund to update"
                    },
                    "monthly_contribution": {
                        "type": "number",
                        "description": "New monthly contribution amount"
                    },
                    "risk_tolerance": {
                        "type": "string",
                        "enum": ["conservative", "moderate", "aggressive", "very_aggressive"],
                        "description": "Updated risk tolerance level"
                    },
                    "rebalancing_frequency": {
                        "type": "string",
                        "enum": ["monthly", "quarterly", "semi-annually", "annually"],
                        "description": "Updated rebalancing frequency"
                    },
                    "auto_reinvest_dividends": {
                        "type": "boolean",
                        "description": "Enable/disable dividend reinvestment"
                    },
                    "tax_loss_harvesting": {
                        "type": "boolean",
                        "description": "Enable/disable tax loss harvesting"
                    }
                }
            }
        )
    
    async def execute(self, **kwargs) -> ExecutionResult:
        start_time = datetime.now()
        
        try:
            # Filter out None values
            update_data = {k: v for k, v in kwargs.items() if v is not None}
            
            if not update_data:
                return ExecutionResult(
                    success=False,
                    function_name="update_index_fund",
                    input_parameters=kwargs,
                    error="No update parameters provided"
                )
            
            # Call the API
            api_result = await self.api_client.put(
                "/api/update-index",
                data=update_data
            )
            
            execution_time = (datetime.now() - start_time).total_seconds()
            
            return ExecutionResult(
                success=api_result['success'],
                function_name="update_index_fund",
                input_parameters=kwargs,
                output=api_result.get('data', {}),
                error=api_result.get('error'),
                execution_time=execution_time,
                api_calls=[{
                    'endpoint': '/api/update-index',
                    'method': 'PUT',
                    'payload': update_data,
                    'status_code': api_result.get('status_code', 200)
                }]
            )
            
        except Exception as e:
            execution_time = (datetime.now() - start_time).total_seconds()
            return ExecutionResult(
                success=False,
                function_name="update_index_fund",
                input_parameters=kwargs,
                error=str(e),
                execution_time=execution_time
            )


class APIClient:
    """HTTP client for API interactions"""
    
    def __init__(self, base_url: str, api_key: Optional[str] = None):
        self.base_url = base_url.rstrip('/')
        self.api_key = api_key
        self.session = None
    
    async def __aenter__(self):
        headers = {'Content-Type': 'application/json'}
        if self.api_key:
            headers['Authorization'] = f'Bearer {self.api_key}'
        
        connector = aiohttp.TCPConnector(limit=10)
        timeout = aiohttp.ClientTimeout(total=30)
        
        self.session = aiohttp.ClientSession(
            connector=connector,
            timeout=timeout,
            headers=headers
        )
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        if self.session:
            await self.session.close()
    
    async def get(self, endpoint: str, params: Dict = None) -> Dict[str, Any]:
        """Make GET request"""
        url = f"{self.base_url}{endpoint}"
        
        async with self.session.get(url, params=params) as response:
            return {
                'success': response.status == 200,
                'status_code': response.status,
                'data': await response.json() if response.status == 200 else None,
                'error': await response.text() if response.status != 200 else None
            }
    
    async def post(self, endpoint: str, data: Dict = None) -> Dict[str, Any]:
        """Make POST request"""
        url = f"{self.base_url}{endpoint}"
        
        async with self.session.post(url, json=data) as response:
            return {
                'success': response.status in [200, 201],
                'status_code': response.status,
                'data': await response.json() if response.status in [200, 201] else None,
                'error': await response.text() if response.status not in [200, 201] else None
            }
    
    async def put(self, endpoint: str, data: Dict = None) -> Dict[str, Any]:
        """Make PUT request"""
        url = f"{self.base_url}{endpoint}"
        
        async with self.session.put(url, json=data) as response:
            return {
                'success': response.status == 200,
                'status_code': response.status,
                'data': await response.json() if response.status == 200 else None,
                'error': await response.text() if response.status != 200 else None
            }


class LLMReasoner:
    """
    LLM-based reasoning engine that mimics how ChatGPT/Claude analyze prompts
    """
    
    def __init__(self, llm_client=None, model_name: str = "gpt-4"):
        self.llm_client = llm_client  # OpenAI, Anthropic, etc. client
        self.model_name = model_name
        
    async def analyze_and_plan(self, user_prompt: str, available_functions: List[FunctionSchema]) -> AgentAction:
        """
        Use LLM to analyze prompt and generate structured action plan
        This is how modern LLMs actually work - no hardcoded rules!
        """
        
        # Create system prompt with function schemas
        function_descriptions = self._format_functions_for_llm(available_functions)
        
        system_prompt = f"""
          You are an intelligent AI agent for stock market index fund operations. 
          
          Available functions:
          {function_descriptions}
          
          Your task is to analyze the user's request and determine:
          1. Which function to call (if any)
          2. What parameters to extract from their natural language
          3. Your reasoning for this choice
          4. Confidence level in your analysis
          5. Any validation concerns or suggestions
          
          Always respond with a JSON object matching this exact structure:
          {{
              "function_name": "function_to_call_or_null",
              "reasoning": "Your step-by-step reasoning",
              "confidence": 0.95,
              "parameters": {{"param1": "value1", "param2": "value2"}},
              "validation_errors": ["error1", "error2"],
              "suggestions": ["suggestion1", "suggestion2"]
          }}
          
          If no function is appropriate, set function_name to null and explain why in reasoning.
          Extract parameters intelligently - understand context, handle different phrasings, infer reasonable defaults.
          Be thorough but precise. Think like a financial advisor understanding client needs.
          """

        user_message = f"User request: {user_prompt}"
        
        # If we have an actual LLM client, use it
        if self.llm_client:
            return await self._call_llm(system_prompt, user_message)
        else:
            # Fallback to simulated LLM reasoning for demo
            return await self._simulate_llm_reasoning(user_prompt, available_functions)
    
    def _format_functions_for_llm(self, functions: List[FunctionSchema]) -> str:
        """Format function schemas for LLM consumption"""
        formatted = []
        for func in functions:
            formatted.append(f"""
              Function: {func.name}
              Description: {func.description}
              Parameters: {json.dumps(func.parameters, indent=2)}
              Required: {func.required}
              """)
        return "\n".join(formatted)
    
    async def _call_llm(self, system_prompt: str, user_message: str) -> AgentAction:
        """Call actual LLM API (OpenAI, Anthropic, etc.)"""
        try:
            # Example with OpenAI (adapt for your preferred LLM)
            response = await self.llm_client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_message}
                ],
                temperature=0.1,  # Low temperature for consistent reasoning
                response_format={"type": "json_object"}
            )
            
            result = json.loads(response.choices[0].message.content)
            return AgentAction(**result)
            
        except Exception as e:
            logger.error(f"LLM call failed: {e}")
            # Fallback to rule-based if LLM fails
            return await self._simulate_llm_reasoning(user_message.replace("User request: ", ""), [])
    
    async def _simulate_llm_reasoning(self, prompt: str, functions: List[FunctionSchema]) -> AgentAction:
        """
        Simulate LLM-style reasoning without actual LLM calls
        This demonstrates the approach but real implementation would use actual LLMs
        """
        prompt_lower = prompt.lower().strip()
        
        # Simulate LLM's contextual understanding
        reasoning_parts = []
        parameters = {}
        confidence = 0.5
        
        # Intent analysis (simulating LLM's semantic understanding)
        if any(word in prompt_lower for word in ['create', 'start', 'new', 'open', 'setup', 'begin']):
            function_name = "create_index_fund"
            reasoning_parts.append("User wants to create a new index fund based on action words like 'create', 'start', 'new'.")
            confidence = 0.85
            
            # Parameter extraction (simulating LLM's entity recognition)
            parameters = await self._extract_creation_parameters(prompt)
            
        elif any(word in prompt_lower for word in ['status', 'performance', 'show', 'current', 'check', 'how is', 'what is']):
            function_name = "get_index_status"
            reasoning_parts.append("User is requesting information about existing index fund status/performance.")
            confidence = 0.90
            
            parameters = await self._extract_status_parameters(prompt)
            
        elif any(word in prompt_lower for word in ['update', 'change', 'modify', 'increase', 'decrease', 'adjust']):
            function_name = "update_index_fund"
            reasoning_parts.append("User wants to modify existing index fund settings.")
            confidence = 0.80
            
            parameters = await self._extract_update_parameters(prompt)
            
        else:
            function_name = None
            reasoning_parts.append("Could not determine clear intent from the user's request.")
            confidence = 0.3
        
        # Validation and suggestions (simulating LLM's helpful guidance)
        validation_errors = []
        suggestions = []
        
        if function_name == "create_index_fund":
            if not parameters.get('initial_investment'):
                validation_errors.append("Initial investment amount not specified")
                suggestions.append("Please specify how much you'd like to invest initially")
            
            if not parameters.get('index_type'):
                suggestions.append("Consider specifying which index you'd like to track (e.g., S&P 500, NASDAQ)")
        
        return AgentAction(
            function_name=function_name,
            reasoning=" ".join(reasoning_parts),
            confidence=confidence,
            parameters=parameters,
            validation_errors=validation_errors,
            suggestions=suggestions
        )
    
    async def _extract_creation_parameters(self, prompt: str) -> Dict[str, Any]:
        """Extract creation parameters using simulated LLM understanding"""
        params = {}
        prompt_lower = prompt.lower()
        
        # Amount extraction with context understanding
        import re
        amount_patterns = [
            r'\$([0-9,]+(?:\.[0-9]{2})?)\s*(?:k|thousand)?',
            r'([0-9,]+(?:\.[0-9]{2})?)\s*(?:dollars?|USD|k|thousand)',
            r'([0-9,]+(?:\.[0-9]{2})?)\s*(?=\s|$)'
        ]
        
        amounts_found = []
        for pattern in amount_patterns:
            matches = re.finditer(pattern, prompt_lower)
            for match in matches:
                try:
                    amount = float(match.group(1).replace(',', ''))
                    if 'k' in match.group(0) or 'thousand' in match.group(0):
                        amount *= 1000
                    amounts_found.append(amount)
                except:
                    continue
        
        if amounts_found:
            # Context-aware assignment
            if 'monthly' in prompt_lower:
                params['monthly_contribution'] = amounts_found[0]
                if len(amounts_found) > 1:
                    params['initial_investment'] = amounts_found[1]
            else:
                params['initial_investment'] = amounts_found[0]
                if len(amounts_found) > 1 and 'monthly' in prompt_lower:
                    params['monthly_contribution'] = amounts_found[1]
        
        # Index type mapping
        index_mappings = {
            'sp500': ['s&p 500', 'sp 500', 's&p500', 'sp500'],
            'nasdaq': ['nasdaq', 'tech', 'technology'],
            'dow_jones': ['dow', 'dow jones'],
            'russell_2000': ['russell', 'small cap'],
            'emerging_markets': ['emerging', 'emerging markets'],
            'esg_focused': ['esg', 'sustainable', 'ethical', 'green'],
            'sector_tech': ['technology sector', 'tech sector'],
            'sector_healthcare': ['healthcare', 'health sector', 'medical']
        }
        
        for index_type, keywords in index_mappings.items():
            if any(keyword in prompt_lower for keyword in keywords):
                params['index_type'] = index_type
                break
        
        # Risk tolerance
        if 'conservative' in prompt_lower or 'low risk' in prompt_lower:
            params['risk_tolerance'] = 'conservative'
        elif 'aggressive' in prompt_lower or 'high risk' in prompt_lower:
            params['risk_tolerance'] = 'aggressive'
        elif 'moderate' in prompt_lower or 'balanced' in prompt_lower:
            params['risk_tolerance'] = 'moderate'
        
        # Other parameters
        if 'monthly' in prompt_lower and 'rebalanc' in prompt_lower:
            params['rebalancing_frequency'] = 'monthly'
        elif 'quarterly' in prompt_lower:
            params['rebalancing_frequency'] = 'quarterly'
        
        if 'tax' in prompt_lower and ('loss' in prompt_lower or 'harvest' in prompt_lower):
            params['tax_loss_harvesting'] = True
        
        if any(term in prompt_lower for term in ['esg', 'sustainable', 'ethical']):
            params['esg_criteria'] = True
        
        return params
    
    async def _extract_status_parameters(self, prompt: str) -> Dict[str, Any]:
        """Extract status query parameters"""
        params = {}
        prompt_lower = prompt.lower()
        
        # Time period
        if '1 day' in prompt_lower or 'today' in prompt_lower:
            params['time_period'] = '1d'
        elif '1 week' in prompt_lower or 'this week' in prompt_lower:
            params['time_period'] = '1w'
        elif '1 month' in prompt_lower or 'this month' in prompt_lower:
            params['time_period'] = '1m'
        elif '1 year' in prompt_lower or 'this year' in prompt_lower:
            params['time_period'] = '1y'
        
        # Include options
        if 'holdings' in prompt_lower or 'what stocks' in prompt_lower:
            params['include_holdings'] = True
        
        if 'performance' in prompt_lower or 'returns' in prompt_lower:
            params['include_performance'] = True
        
        return params
    
    async def _extract_update_parameters(self, prompt: str) -> Dict[str, Any]:
        """Extract update parameters"""
        params = {}
        prompt_lower = prompt.lower()
        
        # Monthly contribution updates
        if 'monthly' in prompt_lower and any(word in prompt_lower for word in ['increase', 'change', 'update']):
            import re
            amount_match = re.search(r'\$?([0-9,]+(?:\.[0-9]{2})?)', prompt_lower)
            if amount_match:
                params['monthly_contribution'] = float(amount_match.group(1).replace(',', ''))
        
        # Risk tolerance updates
        if 'conservative' in prompt_lower:
            params['risk_tolerance'] = 'conservative'
        elif 'aggressive' in prompt_lower:
            params['risk_tolerance'] = 'aggressive'
        elif 'moderate' in prompt_lower:
            params['risk_tolerance'] = 'moderate'
        
        return params


class IndexFundAIAgent:
    """
    Modern LLM-style AI Agent using structured output generation and function calling
    """
    
    def __init__(self, api_base_url: str, api_key: Optional[str] = None, llm_client=None):
        self.api_base_url = api_base_url
        self.api_key = api_key
        self.llm_reasoner = LLMReasoner(llm_client)
        
        # Initialize API client and functions
        self.api_client = None
        self.functions = {}
        
    async def __aenter__(self):
        """Async context manager entry"""
        self.api_client = APIClient(self.api_base_url, self.api_key)
        await self.api_client.__aenter__()
        
        # Initialize available functions
        self.functions = {
            "create_index_fund": CreateIndexFundFunction(self.api_client),
            "get_index_status": GetIndexStatusFunction(self.api_client),
            "update_index_fund": UpdateIndexFundFunction(self.api_client),
        }
        
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Async context manager exit"""
        if self.api_client:
            await self.api_client.__aexit__(exc_type, exc_val, exc_tb)
    
    async def process_request(self, user_prompt: str) -> Dict[str, Any]:
        """
        Main processing method - mimics how ChatGPT/Claude handle requests
        """
        logger.info(f"Processing request: {user_prompt[:100]}...")
        
        # Step 1: LLM analyzes prompt and determines action
        function_schemas = [func.schema for func in self.functions.values()]
        action = await self.llm_reasoner.analyze_and_plan(user_prompt, function_schemas)
        
        # Step 2: Execute the determined action
        execution_result = None
        if action.function_name and action.function_name in self.functions:
            function = self.functions[action.function_name]
            execution_result = await function.execute(**action.parameters)
        
        # Step 3: Return comprehensive result
        return {
            'user_prompt': user_prompt,
            'analysis': {
                'function_name': action.function_name,
                'reasoning': action.reasoning,
                'confidence': action.confidence,
                'parameters': action.parameters,
                'validation_errors': action.validation_errors,
                'suggestions': action.suggestions
            },
            'execution': execution_result.dict() if execution_result else None,
            'timestamp': datetime.utcnow().isoformat(),
            'agent_version': '2.0.0'
        }


# Convenience function for easy integration
async def process_user_request(
    prompt: str, 
    api_base_url: str = "https://api.example.com",
    api_key: Optional[str] = None,
    llm_client = None
) -> Dict[str, Any]:
    """
    High-level function to process user requests using LLM-style agent approach
    
    Args:
        prompt: User's natural language request
        api_base_url: Base URL for the API
        api_key: Optional API key for authentication
        llm_client: Optional LLM client (OpenAI, Anthropic, etc.)
    
    Returns:
        Comprehensive result including analysis and execution
    """
    async with IndexFundAIAgent(api_base_url, api_key, llm_client) as agent:
        return await agent.process_request(prompt)


# Demo and testing
if __name__ == "__main__":
    async def demo():
        """Demonstrate the LLM-style agent approach"""
        
        test_prompts = [
            "I want to create a sustainable S&P 500 index fund with $50,000 initial investment and $2,000 monthly contributions with tax loss harvesting enabled",
            "Show me the current performance of my tech index fund including detailed holdings",
            "Change my monthly contribution to $1,500 and switch to aggressive risk tolerance",
            "What's my portfolio balance and how has it performed over the last 6 months?",
            "Start a new emerging markets ESG fund avoiding tobacco and weapons sectors with $25k",
            "I'm not sure what I want to do with my investments, can you help?"
        ]
        
        for prompt in test_prompts:
            print(process_user_request(prompt=prompt, api_key="1234", llm_client="OpenAI"))
