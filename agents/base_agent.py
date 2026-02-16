from abc import ABC, abstractmethod
from typing import Dict, Any, Optional
import anthropic
from config.settings import settings
import wandb
import logging
from datetime import datetime

logger = logging.getLogger(__name__)


class BaseAgent(ABC):
    """Abstract base class for all agents."""
    
    def __init__(self, project_id: str, agent_name: str):
        """
        Initialize the base agent.
        
        Args:
            project_id: Unique identifier for the project
            agent_name: Name of this agent instance
        """
        self.project_id = project_id
        self.agent_name = agent_name
        self.client = anthropic.Anthropic(api_key=settings.anthropic_api_key)
        self.cost = 0.0
        self.start_time: Optional[datetime] = None
        self.end_time: Optional[datetime] = None
        
    @abstractmethod
    def execute(self, context: Dict[str, Any]) -> Dict[str, Any]:
        """
        Execute the agent's task.
        
        Args:
            context: Dictionary containing task context (data paths, parameters, etc.)
            
        Returns:
            Dictionary containing results and metadata
        """
        pass
    
    def _call_claude(self, 
                     messages: list, 
                     system: str = "",
                     max_tokens: int = 4096,
                     model: str = "claude-sonnet-4-20250514") -> Dict[str, Any]:
        """
        Call Claude API and track costs.
        
        Args:
            messages: List of message dicts with 'role' and 'content'
            system: System prompt
            max_tokens: Maximum tokens in response
            model: Claude model to use
            
        Returns:
            Dict with 'content' and 'usage' keys
        """
        try:
            response = self.client.messages.create(
                model=model,
                max_tokens=max_tokens,
                system=system,
                messages=messages
            )
            
            # Calculate cost (approximate)
            input_tokens = response.usage.input_tokens
            output_tokens = response.usage.output_tokens
            
            # Pricing for Sonnet (update as needed)
            input_cost = (input_tokens / 1_000_000) * 3.00
            output_cost = (output_tokens / 1_000_000) * 15.00
            call_cost = input_cost + output_cost
            
            self.cost += call_cost
            
            logger.info(f"{self.agent_name} - API call cost: ${call_cost:.4f}")
            
            return {
                "content": response.content[0].text,
                "usage": {
                    "input_tokens": input_tokens,
                    "output_tokens": output_tokens,
                    "cost": call_cost
                }
            }
            
        except Exception as e:
            logger.error(f"{self.agent_name} - Claude API error: {str(e)}")
            raise
    
    def _log_to_wandb(self, metrics: Dict[str, Any]):
        """Log metrics to wandb."""
        try:
            if wandb.run is not None:
                wandb.log({
                    f"{self.agent_name}/{k}": v 
                    for k, v in metrics.items()
                })
        except Exception as e:
            logger.warning(f"wandb logging failed: {str(e)}")
    
    def start(self):
        """Mark agent execution start."""
        self.start_time = datetime.now()
        logger.info(f"{self.agent_name} started at {self.start_time}")
        
    def complete(self):
        """Mark agent execution complete."""
        self.end_time = datetime.now()
        duration = (self.end_time - self.start_time).total_seconds()
        logger.info(f"{self.agent_name} completed in {duration:.2f}s, cost: ${self.cost:.4f}")
        
        self._log_to_wandb({
            "duration_seconds": duration,
            "total_cost": self.cost
        })
