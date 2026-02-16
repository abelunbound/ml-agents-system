from pydantic_settings import BaseSettings
from typing import Optional


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""
    
    # API Keys
    anthropic_api_key: str = ""
    wandb_api_key: str = ""
    wandb_project: str = "ml-agent-system"
    
    # Database
    database_url: str = "sqlite:///./data/projects.db"
    
    # System
    log_level: str = "INFO"
    max_budget_default: float = 50.0
    temp_upload_dir: str = "./data/uploads"
    processed_data_dir: str = "./data/processed"
    models_dir: str = "./data/models"
    
    class Config:
        env_file = ".env"
        case_sensitive = False


settings = Settings()
