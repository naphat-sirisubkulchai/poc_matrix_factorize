"""
Centralized configuration using Pydantic Settings.
"""
from pydantic_settings import BaseSettings
from pydantic import validator
from typing import Literal


class Settings(BaseSettings):
    """Application settings."""

    # Data Configuration
    data_file_path: str = "mockdata.json"

    # Model Configuration
    n_components: int = 10
    factorization_method: Literal["nmf", "svd"] = "nmf"
    random_state: int = 42

    @validator('n_components')
    def validate_n_components(cls, v):
        """Validate n_components is within acceptable range."""
        if v < 2 or v > 100:
            raise ValueError('n_components must be between 2 and 100')
        return v

    @validator('factorization_method')
    def validate_method(cls, v):
        """Validate factorization method is supported."""
        if v not in ['nmf', 'svd']:
            raise ValueError('factorization_method must be "nmf" or "svd"')
        return v

    # Server Configuration
    host: str = "0.0.0.0"
    port: int = 8000
    log_level: str = "info"

    # CORS Configuration
    cors_origins: list[str] = ["*"]  # Restrict in production

    # Model Persistence
    model_artifacts_dir: str = "model_artifacts"
    auto_load_model: bool = True

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = False


# Global settings instance
settings = Settings()
