"""
Dependency injection for FastAPI.
"""
from src.core.config import settings
from src.repository.customer_repository import JsonCustomerRepository
from src.service.recommendation_service import RecommendationService

# Initialize repository
customer_repository = JsonCustomerRepository(data_file_path=settings.data_file_path)

# Initialize recommendation service with all configuration
recommendation_service = RecommendationService(
    customer_repository=customer_repository,
    n_components=settings.n_components,
    method=settings.factorization_method,
    random_state=settings.random_state,
    model_artifacts_dir=settings.model_artifacts_dir,
    auto_load=settings.auto_load_model,
)
