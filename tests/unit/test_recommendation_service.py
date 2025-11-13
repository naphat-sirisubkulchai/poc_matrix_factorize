"""
Unit tests for RecommendationService.
"""
import pytest
from unittest.mock import Mock, AsyncMock
from src.service.recommendation_service import RecommendationService
from src.domain.models import ModelStatus
from tests.fixtures.mock_data import create_mock_customers, create_mock_customer


class MockCustomerRepository:
    """Mock customer repository for testing."""

    def __init__(self, customers):
        self.customers = customers

    async def get_all(self):
        """Return all mock customers."""
        return self.customers

    async def get_by_id(self, customer_id: str):
        """Get customer by ID."""
        for customer in self.customers:
            if customer.customer_id == customer_id:
                return customer
        return None


@pytest.fixture
def mock_repository():
    """Fixture providing a mock customer repository."""
    customers = create_mock_customers(n=15)
    return MockCustomerRepository(customers)


@pytest.fixture
def recommendation_service(mock_repository):
    """Fixture providing a recommendation service instance."""
    return RecommendationService(
        repository=mock_repository,
        n_components=5,
        method="nmf",
        random_state=42
    )


class TestRecommendationService:
    """Test cases for RecommendationService."""

    @pytest.mark.asyncio
    async def test_initial_status(self, recommendation_service):
        """Test that initial status is IDLE."""
        assert recommendation_service._status == ModelStatus.IDLE

    @pytest.mark.asyncio
    async def test_train_model_success(self, recommendation_service):
        """Test successful model training."""
        result = await recommendation_service.train_model()

        assert result["status"] == "success"
        assert result["n_customers"] == 15
        assert "duration_seconds" in result
        assert "timestamp" in result
        assert recommendation_service._status == ModelStatus.TRAINED

    @pytest.mark.asyncio
    async def test_train_model_empty_dataset(self):
        """Test training with empty dataset."""
        empty_repo = MockCustomerRepository([])
        service = RecommendationService(
            repository=empty_repo,
            n_components=5,
            method="nmf",
            random_state=42
        )

        with pytest.raises(ValueError, match="No customers found"):
            await service.train_model()

    @pytest.mark.asyncio
    async def test_concurrent_training_prevention(self, recommendation_service):
        """Test that concurrent training is prevented."""
        # Start first training
        task1 = recommendation_service.train_model()

        # Try to start second training immediately
        with pytest.raises(RuntimeError, match="Model is already training"):
            await recommendation_service.train_model()

        # Wait for first training to complete
        await task1

    @pytest.mark.asyncio
    async def test_get_recommendations_before_training(self, recommendation_service):
        """Test that getting recommendations before training raises error."""
        with pytest.raises(ValueError, match="Model is not trained"):
            await recommendation_service.get_recommendations("CUST000", top_k=5)

    @pytest.mark.asyncio
    async def test_get_recommendations_success(self, recommendation_service):
        """Test getting recommendations after training."""
        # Train model first
        await recommendation_service.train_model()

        # Get recommendations
        recommendations = await recommendation_service.get_recommendations("CUST000", top_k=5)

        assert "customer_id" in recommendations
        assert "recommended_customers" in recommendations
        assert len(recommendations["recommended_customers"]) <= 5
        assert recommendations["customer_id"] == "CUST000"

    @pytest.mark.asyncio
    async def test_get_recommendations_invalid_customer(self, recommendation_service):
        """Test getting recommendations for non-existent customer."""
        await recommendation_service.train_model()

        with pytest.raises(ValueError, match="Customer .* not found"):
            await recommendation_service.get_recommendations("INVALID", top_k=5)

    @pytest.mark.asyncio
    async def test_get_recommendations_top_k_clamping(self, recommendation_service):
        """Test that top_k is clamped to dataset size."""
        await recommendation_service.train_model()

        # Request more recommendations than customers in dataset
        recommendations = await recommendation_service.get_recommendations("CUST000", top_k=100)

        # Should return at most n_customers - 1 (excluding the query customer)
        assert len(recommendations["recommended_customers"]) <= 14

    @pytest.mark.asyncio
    async def test_cold_start_handling(self, recommendation_service):
        """Test cold-start handling for new customers."""
        await recommendation_service.train_model()

        # Create a new customer not in the training set
        new_customer = create_mock_customer(customer_id="NEW001")

        # Mock the repository to return this customer
        recommendation_service.repository.customers.append(new_customer)

        # Should be able to get similar customers via projection
        similar = await recommendation_service.get_similar_customers("NEW001", top_k=5)

        assert "customer_id" in similar
        assert "similar_customers" in similar
        assert similar["customer_id"] == "NEW001"

    @pytest.mark.asyncio
    async def test_get_similar_customers(self, recommendation_service):
        """Test finding similar customers."""
        await recommendation_service.train_model()

        similar = await recommendation_service.get_similar_customers("CUST000", top_k=5)

        assert "customer_id" in similar
        assert "similar_customers" in similar
        assert len(similar["similar_customers"]) <= 5

        # Check similarity scores are in descending order
        scores = [item["similarity_score"] for item in similar["similar_customers"]]
        assert scores == sorted(scores, reverse=True)

    @pytest.mark.asyncio
    async def test_get_model_insights(self, recommendation_service):
        """Test getting model insights."""
        await recommendation_service.train_model()

        insights = await recommendation_service.get_model_insights()

        assert "n_components" in insights
        assert "method" in insights
        assert "n_customers" in insights
        assert "reconstruction_errors" in insights
        assert insights["method"] in ["nmf", "svd"]

    @pytest.mark.asyncio
    async def test_get_component_explanation(self, recommendation_service):
        """Test getting component explanation."""
        await recommendation_service.train_model()

        explanation = await recommendation_service.get_component_explanation(0, top_n=5)

        assert "component_index" in explanation
        assert "top_features" in explanation
        assert len(explanation["top_features"]) <= 5
        assert explanation["component_index"] == 0

    @pytest.mark.asyncio
    async def test_training_metrics(self, recommendation_service):
        """Test that training metrics are captured."""
        result = await recommendation_service.train_model()

        assert "training_metrics" in result
        metrics = result["training_metrics"]

        assert "reconstruction_errors" in metrics
        assert "mean" in metrics["reconstruction_errors"]
        assert "std" in metrics["reconstruction_errors"]
        assert "min" in metrics["reconstruction_errors"]
        assert "max" in metrics["reconstruction_errors"]
        assert "median" in metrics["reconstruction_errors"]

        assert "convergence_info" in metrics

    @pytest.mark.asyncio
    async def test_model_status_transitions(self, recommendation_service):
        """Test model status transitions during training lifecycle."""
        assert recommendation_service._status == ModelStatus.IDLE

        # Start training (status should become TRAINING)
        training_task = recommendation_service.train_model()

        # After training completes, status should be TRAINED
        await training_task
        assert recommendation_service._status == ModelStatus.TRAINED
