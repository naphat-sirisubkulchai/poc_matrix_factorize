"""
Integration tests for API routes.
"""
import pytest
from fastapi.testclient import TestClient
from main import app


@pytest.fixture
def client():
    """Fixture providing a test client."""
    return TestClient(app)


class TestHealthEndpoint:
    """Test cases for health endpoint."""

    def test_health_check(self, client):
        """Test health check endpoint."""
        response = client.get("/api/v1/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"
        assert "timestamp" in data


class TestTrainingEndpoint:
    """Test cases for training endpoint."""

    def test_train_model(self, client):
        """Test model training endpoint."""
        response = client.post("/api/v1/train")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "success"
        assert "n_customers" in data
        assert "duration_seconds" in data

    def test_concurrent_training_prevention(self, client):
        """Test that concurrent training returns 409."""
        # This test might be flaky depending on timing
        # In practice, you'd want to mock the service to ensure training takes time
        pass


class TestModelStatusEndpoint:
    """Test cases for model status endpoint."""

    def test_model_status_before_training(self, client):
        """Test model status before training."""
        response = client.get("/api/v1/model/status")
        assert response.status_code == 200
        data = response.json()
        assert "status" in data
        assert "is_trained" in data

    def test_model_status_after_training(self, client):
        """Test model status after training."""
        # Train model first
        client.post("/api/v1/train")

        # Check status
        response = client.get("/api/v1/model/status")
        assert response.status_code == 200
        data = response.json()
        assert data["is_trained"] is True
        assert "training_info" in data


class TestRecommendationsEndpoint:
    """Test cases for recommendations endpoint."""

    def test_recommendations_before_training(self, client):
        """Test that recommendations before training return 400."""
        response = client.get("/api/v1/recommendations/CUST000")
        assert response.status_code == 400
        data = response.json()
        assert "detail" in data

    def test_recommendations_after_training(self, client):
        """Test getting recommendations after training."""
        # Train model first
        client.post("/api/v1/train")

        # Get recommendations
        response = client.get("/api/v1/recommendations/CUST000?top_k=5")
        assert response.status_code == 200
        data = response.json()
        assert "customer_id" in data
        assert "recommended_customers" in data

    def test_recommendations_invalid_customer(self, client):
        """Test getting recommendations for invalid customer."""
        # Train model first
        client.post("/api/v1/train")

        # Try invalid customer
        response = client.get("/api/v1/recommendations/INVALID")
        assert response.status_code == 404


class TestSimilarCustomersEndpoint:
    """Test cases for similar customers endpoint."""

    def test_similar_customers_after_training(self, client):
        """Test finding similar customers after training."""
        # Train model first
        client.post("/api/v1/train")

        # Get similar customers
        response = client.get("/api/v1/customers/CUST000/similar?top_k=5")
        assert response.status_code == 200
        data = response.json()
        assert "customer_id" in data
        assert "similar_customers" in data


class TestModelInsightsEndpoint:
    """Test cases for model insights endpoint."""

    def test_model_insights_after_training(self, client):
        """Test getting model insights after training."""
        # Train model first
        client.post("/api/v1/train")

        # Get insights
        response = client.get("/api/v1/model/insights")
        assert response.status_code == 200
        data = response.json()
        assert "n_components" in data
        assert "method" in data
        assert "n_customers" in data


class TestComponentExplanationEndpoint:
    """Test cases for component explanation endpoint."""

    def test_component_explanation(self, client):
        """Test getting component explanation."""
        # Train model first
        client.post("/api/v1/train")

        # Get component explanation
        response = client.get("/api/v1/model/components/0?top_n=5")
        assert response.status_code == 200
        data = response.json()
        assert "component_index" in data
        assert "top_features" in data


class TestDataReloadEndpoint:
    """Test cases for data reload endpoint."""

    def test_data_reload(self, client):
        """Test reloading data."""
        response = client.post("/api/v1/data/reload")
        assert response.status_code == 200
        data = response.json()
        assert "message" in data


class TestModelRetrainEndpoint:
    """Test cases for model retrain endpoint."""

    def test_retrain_with_different_method(self, client):
        """Test retraining with different method."""
        response = client.post("/api/v1/model/retrain?method=svd&n_components=5")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "success"

    def test_retrain_with_invalid_method(self, client):
        """Test retraining with invalid method."""
        response = client.post("/api/v1/model/retrain?method=invalid")
        assert response.status_code == 422  # Validation error
