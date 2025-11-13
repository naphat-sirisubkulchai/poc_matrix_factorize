"""
Unit tests for MatrixFactorizationEngine.
"""
import pytest
import numpy as np
from src.core.matrix_factorization import MatrixFactorizationEngine


class TestMatrixFactorizationEngine:
    """Test cases for MatrixFactorizationEngine."""

    def test_init_nmf(self):
        """Test initialization with NMF method."""
        engine = MatrixFactorizationEngine(n_components=5, method="nmf", random_state=42)
        assert engine.n_components == 5
        assert engine.method == "nmf"
        assert engine.random_state == 42
        assert engine.model is not None

    def test_init_svd(self):
        """Test initialization with SVD method."""
        engine = MatrixFactorizationEngine(n_components=5, method="svd", random_state=42)
        assert engine.n_components == 5
        assert engine.method == "svd"
        assert engine.random_state == 42
        assert engine.model is not None

    def test_invalid_method(self):
        """Test initialization with invalid method raises error."""
        with pytest.raises(ValueError, match="Unsupported method"):
            MatrixFactorizationEngine(n_components=5, method="invalid")

    def test_fit_nmf(self):
        """Test fitting with NMF on sample data."""
        # Create sample feature matrix (10 samples, 5 features)
        feature_matrix = np.abs(np.random.randn(10, 5))
        customer_ids = [f"CUST{i:03d}" for i in range(10)]
        feature_names = [f"feature_{i}" for i in range(5)]

        engine = MatrixFactorizationEngine(n_components=3, method="nmf", random_state=42)
        engine.fit(customer_ids, feature_matrix, feature_names)

        assert engine.latent_factors.shape == (10, 3)
        assert len(engine.customer_ids) == 10
        assert all(np.isfinite(engine.latent_factors.ravel()))

    def test_fit_svd(self):
        """Test fitting with SVD on sample data."""
        # Create sample feature matrix (10 samples, 5 features)
        feature_matrix = np.random.randn(10, 5)
        customer_ids = [f"CUST{i:03d}" for i in range(10)]
        feature_names = [f"feature_{i}" for i in range(5)]

        engine = MatrixFactorizationEngine(n_components=3, method="svd", random_state=42)
        engine.fit(customer_ids, feature_matrix, feature_names)

        assert engine.latent_factors.shape == (10, 3)
        assert len(engine.customer_ids) == 10
        assert all(np.isfinite(engine.latent_factors.ravel()))

    def test_component_adjustment(self):
        """Test that n_components is adjusted when too large."""
        # Small dataset: 5 samples, 10 features
        feature_matrix = np.random.randn(5, 10)
        customer_ids = [f"CUST{i:03d}" for i in range(5)]
        feature_names = [f"feature_{i}" for i in range(10)]

        # Request 10 components, but should be adjusted to 4 (n_samples - 1)
        engine = MatrixFactorizationEngine(n_components=10, method="svd", random_state=42)
        engine.fit(customer_ids, feature_matrix, feature_names)

        # After adjustment, should have 4 components maximum
        assert engine.latent_factors.shape[1] <= 4
        assert engine.latent_factors.shape[0] == 5

    def test_get_latent_factors(self):
        """Test retrieving latent factors for a specific customer."""
        feature_matrix = np.random.randn(10, 5)
        customer_ids = [f"CUST{i:03d}" for i in range(10)]
        feature_names = [f"feature_{i}" for i in range(5)]

        engine = MatrixFactorizationEngine(n_components=3, method="svd", random_state=42)
        engine.fit(customer_ids, feature_matrix, feature_names)

        factors = engine.get_latent_factors("CUST003")
        assert factors.shape == (3,)
        assert all(np.isfinite(factors))

    def test_get_latent_factors_invalid_customer(self):
        """Test retrieving latent factors for non-existent customer."""
        feature_matrix = np.random.randn(10, 5)
        customer_ids = [f"CUST{i:03d}" for i in range(10)]
        feature_names = [f"feature_{i}" for i in range(5)]

        engine = MatrixFactorizationEngine(n_components=3, method="svd", random_state=42)
        engine.fit(customer_ids, feature_matrix, feature_names)

        factors = engine.get_latent_factors("INVALID")
        assert factors is None

    def test_get_reconstruction_error(self):
        """Test calculating reconstruction error."""
        feature_matrix = np.random.randn(10, 5)
        customer_ids = [f"CUST{i:03d}" for i in range(10)]
        feature_names = [f"feature_{i}" for i in range(5)]

        engine = MatrixFactorizationEngine(n_components=3, method="svd", random_state=42)
        engine.fit(customer_ids, feature_matrix, feature_names)

        error = engine.get_reconstruction_error("CUST003", feature_matrix[3])
        assert isinstance(error, float)
        assert error >= 0

    def test_get_top_features_nmf(self):
        """Test getting top features for a component with NMF."""
        feature_matrix = np.abs(np.random.randn(10, 5))
        customer_ids = [f"CUST{i:03d}" for i in range(10)]
        feature_names = ["feature_1", "feature_2", "feature_3", "feature_4", "feature_5"]

        engine = MatrixFactorizationEngine(n_components=3, method="nmf", random_state=42)
        engine.fit(customer_ids, feature_matrix, feature_names)

        top_features = engine.explain_latent_factor(component_idx=0, top_k=3)
        assert len(top_features) == 3
        assert all(isinstance(name, str) for name, _ in top_features)
        assert all(isinstance(weight, float) for _, weight in top_features)

    def test_imputation(self):
        """Test that missing values are imputed correctly."""
        # Create feature matrix with NaN values
        feature_matrix = np.random.randn(10, 5)
        feature_matrix[0, 0] = np.nan
        feature_matrix[5, 3] = np.nan
        customer_ids = [f"CUST{i:03d}" for i in range(10)]
        feature_names = [f"feature_{i}" for i in range(5)]

        engine = MatrixFactorizationEngine(n_components=3, method="svd", random_state=42)
        engine.fit(customer_ids, feature_matrix, feature_names)

        # Should not have any NaN values after imputation
        assert not np.any(np.isnan(engine.latent_factors))
