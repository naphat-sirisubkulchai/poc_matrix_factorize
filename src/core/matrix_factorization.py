"""
Matrix Factorization Engine - implements collaborative filtering using NMF and SVD.
"""
from typing import List, Tuple, Dict, Optional
import numpy as np
from sklearn.decomposition import NMF, TruncatedSVD
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics.pairwise import cosine_similarity
import logging

logger = logging.getLogger(__name__)


class MatrixFactorizationEngine:
    """
    Matrix factorization engine for collaborative filtering.

    Uses Non-negative Matrix Factorization (NMF) or Truncated SVD
    to decompose customer feature matrix into latent factors.
    """

    def __init__(
        self,
        n_components: int = 10,
        method: str = "nmf",
        random_state: int = 42
    ):
        """
        Initialize the matrix factorization engine.

        Args:
            n_components: Number of latent factors
            method: Factorization method ('nmf' or 'svd')
            random_state: Random state for reproducibility
        """
        self.n_components = n_components
        self.method = method.lower()
        self.random_state = random_state

        # Initialize the factorization model
        if self.method == "nmf":
            self.model = NMF(
                n_components=n_components,
                init='nndsvda',
                random_state=random_state,
                max_iter=500
            )
        elif self.method == "svd":
            self.model = TruncatedSVD(
                n_components=n_components,
                random_state=random_state
            )
        else:
            raise ValueError(f"Unsupported method: {method}. Use 'nmf' or 'svd'.")

        # Scalers and imputers for normalization
        self.imputer = SimpleImputer(strategy='mean')
        self.scaler = StandardScaler()
        self.min_max_scaler = MinMaxScaler()

        # Fitted data
        self.customer_ids: List[str] = []
        self.latent_factors: Optional[np.ndarray] = None
        self.reconstruction: Optional[np.ndarray] = None
        self.feature_names: List[str] = []

        logger.info(f"Initialized MatrixFactorizationEngine with method={method}, n_components={n_components}")

    def fit(
        self,
        customer_ids: List[str],
        feature_matrix: np.ndarray,
        feature_names: List[str]
    ) -> 'MatrixFactorizationEngine':
        """
        Fit the matrix factorization model on customer features.

        Args:
            customer_ids: List of customer IDs
            feature_matrix: Feature matrix (n_customers x n_features)
            feature_names: Names of the features

        Returns:
            self
        """
        n_customers, n_features = feature_matrix.shape
        logger.info(f"Fitting matrix factorization on {n_customers} customers with {n_features} features")

        # Guard n_components to prevent fit-time errors
        adjusted_n_components = min(
            self.n_components,
            max(2, n_customers - 1),
            n_features
        )

        if adjusted_n_components != self.n_components:
            logger.warning(
                f"Adjusted n_components from {self.n_components} to {adjusted_n_components} "
                f"(n_customers={n_customers}, n_features={n_features})"
            )
            # Recreate model with adjusted n_components
            self.n_components = adjusted_n_components
            if self.method == "nmf":
                self.model = NMF(
                    n_components=adjusted_n_components,
                    init='nndsvda',
                    random_state=self.random_state,
                    max_iter=500
                )
            else:
                self.model = TruncatedSVD(
                    n_components=adjusted_n_components,
                    random_state=self.random_state
                )

        self.customer_ids = customer_ids
        self.feature_names = feature_names

        # Impute missing values with mean
        feature_matrix_imputed = self.imputer.fit_transform(feature_matrix)

        # Normalize features
        feature_matrix_scaled = self.scaler.fit_transform(feature_matrix_imputed)

        # For NMF, we need non-negative values
        if self.method == "nmf":
            feature_matrix_scaled = self.min_max_scaler.fit_transform(feature_matrix_scaled)

        # Fit the model
        self.latent_factors = self.model.fit_transform(feature_matrix_scaled)

        # Reconstruct the original matrix
        if self.method == "nmf":
            self.reconstruction = self.model.inverse_transform(self.latent_factors)
        else:
            self.reconstruction = self.latent_factors @ self.model.components_

        logger.info("Matrix factorization fitting completed")
        return self

    def get_latent_factors(self, customer_id: str) -> Optional[np.ndarray]:
        """
        Get latent factors for a specific customer.

        Args:
            customer_id: Customer ID

        Returns:
            Latent factor array or None if not found
        """
        try:
            idx = self.customer_ids.index(customer_id)
            return self.latent_factors[idx]
        except (ValueError, IndexError):
            logger.warning(f"Customer ID {customer_id} not found")
            return None

    def get_reconstruction_error(self, customer_id: str, original_features: np.ndarray) -> float:
        """
        Calculate reconstruction error for a customer.

        Args:
            customer_id: Customer ID
            original_features: Original feature vector

        Returns:
            Reconstruction error (MSE)
        """
        try:
            idx = self.customer_ids.index(customer_id)
            reconstructed = self.reconstruction[idx]

            # Scale original features the same way
            original_scaled = self.scaler.transform([original_features])[0]
            if self.method == "nmf":
                original_scaled = self.min_max_scaler.transform([original_scaled])[0]

            error = np.mean((original_scaled - reconstructed) ** 2)
            return float(error)
        except (ValueError, IndexError):
            logger.warning(f"Customer ID {customer_id} not found")
            return float('inf')

    def find_similar_customers(
        self,
        customer_id: str,
        top_k: int = 5,
        exclude_self: bool = True
    ) -> List[Tuple[str, float]]:
        """
        Find similar customers based on latent factors using cosine similarity.

        Args:
            customer_id: Target customer ID
            top_k: Number of similar customers to return
            exclude_self: Whether to exclude the customer itself

        Returns:
            List of (customer_id, similarity_score) tuples
        """
        if self.latent_factors is None:
            logger.error("Model not fitted yet")
            return []

        try:
            idx = self.customer_ids.index(customer_id)
        except ValueError:
            logger.warning(f"Customer ID {customer_id} not found")
            return []

        # Calculate cosine similarity
        target_vector = self.latent_factors[idx].reshape(1, -1)
        similarities = cosine_similarity(target_vector, self.latent_factors)[0]

        # Get top-k similar customers
        if exclude_self:
            similarities[idx] = -1  # Exclude the customer itself

        top_indices = np.argsort(similarities)[::-1][:top_k]

        results = [
            (self.customer_ids[i], float(similarities[i]))
            for i in top_indices
            if similarities[i] > 0  # Only include positive similarities
        ]

        logger.info(f"Found {len(results)} similar customers for {customer_id}")
        return results

    def get_all_similarities(self) -> np.ndarray:
        """
        Calculate similarity matrix for all customers.

        Returns:
            Similarity matrix (n_customers x n_customers)
        """
        if self.latent_factors is None:
            logger.error("Model not fitted yet")
            return np.array([])

        return cosine_similarity(self.latent_factors)

    def get_component_importance(self) -> Dict[str, np.ndarray]:
        """
        Get the importance of original features in each latent component.

        Returns:
            Dictionary mapping component index to feature importance array
        """
        if self.method == "nmf":
            components = self.model.components_
        else:
            components = self.model.components_

        result = {}
        for i in range(self.n_components):
            result[f"component_{i}"] = components[i]

        return result

    def explain_latent_factor(self, component_idx: int, top_k: int = 5) -> List[Tuple[str, float]]:
        """
        Explain a latent factor by showing top contributing features.

        Args:
            component_idx: Index of the latent component
            top_k: Number of top features to return

        Returns:
            List of (feature_name, weight) tuples
        """
        if component_idx >= self.n_components:
            logger.error(f"Component index {component_idx} out of range")
            return []

        if self.method == "nmf":
            weights = self.model.components_[component_idx]
        else:
            weights = self.model.components_[component_idx]

        top_indices = np.argsort(np.abs(weights))[::-1][:top_k]

        return [
            (self.feature_names[i], float(weights[i]))
            for i in top_indices
        ]

    def predict_feature(self, customer_id: str, feature_idx: int) -> Optional[float]:
        """
        Predict a specific feature value using the factorized representation.

        Args:
            customer_id: Customer ID
            feature_idx: Index of the feature to predict

        Returns:
            Predicted feature value or None
        """
        try:
            customer_idx = self.customer_ids.index(customer_id)
            predicted_value = self.reconstruction[customer_idx, feature_idx]

            # Inverse transform to get original scale
            dummy = np.zeros((1, len(self.feature_names)))
            dummy[0, feature_idx] = predicted_value

            if self.method == "nmf":
                dummy = self.min_max_scaler.inverse_transform(dummy)
            dummy = self.scaler.inverse_transform(dummy)

            return float(dummy[0, feature_idx])
        except (ValueError, IndexError):
            logger.warning(f"Cannot predict feature for customer {customer_id}")
            return None

    def get_model_info(self) -> Dict[str, any]:
        """
        Get information about the fitted model.

        Returns:
            Dictionary with model information
        """
        info = {
            "method": self.method,
            "n_components": self.n_components,
            "n_customers": len(self.customer_ids),
            "n_features": len(self.feature_names),
            "fitted": self.latent_factors is not None,
        }

        if self.latent_factors is not None:
            info["explained_variance_ratio"] = None
            if hasattr(self.model, 'explained_variance_ratio_'):
                info["explained_variance_ratio"] = self.model.explained_variance_ratio_.tolist()

        return info
