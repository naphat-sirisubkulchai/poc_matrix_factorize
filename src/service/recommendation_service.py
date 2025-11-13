"""
Improved Recommendation Service with training lock, status tracking, and persistence.
"""
from typing import List, Optional
import numpy as np
import logging
import asyncio
from pathlib import Path
from datetime import datetime
import joblib

from src.domain.models import (
    Customer,
    CustomerFeatureVector,
    MatrixFactorizationResult,
    RecommendationResult,
    SimilarCustomer,
    ModelStatus,
)
from src.domain.constants import FEATURE_NAMES, RISK_PROFILE_MAP
from src.repository.customer_repository import ICustomerRepository
from src.core.matrix_factorization import MatrixFactorizationEngine

logger = logging.getLogger(__name__)


class RecommendationService:
    """
    Service for generating customer recommendations using matrix factorization.
    Includes training lock, status tracking, and model persistence.
    """

    def __init__(
        self,
        customer_repository: ICustomerRepository,
        n_components: int = 10,
        method: str = "nmf",
        random_state: int = 42,
        model_artifacts_dir: str = "model_artifacts",
        auto_load: bool = True,
    ):
        """
        Initialize the recommendation service.

        Args:
            customer_repository: Repository for customer data
            n_components: Number of latent factors
            method: Factorization method ('nmf' or 'svd')
            random_state: Random state for reproducibility
            model_artifacts_dir: Directory to save/load model artifacts
            auto_load: Automatically load model on startup if available
        """
        self.customer_repository = customer_repository
        self.n_components = n_components
        self.method = method
        self.random_state = random_state
        self.model_artifacts_dir = Path(model_artifacts_dir)
        self.model_artifacts_dir.mkdir(exist_ok=True)

        self.mf_engine = MatrixFactorizationEngine(
            n_components=n_components,
            method=method,
            random_state=random_state
        )

        # Training state
        self._status = ModelStatus.IDLE
        self._training_lock = asyncio.Lock()
        self._customer_map = {}
        self._training_info = None

        logger.info(
            f"Initialized RecommendationService with method={method}, "
            f"n_components={n_components}, random_state={random_state}"
        )

        # Auto-load model if available
        if auto_load:
            try:
                self._load_model()
            except Exception as e:
                logger.info(f"No model loaded on startup: {e}")

    def _extract_features(self, customer: Customer) -> CustomerFeatureVector:
        """Extract feature vector from customer data."""
        return CustomerFeatureVector(
            customer_id=customer.id,
            age=customer.get_numeric_property("Age"),
            annual_income=customer.get_numeric_property("Annual Income"),
            investment_experience_years=customer.get_numeric_property("Investment Experience Years"),
            risk_tolerance_score=RISK_PROFILE_MAP.get(customer.riskProfile.value, 0.5),
            total_searches=customer.get_numeric_property("Total Searches"),
            fund_factsheet_reads=customer.get_numeric_property("Fund Factsheet Reads"),
            articles_read=customer.get_numeric_property("Articles Read"),
            videos_watched=customer.get_numeric_property("Videos Watched"),
            buy_count=customer.get_numeric_property("Buy Count"),
            sell_count=customer.get_numeric_property("Sell Count"),
            total_transactions=customer.get_numeric_property("Total Transactions"),
            avg_transaction_size=customer.get_numeric_property("Avg Transaction Size"),
            equity_funds_viewed=customer.get_numeric_property("Equity Funds Viewed"),
            bond_funds_viewed=customer.get_numeric_property("Bond Funds Viewed"),
            mixed_funds_viewed=customer.get_numeric_property("Mixed Funds Viewed"),
            alternative_funds_viewed=customer.get_numeric_property("Alternative Funds Viewed"),
            esg_interest=1.0 if customer.get_boolean_property("ESG Interest") else 0.0,
            crypto_interest=1.0 if customer.get_boolean_property("Crypto Interest") else 0.0,
            aum=float(customer.aum) if customer.aum else None,
            performance_ytd=float(customer.performanceYTD) if customer.performanceYTD else None,
        )

    async def train_model(self, customer_filter: Optional[str] = None) -> dict:
        """
        Train the matrix factorization model on customer data.
        Includes training lock to prevent concurrent retrains.

        Args:
            customer_filter: Optional filter for customers (e.g., 'ACTIVE')

        Returns:
            Training results with metrics

        Raises:
            RuntimeError: If training is already in progress (409)
        """
        # Check if training is already in progress
        if self._status == ModelStatus.TRAINING:
            raise RuntimeError("Training is already in progress. Please wait.")

        # Acquire training lock
        async with self._training_lock:
            start_time = datetime.now()
            self._status = ModelStatus.TRAINING
            logger.info("Starting model training")

            try:
                # Get customers
                if customer_filter == "ACTIVE":
                    customers = await self.customer_repository.get_active_customers()
                else:
                    customers = await self.customer_repository.get_all_customers()

                if not customers:
                    raise ValueError("No customers found for training")

                logger.info(f"Training on {len(customers)} customers")

                # Extract features
                feature_vectors = [self._extract_features(customer) for customer in customers]
                customer_ids = [fv.customer_id for fv in feature_vectors]

                # Build feature matrix
                feature_arrays = [fv.to_feature_array() for fv in feature_vectors]
                feature_matrix = np.array(feature_arrays)

                # Train the model
                self.mf_engine.fit(customer_ids, feature_matrix, FEATURE_NAMES)

                # Store customer mapping
                self._customer_map = {customer.id: customer for customer in customers}

                # Calculate training duration
                training_duration = (datetime.now() - start_time).total_seconds()

                # Calculate training metrics
                reconstruction_errors = []
                for i, customer_id in enumerate(customer_ids):
                    error = self.mf_engine.get_reconstruction_error(
                        customer_id,
                        feature_matrix[i]
                    )
                    reconstruction_errors.append(error)

                reconstruction_errors = np.array(reconstruction_errors)

                # Get convergence info from model
                convergence_info = {
                    "n_iter": getattr(self.mf_engine.model, 'n_iter_', None),
                    "reconstruction_err": getattr(self.mf_engine.model, 'reconstruction_err_', None),
                }

                training_metrics = {
                    "reconstruction_errors": {
                        "mean": float(np.mean(reconstruction_errors)),
                        "std": float(np.std(reconstruction_errors)),
                        "min": float(np.min(reconstruction_errors)),
                        "max": float(np.max(reconstruction_errors)),
                        "median": float(np.median(reconstruction_errors)),
                    },
                    "convergence_info": convergence_info,
                }

                # Store training info
                self._training_info = {
                    "timestamp": start_time.isoformat(),
                    "duration_seconds": training_duration,
                    "n_customers": len(customers),
                    "n_features": feature_matrix.shape[1],
                    "customer_filter": customer_filter,
                    "metrics": training_metrics,
                }

                # Update status
                self._status = ModelStatus.TRAINED

                logger.info(
                    f"Model training completed in {training_duration:.2f}s - "
                    f"Reconstruction error: mean={training_metrics['reconstruction_errors']['mean']:.4f}, "
                    f"std={training_metrics['reconstruction_errors']['std']:.4f}"
                )

                # Persist model
                self._save_model()

                return {
                    "status": "success",
                    "n_customers": len(customers),
                    "n_features": feature_matrix.shape[1],
                    "training_duration_seconds": training_duration,
                    "model_info": self.mf_engine.get_model_info(),
                    "training_metrics": training_metrics,
                }

            except Exception as e:
                self._status = ModelStatus.FAILED
                logger.error(f"Model training failed: {e}", exc_info=True)
                raise

    def _save_model(self) -> None:
        """Save model artifacts to disk."""
        try:
            artifacts = {
                "mf_engine": self.mf_engine,
                "customer_map": self._customer_map,
                "training_info": self._training_info,
                "method": self.method,
                "n_components": self.n_components,
                "random_state": self.random_state,
            }

            model_path = self.model_artifacts_dir / "model.pkl"
            joblib.dump(artifacts, model_path)
            logger.info(f"Model saved to {model_path}")

        except Exception as e:
            logger.error(f"Failed to save model: {e}", exc_info=True)

    def _load_model(self) -> None:
        """Load model artifacts from disk."""
        model_path = self.model_artifacts_dir / "model.pkl"

        if not model_path.exists():
            raise FileNotFoundError(f"No model found at {model_path}")

        artifacts = joblib.load(model_path)

        self.mf_engine = artifacts["mf_engine"]
        self._customer_map = artifacts["customer_map"]
        self._training_info = artifacts.get("training_info")
        self._status = ModelStatus.TRAINED

        logger.info(f"Model loaded from {model_path}")
        logger.info(f"Training info: {self._training_info}")

    def _project_customer_to_latent_space(self, customer: Customer) -> np.ndarray:
        """
        Project a new customer into latent space without retraining (cold-start handling).

        Args:
            customer: Customer entity

        Returns:
            Latent factor vector
        """
        # Extract and prepare features
        features = self._extract_features(customer).to_feature_array()
        features = np.array(features).reshape(1, -1)

        # Apply same preprocessing as training
        features_imputed = self.mf_engine.imputer.transform(features)
        features_scaled = self.mf_engine.scaler.transform(features_imputed)

        if self.method == "nmf":
            features_scaled = self.mf_engine.min_max_scaler.transform(features_scaled)

        # Transform using fitted model
        latent = self.mf_engine.model.transform(features_scaled)
        return latent[0]

    async def get_similar_customers(
        self,
        customer_id: str,
        top_k: int = 5
    ) -> List[SimilarCustomer]:
        """
        Get similar customers for a given customer.
        Supports cold-start: if customer not in training set, projects them to latent space.
        """
        if self._status != ModelStatus.TRAINED:
            raise RuntimeError("Model not trained yet. Call train_model() first.")

        # Check if customer is in training set
        if customer_id in self._customer_map:
            # Hot path: customer in training set
            max_similar = len(self._customer_map) - 1
            top_k = min(top_k, max_similar)

            similar_ids = self.mf_engine.find_similar_customers(customer_id, top_k=top_k)

            results = []
            for similar_id, score in similar_ids:
                customer = self._customer_map.get(similar_id)
                if customer:
                    results.append(
                        SimilarCustomer(
                            customer_id=similar_id,
                            similarity_score=score,
                            customer_name=customer.name,
                            segment=customer.segment.value,
                            risk_profile=customer.riskProfile.value,
                        )
                    )

            return results
        else:
            # Cold-start: project new customer
            logger.info(f"Cold-start: projecting customer {customer_id} to latent space")

            # Get customer from repository
            target_customer = await self.customer_repository.get_customer_by_id(customer_id)
            if not target_customer:
                raise ValueError(f"Customer {customer_id} not found")

            # Project to latent space
            target_latent = self._project_customer_to_latent_space(target_customer)

            # Compute similarities to all trained customers
            from sklearn.metrics.pairwise import cosine_similarity
            all_latents = self.mf_engine.latent_factors
            similarities = cosine_similarity([target_latent], all_latents)[0]

            # Get top-k
            top_k = min(top_k, len(similarities))
            top_indices = np.argsort(similarities)[::-1][:top_k]

            results = []
            for idx in top_indices:
                if similarities[idx] > 0:
                    similar_id = self.mf_engine.customer_ids[idx]
                    customer = self._customer_map.get(similar_id)
                    if customer:
                        results.append(
                            SimilarCustomer(
                                customer_id=similar_id,
                                similarity_score=float(similarities[idx]),
                                customer_name=customer.name,
                                segment=customer.segment.value,
                                risk_profile=customer.riskProfile.value,
                            )
                        )

            return results

    async def get_recommendations(
        self,
        customer_id: str,
        top_k: int = 5
    ) -> RecommendationResult:
        """Get personalized recommendations for a customer."""
        if self._status != ModelStatus.TRAINED:
            raise RuntimeError("Model not trained yet. Call train_model() first.")

        # Get target customer
        target_customer = self._customer_map.get(customer_id)
        if not target_customer:
            target_customer = await self.customer_repository.get_customer_by_id(customer_id)
            if not target_customer:
                raise ValueError(f"Customer {customer_id} not found")

        # Get similar customers
        similar_customers = await self.get_similar_customers(customer_id, top_k=top_k)

        # Calculate confidence score
        confidence = (
            sum(sc.similarity_score for sc in similar_customers) / len(similar_customers)
            if similar_customers else 0.0
        )

        # Recommend products
        recommended_products = self._recommend_products(target_customer, similar_customers)

        return RecommendationResult(
            customer_id=customer_id,
            customer_name=target_customer.name,
            similar_customers=similar_customers,
            recommended_products=recommended_products,
            confidence_score=confidence,
        )

    def _recommend_products(
        self,
        target_customer: Customer,
        similar_customers: List[SimilarCustomer]
    ) -> List[str]:
        """Recommend products based on similar customers' holdings."""
        current_holdings = set(target_customer.holdings)
        product_scores = {}

        for similar_customer in similar_customers:
            similar_customer_obj = self._customer_map.get(similar_customer.customer_id)
            if similar_customer_obj:
                for holding in similar_customer_obj.holdings:
                    if holding not in current_holdings:
                        score = product_scores.get(holding, 0.0)
                        product_scores[holding] = score + similar_customer.similarity_score

        sorted_products = sorted(
            product_scores.items(),
            key=lambda x: x[1],
            reverse=True
        )

        return [product for product, _ in sorted_products[:10]]

    async def get_customer_latent_factors(
        self,
        customer_id: str
    ) -> Optional[MatrixFactorizationResult]:
        """Get latent factors for a customer."""
        if self._status != ModelStatus.TRAINED:
            raise RuntimeError("Model not trained yet. Call train_model() first.")

        latent_factors = self.mf_engine.get_latent_factors(customer_id)
        if latent_factors is None:
            return None

        customer = self._customer_map.get(customer_id)
        if not customer:
            return None

        feature_vector = self._extract_features(customer)
        reconstruction_error = self.mf_engine.get_reconstruction_error(
            customer_id,
            np.array(feature_vector.to_feature_array())
        )

        return MatrixFactorizationResult(
            customer_id=customer_id,
            latent_factors=latent_factors.tolist(),
            reconstruction_error=reconstruction_error,
        )

    async def get_model_insights(self) -> dict:
        """Get insights about the trained model."""
        if self._status != ModelStatus.TRAINED:
            raise RuntimeError("Model not trained yet. Call train_model() first.")

        insights = {
            "model_info": self.mf_engine.get_model_info(),
            "component_explanations": [],
        }

        for i in range(self.mf_engine.n_components):
            explanation = self.mf_engine.explain_latent_factor(i, top_k=5)
            insights["component_explanations"].append({
                "component_index": i,
                "top_features": [
                    {"feature": name, "weight": weight}
                    for name, weight in explanation
                ]
            })

        return insights

    def get_model_status(self) -> dict:
        """Get current model status."""
        return {
            "status": self._status.value,
            "is_trained": self._status == ModelStatus.TRAINED,
            "training_info": self._training_info,
        }

    async def reload_data(self) -> dict:
        """Reload customer data from repository."""
        await self.customer_repository.reload_data()
        return {"message": "Data reloaded successfully"}

    async def retrain_model(
        self,
        method: Optional[str] = None,
        n_components: Optional[int] = None,
        customer_filter: Optional[str] = None
    ) -> dict:
        """
        Retrain the model with new parameters.

        Args:
            method: Factorization method ('nmf' or 'svd')
            n_components: Number of latent factors
            customer_filter: Optional filter for customers

        Returns:
            Training results
        """
        if method and method != self.method:
            self.method = method
            self.mf_engine = MatrixFactorizationEngine(
                n_components=n_components or self.n_components,
                method=method,
                random_state=self.random_state
            )
            logger.info(f"Changed factorization method to {method}")

        if n_components and n_components != self.n_components:
            self.n_components = n_components
            self.mf_engine = MatrixFactorizationEngine(
                n_components=n_components,
                method=self.method,
                random_state=self.random_state
            )
            logger.info(f"Changed n_components to {n_components}")

        return await self.train_model(customer_filter=customer_filter)

    def get_component_explanation(self, component_index: int, top_k: int = 5) -> dict:
        """Get explanation for a specific latent component."""
        if self._status != ModelStatus.TRAINED:
            raise RuntimeError("Model not trained yet. Call train_model() first.")

        if component_index >= self.mf_engine.n_components:
            raise ValueError(f"Component index out of range (max: {self.mf_engine.n_components - 1})")

        explanation = self.mf_engine.explain_latent_factor(component_index, top_k=top_k)

        return {
            "component_index": component_index,
            "top_features": [
                {"feature": name, "weight": weight}
                for name, weight in explanation
            ]
        }
