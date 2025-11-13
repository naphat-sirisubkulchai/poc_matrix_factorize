"""
API Routes for the Matrix Factorization service.
"""
from fastapi import APIRouter, Depends, HTTPException, Query
from typing import List, Optional
from src.service.recommendation_service import RecommendationService
from src.domain.models import (
    RecommendationResult,
    SimilarCustomer,
    MatrixFactorizationResult,
    TrainingResponse,
    ModelInsightsResponse,
    ModelStatusResponse,
)

router = APIRouter()


def get_recommendation_service() -> RecommendationService:
    """Dependency injection for RecommendationService."""
    from src.api.dependencies import recommendation_service
    return recommendation_service


@router.post("/train", response_model=TrainingResponse, tags=["Model Training"])
async def train_model(
    customer_filter: Optional[str] = Query(None, description="Filter customers (e.g., 'ACTIVE')"),
    service: RecommendationService = Depends(get_recommendation_service)
):
    """
    Train the matrix factorization model on customer data.

    Args:
        customer_filter: Optional filter for customers

    Returns:
        Training results
    """
    try:
        result = await service.train_model(customer_filter=customer_filter)
        return TrainingResponse(
            message="Model training completed successfully",
            data=result
        )
    except RuntimeError as e:
        # Training already in progress
        if "already in progress" in str(e):
            raise HTTPException(status_code=409, detail=str(e))
        raise HTTPException(status_code=400, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/recommendations/{customer_id}", response_model=RecommendationResult, tags=["Recommendations"])
async def get_recommendations(
    customer_id: str,
    top_k: int = Query(5, ge=1, le=20, description="Number of similar customers to consider"),
    service: RecommendationService = Depends(get_recommendation_service)
):
    """
    Get personalized recommendations for a customer.

    Args:
        customer_id: Target customer ID
        top_k: Number of similar customers to consider

    Returns:
        RecommendationResult
    """
    try:
        result = await service.get_recommendations(customer_id, top_k=top_k)
        return result
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except RuntimeError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/similar-customers/{customer_id}", response_model=List[SimilarCustomer], tags=["Similarity"])
async def get_similar_customers(
    customer_id: str,
    top_k: int = Query(5, ge=1, le=20, description="Number of similar customers to return"),
    service: RecommendationService = Depends(get_recommendation_service)
):
    """
    Get similar customers for a given customer.

    Args:
        customer_id: Target customer ID
        top_k: Number of similar customers to return

    Returns:
        List of similar customers
    """
    try:
        result = await service.get_similar_customers(customer_id, top_k=top_k)
        return result
    except RuntimeError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/latent-factors/{customer_id}", response_model=MatrixFactorizationResult, tags=["Model Analysis"])
async def get_latent_factors(
    customer_id: str,
    service: RecommendationService = Depends(get_recommendation_service)
):
    """
    Get latent factors for a customer.

    Args:
        customer_id: Customer ID

    Returns:
        MatrixFactorizationResult
    """
    try:
        result = await service.get_customer_latent_factors(customer_id)
        if result is None:
            raise HTTPException(status_code=404, detail=f"Customer {customer_id} not found")
        return result
    except RuntimeError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/model/insights", response_model=ModelInsightsResponse, tags=["Model Analysis"])
async def get_model_insights(
    service: RecommendationService = Depends(get_recommendation_service)
):
    """
    Get insights about the trained model.

    Returns:
        Model insights
    """
    try:
        result = await service.get_model_insights()
        return ModelInsightsResponse(
            message="Model insights retrieved successfully",
            data=result
        )
    except RuntimeError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/model/status", response_model=ModelStatusResponse, tags=["Model Analysis"])
async def get_model_status(
    service: RecommendationService = Depends(get_recommendation_service)
):
    """
    Get the status of the trained model with detailed training information.

    Returns:
        Model status
    """
    status_info = service.get_model_status()
    return ModelStatusResponse(
        status=status_info["status"],
        is_trained=status_info["is_trained"],
        message="Model is ready" if status_info["is_trained"] else "Model needs to be trained",
        training_info=status_info.get("training_info")
    )


# Admin endpoints
@router.post("/data/reload", tags=["Admin"])
async def reload_data(
    service: RecommendationService = Depends(get_recommendation_service)
):
    """
    Reload customer data from the data source.

    Returns:
        Success message
    """
    try:
        result = await service.reload_data()
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/model/retrain", response_model=TrainingResponse, tags=["Admin"])
async def retrain_model(
    method: Optional[str] = Query(None, description="Factorization method ('nmf' or 'svd')"),
    n_components: Optional[int] = Query(None, ge=2, le=50, description="Number of latent factors"),
    customer_filter: Optional[str] = Query(None, description="Filter customers (e.g., 'ACTIVE')"),
    service: RecommendationService = Depends(get_recommendation_service)
):
    """
    Retrain the model with new parameters.

    Args:
        method: Factorization method
        n_components: Number of latent factors
        customer_filter: Optional filter for customers

    Returns:
        Training results
    """
    try:
        result = await service.retrain_model(
            method=method,
            n_components=n_components,
            customer_filter=customer_filter
        )
        return TrainingResponse(
            message="Model retrained successfully",
            data=result
        )
    except RuntimeError as e:
        if "already in progress" in str(e):
            raise HTTPException(status_code=409, detail=str(e))
        raise HTTPException(status_code=400, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/model/components/{component_index}", tags=["Model Analysis"])
async def get_component_explanation(
    component_index: int,
    top_k: int = Query(5, ge=1, le=20, description="Number of top features to return"),
    service: RecommendationService = Depends(get_recommendation_service)
):
    """
    Get explanation for a specific latent component.

    Args:
        component_index: Index of the latent component
        top_k: Number of top features to return

    Returns:
        Component explanation
    """
    try:
        result = service.get_component_explanation(component_index, top_k=top_k)
        return {
            "message": f"Explanation for component {component_index}",
            "data": result
        }
    except RuntimeError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/health", tags=["Health"])
async def health_check():
    """
    Health check endpoint.

    Returns:
        Health status
    """
    return {
        "status": "healthy",
        "service": "Matrix Factorization Service",
        "version": "1.0.0"
    }
