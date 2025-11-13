"""
Domain models for the Matrix Factorization service.
These represent the core business entities.
"""
from typing import List, Dict, Optional, Any
from pydantic import BaseModel, Field
from datetime import datetime
from enum import Enum


class RiskProfile(str, Enum):
    """Customer risk profile enumeration."""
    CONSERVATIVE = "CONSERVATIVE"
    MODERATE = "MODERATE"
    AGGRESSIVE = "AGGRESSIVE"


class CustomerSegment(str, Enum):
    """Customer segment enumeration."""
    HNI = "HNI"
    AFFLUENT = "AFFLUENT"
    RETAIL = "RETAIL"


class CustomerStatus(str, Enum):
    """Customer status enumeration."""
    ACTIVE = "ACTIVE"
    INACTIVE = "INACTIVE"
    PROSPECT = "PROSPECT"


class Property(BaseModel):
    """Customer property model."""
    key: str
    value: str
    type: str


class RelatedPerson(BaseModel):
    """Related person model."""
    name: str
    relationship: str
    phone: Optional[str] = None
    email: Optional[str] = None
    notes: Optional[str] = None


class Traits(BaseModel):
    """Customer traits model."""
    personality: List[str] = Field(default_factory=list)
    preferences: List[str] = Field(default_factory=list)
    notes: str = ""
    tags: List[str] = Field(default_factory=list)
    properties: List[Property] = Field(default_factory=list)
    relatedPersons: List[RelatedPerson] = Field(default_factory=list)


class Customer(BaseModel):
    """Customer domain model."""
    id: str
    name: str
    title: str
    email: str
    phone: str
    segment: CustomerSegment
    aum: str
    accountType: List[str] = Field(default_factory=list)
    assignedRMName: str
    lastContact: datetime
    status: CustomerStatus
    riskProfile: RiskProfile
    joinDate: datetime
    totalProducts: int
    address: str
    relationshipManagerName: str
    performanceYTD: str
    holdings: List[str] = Field(default_factory=list)
    contactHistory: int
    traits: Traits

    def get_numeric_property(self, key: str) -> Optional[float]:
        """Extract numeric property value by key."""
        for prop in self.traits.properties:
            if prop.key == key and prop.type == "number":
                try:
                    return float(prop.value)
                except (ValueError, TypeError):
                    return None
        return None

    def get_boolean_property(self, key: str) -> Optional[bool]:
        """Extract boolean property value by key."""
        for prop in self.traits.properties:
            if prop.key == key and prop.type == "boolean":
                return prop.value.lower() == "true"
        return None

    def get_text_property(self, key: str) -> Optional[str]:
        """Extract text property value by key."""
        for prop in self.traits.properties:
            if prop.key == key and prop.type == "text":
                return prop.value
        return None


class CustomerFeatureVector(BaseModel):
    """Feature vector extracted from customer data for matrix factorization."""
    customer_id: str
    age: Optional[float] = None
    annual_income: Optional[float] = None
    investment_experience_years: Optional[float] = None
    risk_tolerance_score: float = 0.0  # 0=Conservative, 0.5=Moderate, 1.0=Aggressive
    total_searches: Optional[float] = None
    fund_factsheet_reads: Optional[float] = None
    articles_read: Optional[float] = None
    videos_watched: Optional[float] = None
    buy_count: Optional[float] = None
    sell_count: Optional[float] = None
    total_transactions: Optional[float] = None
    avg_transaction_size: Optional[float] = None
    equity_funds_viewed: Optional[float] = None
    bond_funds_viewed: Optional[float] = None
    mixed_funds_viewed: Optional[float] = None
    alternative_funds_viewed: Optional[float] = None
    esg_interest: float = 0.0
    crypto_interest: float = 0.0
    aum: Optional[float] = None
    performance_ytd: Optional[float] = None

    def to_feature_array(self) -> List[float]:
        """Convert to normalized feature array for matrix factorization."""
        features = [
            self.age or 0.0,
            self.annual_income or 0.0,
            self.investment_experience_years or 0.0,
            self.risk_tolerance_score,
            self.total_searches or 0.0,
            self.fund_factsheet_reads or 0.0,
            self.articles_read or 0.0,
            self.videos_watched or 0.0,
            self.buy_count or 0.0,
            self.sell_count or 0.0,
            self.total_transactions or 0.0,
            self.avg_transaction_size or 0.0,
            self.equity_funds_viewed or 0.0,
            self.bond_funds_viewed or 0.0,
            self.mixed_funds_viewed or 0.0,
            self.alternative_funds_viewed or 0.0,
            self.esg_interest,
            self.crypto_interest,
            self.aum or 0.0,
            self.performance_ytd or 0.0,
        ]
        return features


class MatrixFactorizationResult(BaseModel):
    """Result of matrix factorization."""
    customer_id: str
    latent_factors: List[float]
    reconstruction_error: float


class SimilarCustomer(BaseModel):
    """Similar customer recommendation."""
    customer_id: str
    similarity_score: float
    customer_name: str
    segment: str
    risk_profile: str


class RecommendationResult(BaseModel):
    """Recommendation result for a customer."""
    customer_id: str
    customer_name: str
    similar_customers: List[SimilarCustomer]
    recommended_products: List[str] = Field(default_factory=list)
    confidence_score: float


class ModelStatus(str, Enum):
    """Model training status."""
    IDLE = "idle"
    TRAINING = "training"
    TRAINED = "trained"
    FAILED = "failed"


class TrainingResponse(BaseModel):
    """Response model for training endpoint."""
    message: str
    data: dict


class ModelInsightsResponse(BaseModel):
    """Response model for model insights endpoint."""
    message: str
    data: dict


class ModelStatusResponse(BaseModel):
    """Response model for model status endpoint."""
    status: ModelStatus
    is_trained: bool
    message: str
    training_info: Optional[dict] = None
