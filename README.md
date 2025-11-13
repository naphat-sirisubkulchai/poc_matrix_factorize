# Matrix Factorization Service for Collaborative Filtering

A production-ready FastAPI service that implements matrix factorization algorithms (NMF and SVD) for customer collaborative filtering and personalized recommendations in wealth management applications.

## Overview

This service analyzes customer behavioral and demographic data to:
- **Discover similar customers** using latent factor analysis
- **Generate personalized product recommendations** based on collaborative filtering
- **Provide explainable AI insights** into customer segmentation
- **Support real-time recommendation APIs** for integration with client applications

### Key Features

- **Clean Architecture**: Separation of concerns with distinct layers (Domain, Repository, Service, API)
- **Multiple Algorithms**: Support for both NMF and SVD matrix factorization methods
- **RESTful API**: FastAPI-based REST endpoints with automatic OpenAPI documentation
- **Docker Support**: Containerized deployment with Docker and Docker Compose
- **Production-Ready**: Health checks, logging, error handling, and CORS support

## Architecture

```
src/
├── domain/              # Business entities and models
│   ├── models.py        # Customer, FeatureVector, RecommendationResult
│   └── __init__.py
├── repository/          # Data access layer
│   ├── customer_repository.py    # JSON-based customer data repository
│   └── __init__.py
├── service/             # Business logic layer
│   ├── recommendation_service.py  # Recommendation orchestration
│   └── __init__.py
├── core/                # Core algorithms
│   ├── matrix_factorization.py   # NMF/SVD implementation
│   └── __init__.py
└── api/                 # API layer
    ├── routes.py        # FastAPI endpoints
    ├── dependencies.py  # Dependency injection
    └── __init__.py
```

### Layer Responsibilities

**Domain Layer**: Pure business entities with no external dependencies
**Repository Layer**: Data access abstractions (currently JSON, extensible to databases)
**Core Layer**: Machine learning algorithms and mathematical computations
**Service Layer**: Orchestrates business logic, feature extraction, and model training
**API Layer**: HTTP endpoints, request/response handling, dependency injection

## Installation

### Prerequisites

- Python 3.11+
- Docker and Docker Compose (optional, for containerized deployment)
- 2GB+ RAM (for matrix operations)
- Git (for version control)

### Local Development Setup

```bash
# Clone the repository
git clone <repository-url>
cd poc-mactric-factorize

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Run the service
python main.py
```

The service will be available at `http://localhost:8000`

### Docker Deployment

```bash
# Build and run with Docker Compose
docker-compose up --build

# Or build and run manually
docker build -t matrix-factorization:latest .
docker run -p 8000:8000 matrix-factorization:latest
```

## Configuration

Configuration is managed through environment variables. See `.env.example` for available options:

```bash
# Data Configuration
DATA_FILE_PATH=mockdata.json

# Model Configuration
N_COMPONENTS=10              # Number of latent factors (2-100)
FACTORIZATION_METHOD=nmf     # Options: nmf, svd
RANDOM_STATE=42              # Random seed for reproducibility

# Model Persistence
MODEL_ARTIFACTS_DIR=model_artifacts
AUTO_LOAD_MODEL=true         # Automatically load saved model on startup

# Server Configuration
HOST=0.0.0.0
PORT=8000
LOG_LEVEL=info               # Options: debug, info, warning, error

# CORS Configuration
CORS_ORIGINS=["*"]           # Restrict in production: ["https://yourdomain.com"]
```

## API Usage

### API Documentation

Interactive API documentation is available at:
- **Swagger UI**: `http://localhost:8000/docs`
- **ReDoc**: `http://localhost:8000/redoc`

### Workflow

1. **Train the Model** (required first step)
2. **Get Recommendations** for specific customers
3. **Analyze Model Insights** to understand customer segmentation

### Endpoints

#### 1. Train Model

```bash
POST /api/v1/train
```

Trains the matrix factorization model on customer data.

**Query Parameters:**
- `customer_filter` (optional): Filter customers (e.g., "ACTIVE")

**Example:**
```bash
curl -X POST "http://localhost:8000/api/v1/train?customer_filter=ACTIVE"
```

**Response:**
```json
{
  "message": "Model training completed successfully",
  "data": {
    "status": "success",
    "n_customers": 15,
    "n_features": 20,
    "model_info": {
      "method": "nmf",
      "n_components": 10,
      "fitted": true
    }
  }
}
```

#### 2. Get Recommendations

```bash
GET /api/v1/recommendations/{customer_id}
```

Get personalized product recommendations for a customer.

**Path Parameters:**
- `customer_id`: Customer UUID

**Query Parameters:**
- `top_k` (optional, default=5): Number of similar customers to consider

**Example:**
```bash
curl "http://localhost:8000/api/v1/recommendations/c1a2b3c4-d5e6-f7a8-b9c0-d1e2f3a4b5c6?top_k=5"
```

**Response:**
```json
{
  "customer_id": "c1a2b3c4-d5e6-f7a8-b9c0-d1e2f3a4b5c6",
  "customer_name": "John Anderson",
  "similar_customers": [
    {
      "customer_id": "f4g5h6i7-j8k9-l0m1-n2o3-p4q5r6s7t8u9",
      "similarity_score": 0.95,
      "customer_name": "Sarah Wilson",
      "segment": "HNI",
      "risk_profile": "MODERATE"
    }
  ],
  "recommended_products": ["NVDA", "AMD", "INTC", "CRM"],
  "confidence_score": 0.89
}
```

#### 3. Get Similar Customers

```bash
GET /api/v1/similar-customers/{customer_id}
```

Find similar customers based on behavioral and demographic features.

**Example:**
```bash
curl "http://localhost:8000/api/v1/similar-customers/c1a2b3c4-d5e6-f7a8-b9c0-d1e2f3a4b5c6?top_k=5"
```

#### 4. Get Latent Factors

```bash
GET /api/v1/latent-factors/{customer_id}
```

Get the latent factor representation for a customer.

**Example:**
```bash
curl "http://localhost:8000/api/v1/latent-factors/c1a2b3c4-d5e6-f7a8-b9c0-d1e2f3a4b5c6"
```

**Response:**
```json
{
  "customer_id": "c1a2b3c4-d5e6-f7a8-b9c0-d1e2f3a4b5c6",
  "latent_factors": [0.234, 0.567, 0.123, ...],
  "reconstruction_error": 0.045
}
```

#### 5. Get Model Insights

```bash
GET /api/v1/model/insights
```

Get insights about the trained model and feature importance.

**Example:**
```bash
curl "http://localhost:8000/api/v1/model/insights"
```

#### 6. Health Check

```bash
GET /api/v1/health
```

Check service health status.

**Example:**
```bash
curl "http://localhost:8000/api/v1/health"
```

## Matrix Factorization Methods

### Non-negative Matrix Factorization (NMF)

- **Best for**: Sparse data with non-negative values
- **Interpretability**: High - components are additive and non-negative
- **Use case**: Customer segmentation, topic modeling

### Truncated SVD

- **Best for**: Dense data, dimensionality reduction
- **Interpretability**: Moderate - captures variance
- **Use case**: Feature extraction, noise reduction

## Feature Engineering

The service extracts 20 features from customer data:

### Demographic Features
- Age
- Annual Income
- Investment Experience Years
- Risk Tolerance Score (0-1 scale)

### Behavioral Features
- Total Searches
- Fund Factsheet Reads
- Articles Read
- Videos Watched
- Buy/Sell/Switch Counts
- Total Transactions
- Average Transaction Size

### Preference Features
- ESG Interest (binary)
- Crypto Interest (binary)

### Portfolio Features
- Assets Under Management (AUM)
- Performance Year-to-Date
- Fund Views by Category (Equity, Bond, Mixed, Alternative)

## Model Persistence

The service supports saving and loading trained models to avoid retraining on every restart:

**Model Artifacts Directory**: Models are saved in `model_artifacts/` (gitignored)
- **Auto-load**: Set `AUTO_LOAD_MODEL=true` to automatically load the last trained model on startup
- **Manual save**: Models are automatically saved after successful training
- **Format**: Pickle files (`.pkl`) containing model state and metadata

**Note**: The `model_artifacts/` directory is excluded from version control for security and size considerations.

## Testing

```bash
# Run all tests
pytest

# Run with coverage
pytest --cov=src tests/

# Run specific test file
pytest tests/test_recommendation_service.py
```

## Production Considerations

### Scalability
- The service is stateless and can be horizontally scaled
- Consider caching model results with Redis
- Use a database (PostgreSQL) instead of JSON for production data

### Security
- Add authentication/authorization middleware
- Configure CORS for specific origins
- Use HTTPS in production
- Implement rate limiting

### Monitoring
- Add metrics collection (Prometheus)
- Implement distributed tracing (Jaeger)
- Set up alerting for model drift

### Performance
- Pre-train models and cache results
- Implement async model training
- Use model versioning for A/B testing

## Use Cases

This service is designed for:

1. **Wealth Management Platforms**: Personalized investment product recommendations
2. **Customer Segmentation**: Identify customer clusters for targeted marketing
3. **Churn Prevention**: Find similar retained customers to predict churn risk
4. **Cross-selling**: Recommend products based on similar customer portfolios
5. **Lead Scoring**: Match prospects to similar high-value customers

## Extending the Service

### Adding a Database Repository

```python
# src/repository/postgres_customer_repository.py
from sqlalchemy import create_engine
from src.repository.customer_repository import ICustomerRepository

class PostgresCustomerRepository(ICustomerRepository):
    def __init__(self, connection_string: str):
        self.engine = create_engine(connection_string)

    async def get_all_customers(self) -> List[Customer]:
        # Implement database query
        pass
```

### Adding New Features

Modify `RecommendationService._extract_features()` to include new customer attributes.

### Custom Similarity Metrics

Extend `MatrixFactorizationEngine.find_similar_customers()` to use different distance metrics.

## Troubleshooting

### Model Training Fails
- Ensure `mockdata.json` is in the correct location
- Check that customer data has required fields
- Verify sufficient memory for matrix operations

### Poor Recommendation Quality
- Increase `n_components` for more detailed latent factors
- Add more customer features
- Use a larger training dataset
- Try different factorization methods (NMF vs SVD)

### API Performance Issues
- Enable model caching
- Reduce `top_k` parameter for faster queries
- Pre-compute similarities for frequent customers

## License

[Your License Here]

## Contributing

[Your Contributing Guidelines Here]

## Contact

[Your Contact Information Here]
