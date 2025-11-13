# Architecture Documentation

## Overview

This service implements **Clean Architecture** principles to ensure separation of concerns, testability, and maintainability. The architecture is organized into distinct layers, each with specific responsibilities.

**Technology Stack**:
- **FastAPI**: Modern, high-performance web framework
- **Python 3.11**: Type hints, async/await support
- **scikit-learn**: Matrix factorization algorithms (NMF, SVD)
- **Pydantic**: Data validation and settings management
- **NumPy**: High-performance numerical computing

## Architectural Principles

### 1. Dependency Rule
Dependencies point inward. Inner layers know nothing about outer layers:
- **Domain Layer** (innermost) has no dependencies
- **Repository & Core Layers** depend only on Domain
- **Service Layer** depends on Domain, Repository, and Core
- **API Layer** (outermost) depends on all inner layers

### 2. Separation of Concerns
Each layer has a single, well-defined responsibility:
- **Domain**: Business entities and rules
- **Repository**: Data access abstraction
- **Core**: Algorithms and computations
- **Service**: Business logic orchestration
- **API**: HTTP interface and routing

### 3. Testability
- Interfaces enable mocking and testing
- Each layer can be tested independently
- No direct dependencies on external frameworks in business logic

## Layer Details

### Domain Layer (`src/domain/`)

**Purpose**: Define core business entities and models

**Key Files**:
- `models.py`: Pydantic models for customers, features, and recommendations

**Responsibilities**:
- Define data structures
- Implement business entity methods
- Maintain business invariants

**Dependencies**: None (pure Python + Pydantic)

**Example**:
```python
class Customer(BaseModel):
    id: str
    name: str
    risk_profile: RiskProfile
    # ... other fields

    def get_numeric_property(self, key: str) -> Optional[float]:
        """Extract numeric property value by key."""
        # Business logic for feature extraction
```

### Repository Layer (`src/repository/`)

**Purpose**: Abstract data access from business logic

**Key Files**:
- `customer_repository.py`: Interface and JSON implementation

**Pattern**: Repository Pattern with dependency inversion

**Interface**:
```python
class ICustomerRepository(ABC):
    @abstractmethod
    async def get_all_customers(self) -> List[Customer]:
        pass
```

**Benefits**:
- Easy to swap data sources (JSON → Database)
- Testable with mock implementations
- Consistent data access interface

**Current Implementation**: `JsonCustomerRepository`
- Reads from `mockdata.json`
- Caches data in memory
- Provides filtering methods

**Future Extensions**:
- `PostgresCustomerRepository` for production databases
- `CachedCustomerRepository` with Redis
- `ApiCustomerRepository` for remote data sources

### Core Layer (`src/core/`)

**Purpose**: Implement core algorithms independent of business logic

**Key Files**:
- `matrix_factorization.py`: NMF and SVD implementations

**Responsibilities**:
- Matrix factorization algorithms
- Similarity calculations
- Feature normalization and scaling

**Key Components**:

#### MatrixFactorizationEngine
```python
class MatrixFactorizationEngine:
    def fit(self, customer_ids, feature_matrix, feature_names):
        """Train the factorization model"""

    def find_similar_customers(self, customer_id, top_k):
        """Find similar customers using cosine similarity"""

    def get_latent_factors(self, customer_id):
        """Get latent factor representation"""
```

**Algorithms**:

1. **NMF (Non-negative Matrix Factorization)**:
   - Decomposes `X ≈ WH` where W, H ≥ 0
   - W: Customer latent factors (n_customers × n_components)
   - H: Feature weights (n_components × n_features)
   - Good for interpretability and sparse data

2. **Truncated SVD**:
   - Decomposes `X ≈ UΣV^T`
   - U: Customer embeddings
   - Captures maximum variance
   - Good for dense data

**Similarity Metric**: Cosine similarity on latent factors
```
similarity(u, v) = (u · v) / (||u|| ||v||)
```

### Service Layer (`src/service/`)

**Purpose**: Orchestrate business logic and coordinate between layers

**Key Files**:
- `recommendation_service.py`: Main recommendation orchestration

**Responsibilities**:
- Feature extraction from customers
- Model training coordination
- Recommendation generation
- Business rule application

**Workflow**:

1. **Feature Extraction**:
   ```python
   def _extract_features(self, customer: Customer) -> CustomerFeatureVector:
       # Extract 20 features from customer data
       # Normalize risk profile, boolean flags, etc.
   ```

2. **Model Training**:
   ```python
   async def train_model(self, customer_filter):
       # 1. Fetch customers from repository
       # 2. Extract features
       # 3. Build feature matrix
       # 4. Train matrix factorization engine
       # 5. Cache customer mappings
   ```

3. **Recommendation Generation**:
   ```python
   async def get_recommendations(self, customer_id, top_k):
       # 1. Find similar customers using latent factors
       # 2. Aggregate products from similar customers
       # 3. Weight by similarity scores
       # 4. Exclude existing holdings
       # 5. Return ranked recommendations
   ```

### API Layer (`src/api/`)

**Purpose**: Expose HTTP endpoints for external consumers

**Key Files**:
- `routes.py`: FastAPI route definitions
- `dependencies.py`: Dependency injection setup

**Responsibilities**:
- HTTP request/response handling
- Input validation (via Pydantic)
- Error handling and status codes
- Dependency injection

**Dependency Injection Pattern**:
```python
def get_recommendation_service() -> RecommendationService:
    from src.api.dependencies import recommendation_service
    return recommendation_service
```

**Endpoint Design**:

| Endpoint | Method | Purpose | Layer Called |
|----------|--------|---------|--------------|
| `/health` | GET | Health check | None (direct response) |
| `/train` | POST | Train model | Service.train_model() |
| `/model/status` | GET | Check model status | Service.get_model_status() |
| `/model/retrain` | POST | Retrain with params | Service.retrain_model() |
| `/recommendations/{id}` | GET | Get recommendations | Service.get_recommendations() |
| `/similar-customers/{id}` | GET | Find similar | Service.get_similar_customers() |
| `/latent-factors/{id}` | GET | Get latent factors | Service.get_customer_latent_factors() |
| `/model/insights` | GET | Model analysis | Service.get_model_insights() |
| `/model/components/{idx}` | GET | Component details | Service.get_component_explanation() |
| `/data/reload` | POST | Reload data | Service.reload_data() |

## Data Flow

### Training Flow
```
API Layer
  ↓ [POST /train]
Service Layer
  ↓ [train_model()]
Repository Layer
  ↓ [get_all_customers()]
  ↓ [returns List<Customer>]
Service Layer
  ↓ [extract features → feature matrix]
Core Layer
  ↓ [MatrixFactorizationEngine.fit()]
  ↓ [NMF/SVD decomposition]
  ← [latent factors stored]
Service Layer
  ← [training complete]
API Layer
  ← [200 OK with training stats]
```

### Recommendation Flow
```
API Layer
  ↓ [GET /recommendations/{id}]
Service Layer
  ↓ [get_recommendations(customer_id)]
Core Layer
  ↓ [find_similar_customers()]
  ← [List<(customer_id, similarity)>]
Service Layer
  ↓ [lookup similar customers from cache]
  ↓ [aggregate products from similar customers]
  ↓ [weight by similarity, exclude existing]
  ← [RecommendationResult]
API Layer
  ← [200 OK with recommendations]
```

## Design Patterns

### 1. Repository Pattern
**Purpose**: Abstract data access
**Implementation**: `ICustomerRepository` interface with `JsonCustomerRepository` implementation
**Benefits**: Swappable data sources, testability

### 2. Dependency Injection
**Purpose**: Decouple component creation from usage
**Implementation**: FastAPI's `Depends()` with `get_recommendation_service()`
**Benefits**: Easy testing, loose coupling

### 3. Strategy Pattern
**Purpose**: Switch algorithms at runtime
**Implementation**: `method` parameter in `MatrixFactorizationEngine` (NMF vs SVD)
**Benefits**: Flexibility, extensibility

### 4. Facade Pattern
**Purpose**: Simplify complex subsystem
**Implementation**: `RecommendationService` coordinates multiple components
**Benefits**: Simple API for clients, encapsulation

## Feature Engineering Pipeline

```
Raw Customer Data
  ↓
Domain Model (Customer)
  ↓
Feature Extraction (CustomerFeatureVector)
  ↓ [20 features extracted]
Feature Matrix (numpy array)
  ↓
Normalization (StandardScaler)
  ↓
MinMax Scaling (for NMF, optional)
  ↓
Matrix Factorization
  ↓
Latent Factors (n_components dimensions)
```

**Features Extracted**:
1. Demographics: age, income, experience
2. Behavior: searches, reads, views, transactions
3. Preferences: ESG interest, crypto interest
4. Portfolio: AUM, performance, fund allocations

## Model Persistence and Caching

### Current Implementation
The service includes model persistence features:

**Model Artifacts**:
- Saved to `model_artifacts/` directory (gitignored)
- Format: Pickle files (.pkl) with model state and metadata
- Auto-load on startup: Configurable via `AUTO_LOAD_MODEL` setting

**Benefits**:
- Avoid retraining on every restart
- Faster startup time
- Model versioning support

**Security Note**: Pickle files can execute arbitrary code, so only load trusted models.

## Scalability Considerations

### Current Architecture
- **Single instance**: In-memory model storage with optional disk persistence
- **Async support**: FastAPI with async/await for I/O operations
- **Training lock**: Prevents concurrent training operations
- **JSON data source**: Not suitable for large datasets (use database in production)

### Scalability Improvements

#### 1. Horizontal Scaling
```
Load Balancer
  ↓
[API Instance 1] [API Instance 2] [API Instance 3]
         ↓              ↓              ↓
      Shared Model Store (S3/Redis)
               ↓
         Shared Database (PostgreSQL)
```

**Changes Required**:
- Store trained model in Redis or S3
- Use database for customer data (PostgreSQL recommended)
- Implement model versioning with timestamps
- Use distributed locking for training operations

#### 2. Background Task Processing
```python
# Use FastAPI BackgroundTasks for async training
from fastapi import BackgroundTasks

@router.post("/train-async")
async def train_model_async(background_tasks: BackgroundTasks):
    background_tasks.add_task(service.train_model)
    return {"status": "training_started", "message": "Check /model/status"}
```

**Alternative**: Use Celery for robust background job processing

#### 3. Batch Processing
- Pre-compute recommendations for all customers
- Store in cache
- Refresh periodically (e.g., daily)

#### 4. Model Serving
```
Training Service    →   Model Registry (MLflow)
                              ↓
Prediction Service  ←   Load versioned model
```

## Testing Strategy

### Unit Tests
- **Domain Layer**: Test entity methods
- **Repository Layer**: Test with mock data
- **Core Layer**: Test algorithms with synthetic data
- **Service Layer**: Mock repository and core
- **API Layer**: Test with FastAPI TestClient

### Integration Tests
- End-to-end API tests
- Database integration tests
- Real model training tests

### Example Test Structure
```python
# tests/test_recommendation_service.py
@pytest.fixture
def mock_repository():
    return MockCustomerRepository()

async def test_train_model(mock_repository):
    service = RecommendationService(mock_repository)
    result = await service.train_model()
    assert result["status"] == "success"
```

## Error Handling

### Error Propagation
```
API Layer
  ↓ [catches HTTPException]
  ← [returns 4xx/5xx status code]

Service Layer
  ↓ [raises ValueError, RuntimeError]
  ↑ [propagates to API]

Repository/Core Layer
  ↓ [raises specific exceptions]
  ↑ [propagates to Service]
```

### Error Types
- **ValueError**: Invalid input (e.g., customer not found)
- **RuntimeError**: Model not trained
- **HTTPException**: API-level errors (404, 400, 500)

## Performance Optimization

### Current Bottlenecks
1. **Training**: O(n × f) for feature extraction
2. **Similarity Search**: O(n) for each query
3. **Data Loading**: Reads entire JSON file

### Optimization Strategies

#### 1. Caching
```python
from functools import lru_cache

@lru_cache(maxsize=1000)
def get_similar_customers_cached(customer_id):
    return service.get_similar_customers(customer_id)
```

#### 2. Indexing (FAISS)
```python
import faiss
index = faiss.IndexFlatIP(n_components)
index.add(latent_factors)
distances, indices = index.search(query_vector, k=5)
```

#### 3. Lazy Loading
- Load customer data on demand
- Paginate results
- Stream large datasets

## Security Considerations

### Current State
- No authentication (development only)
- Open CORS policy (configurable via `CORS_ORIGINS`)
- No rate limiting
- Model artifacts excluded from git (`.gitignore`)

### Production Requirements

#### 1. Authentication
```python
from fastapi.security import OAuth2PasswordBearer, HTTPBearer

# Option 1: OAuth2
oauth2_scheme = OAuth2PasswordBearer(tokenUrl="token")

# Option 2: Bearer token
bearer_scheme = HTTPBearer()

@router.get("/recommendations/{customer_id}")
async def get_recommendations(
    customer_id: str,
    token: str = Depends(oauth2_scheme)
):
    # Verify token and authorize
    user = verify_token(token)
    # Check if user can access customer_id data
```

#### 2. Authorization
- **Role-based access control (RBAC)**:
  - `admin`: Can train models, reload data, access all customers
  - `analyst`: Can view insights, recommendations for authorized customers
  - `api_user`: Can get recommendations for specific customers
- **Customer data access restrictions**: Users should only access their own data
- **Admin-only endpoints**: `/data/reload`, `/model/retrain`

#### 3. Rate Limiting
```python
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded

limiter = Limiter(key_func=get_remote_address)
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

@router.get("/recommendations/{customer_id}")
@limiter.limit("10/minute")  # 10 requests per minute per IP
async def get_recommendations(...):
    pass

@router.post("/train")
@limiter.limit("1/hour")  # 1 training per hour
async def train_model(...):
    pass
```

#### 4. Model Security
**Pickle Security**: Pickle files can execute arbitrary code
- Only load models from trusted sources
- Consider alternative formats (ONNX, joblib with protocol restrictions)
- Validate model checksums before loading
- Use signed models in production

**Example**:
```python
import hashlib
import pickle

def save_model_secure(model, path):
    """Save model with checksum."""
    with open(path, 'wb') as f:
        pickle.dump(model, f)

    # Save checksum
    with open(path, 'rb') as f:
        checksum = hashlib.sha256(f.read()).hexdigest()

    with open(f"{path}.sha256", 'w') as f:
        f.write(checksum)

def load_model_secure(path):
    """Load model and verify checksum."""
    # Verify checksum
    with open(path, 'rb') as f:
        actual = hashlib.sha256(f.read()).hexdigest()

    with open(f"{path}.sha256", 'r') as f:
        expected = f.read().strip()

    if actual != expected:
        raise ValueError("Model checksum mismatch")

    with open(path, 'rb') as f:
        return pickle.load(f)
```

## Monitoring and Observability

### Metrics to Track
- Request latency (p50, p95, p99)
- Model training duration
- Recommendation quality (CTR, conversion rate)
- Error rates by endpoint
- Model drift (feature distribution changes)

### Logging Strategy
```python
logger.info(f"Training model on {n_customers} customers")
logger.warning(f"Customer {customer_id} not found")
logger.error(f"Matrix factorization failed: {e}")
```

### Health Checks
- `/health`: Service availability
- `/model/status`: Model readiness
- Database connectivity
- Memory usage

## Deployment Architecture

### Docker Deployment
```
Docker Container (matrix-factorization-service)
  ├── Python 3.11 Runtime
  ├── FastAPI Application (main.py)
  ├── Uvicorn ASGI Server
  ├── Model Artifacts Volume
  └── Health Check Endpoint
```

**Key Features**:
- Multi-stage build for smaller image size
- Non-root user for security
- Health check with 30s interval
- Automatic restart on failure
- Volume mount for persistent model storage

### Production Deployment Options

#### 1. Kubernetes
```yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: matrix-factorization
spec:
  replicas: 3
  template:
    spec:
      containers:
      - name: api
        image: matrix-factorization:latest
        resources:
          requests:
            memory: "2Gi"
            cpu: "1000m"
        livenessProbe:
          httpGet:
            path: /api/v1/health
            port: 8000
```

#### 2. Cloud Run / AWS Lambda
- Stateless deployment
- Auto-scaling based on demand
- Requires external model storage (S3, Cloud Storage)

#### 3. Traditional VPS/EC2
- Docker Compose deployment
- Nginx reverse proxy for SSL termination
- Systemd service management

## Future Enhancements

### Short-term (1-3 months)
1. **Database Integration**: PostgreSQL repository implementation
2. **Caching Layer**: Redis for recommendations and model results
3. **Authentication**: OAuth2/JWT implementation
4. **Admin Dashboard**: Web UI for model management
5. **Metrics**: Prometheus metrics export
6. **Logging**: Structured logging with ELK stack integration

### Medium-term (3-6 months)
1. **A/B Testing Framework**: Compare different models/algorithms
2. **Model Versioning**: Track and rollback models
3. **Online Learning**: Incremental updates without full retraining
4. **Feature Store**: Centralized feature management
5. **Explainability**: SHAP values for recommendations
6. **Multi-tenancy**: Support multiple organizations

### Long-term (6-12 months)
1. **Deep Learning Models**: Neural collaborative filtering (NCF)
2. **Multi-objective Optimization**: Balance multiple recommendation goals
3. **Contextual Recommendations**: Time, location, device-aware
4. **Real-time Features**: Stream processing with Kafka/Flink
5. **GraphQL API**: Alternative to REST for flexible queries
6. **Mobile SDK**: Client libraries for iOS/Android
