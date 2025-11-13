# API Reference

**Version**: 1.0.0
**Service**: Matrix Factorization Service for Collaborative Filtering

## Base URL

```
http://localhost:8000/api/v1
```

## Authentication

Currently, the API does not require authentication. In production, implement OAuth2 or JWT-based authentication.

**Recommended for Production**:
- OAuth2 with Bearer tokens
- API key authentication
- JWT (JSON Web Tokens)

## Response Format

All responses follow this structure:

**Success Response**:
```json
{
  "data": { ... },
  "message": "Success message"
}
```

**Error Response**:
```json
{
  "detail": "Error description"
}
```

## HTTP Status Codes

| Code | Description |
|------|-------------|
| 200 | Success |
| 400 | Bad Request (e.g., model not trained) |
| 404 | Not Found (e.g., customer doesn't exist) |
| 422 | Validation Error (invalid input) |
| 500 | Internal Server Error |

---

## Endpoints

### 1. Train Model

Train the matrix factorization model on customer data. This must be called before using recommendation endpoints.

**Endpoint**: `POST /train`

**Query Parameters**:
| Parameter | Type | Required | Default | Description |
|-----------|------|----------|---------|-------------|
| customer_filter | string | No | null | Filter customers for training (e.g., "ACTIVE") |

**Request Example**:
```bash
curl -X POST "http://localhost:8000/api/v1/train?customer_filter=ACTIVE"
```

**Response** (200 OK):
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
      "n_customers": 15,
      "n_features": 20,
      "fitted": true,
      "explained_variance_ratio": null
    }
  }
}
```

**Error Responses**:
- **500**: Training failed (e.g., invalid data format)

---

### 2. Get Recommendations

Get personalized product recommendations for a specific customer based on collaborative filtering.

**Endpoint**: `GET /recommendations/{customer_id}`

**Path Parameters**:
| Parameter | Type | Required | Description |
|-----------|------|----------|-------------|
| customer_id | string (UUID) | Yes | Customer identifier |

**Query Parameters**:
| Parameter | Type | Required | Default | Range | Description |
|-----------|------|----------|---------|-------|-------------|
| top_k | integer | No | 5 | 1-20 | Number of similar customers to consider |

**Request Example**:
```bash
curl "http://localhost:8000/api/v1/recommendations/c1a2b3c4-d5e6-f7a8-b9c0-d1e2f3a4b5c6?top_k=5"
```

**Response** (200 OK):
```json
{
  "customer_id": "c1a2b3c4-d5e6-f7a8-b9c0-d1e2f3a4b5c6",
  "customer_name": "John Anderson",
  "similar_customers": [
    {
      "customer_id": "f4g5h6i7-j8k9-l0m1-n2o3-p4q5r6s7t8u9",
      "similarity_score": 0.9523,
      "customer_name": "Sarah Wilson",
      "segment": "HNI",
      "risk_profile": "MODERATE"
    },
    {
      "customer_id": "l0m1n2o3-p4q5-r6s7-t8u9-v0w1x2y3z4a5",
      "similarity_score": 0.8845,
      "customer_name": "Jennifer Taylor",
      "segment": "AFFLUENT",
      "risk_profile": "MODERATE"
    }
  ],
  "recommended_products": [
    "NVDA",
    "AMD",
    "INTC",
    "CRM",
    "VYM",
    "SCHD"
  ],
  "confidence_score": 0.8934
}
```

**Response Fields**:
| Field | Type | Description |
|-------|------|-------------|
| customer_id | string | Target customer ID |
| customer_name | string | Customer's name |
| similar_customers | array | List of similar customers with scores |
| recommended_products | array | Product symbols recommended |
| confidence_score | float | Average similarity score (0-1) |

**Error Responses**:
- **400**: Model not trained (call `/train` first)
- **404**: Customer ID not found
- **422**: Invalid `top_k` value

---

### 3. Get Similar Customers

Find customers with similar behavioral and demographic profiles.

**Endpoint**: `GET /similar-customers/{customer_id}`

**Path Parameters**:
| Parameter | Type | Required | Description |
|-----------|------|----------|-------------|
| customer_id | string (UUID) | Yes | Customer identifier |

**Query Parameters**:
| Parameter | Type | Required | Default | Range | Description |
|-----------|------|----------|---------|-------|-------------|
| top_k | integer | No | 5 | 1-20 | Number of similar customers to return |

**Request Example**:
```bash
curl "http://localhost:8000/api/v1/similar-customers/c1a2b3c4-d5e6-f7a8-b9c0-d1e2f3a4b5c6?top_k=3"
```

**Response** (200 OK):
```json
[
  {
    "customer_id": "f4g5h6i7-j8k9-l0m1-n2o3-p4q5r6s7t8u9",
    "similarity_score": 0.9523,
    "customer_name": "Sarah Wilson",
    "segment": "HNI",
    "risk_profile": "MODERATE"
  },
  {
    "customer_id": "l0m1n2o3-p4q5-r6s7-t8u9-v0w1x2y3z4a5",
    "similarity_score": 0.8845,
    "customer_name": "Jennifer Taylor",
    "segment": "AFFLUENT",
    "risk_profile": "MODERATE"
  },
  {
    "customer_id": "n2o3p4q5-r6s7-t8u9-v0w1-x2y3z4a5b6c7",
    "similarity_score": 0.8621,
    "customer_name": "Jennifer Chen",
    "segment": "RETAIL",
    "risk_profile": "MODERATE"
  }
]
```

**Response Fields** (array of objects):
| Field | Type | Description |
|-------|------|-------------|
| customer_id | string | Similar customer's ID |
| similarity_score | float | Cosine similarity (0-1, higher is more similar) |
| customer_name | string | Customer's name |
| segment | string | Customer segment (HNI, AFFLUENT, RETAIL) |
| risk_profile | string | Risk profile (CONSERVATIVE, MODERATE, AGGRESSIVE) |

**Error Responses**:
- **400**: Model not trained
- **404**: Customer ID not found

---

### 4. Get Latent Factors

Retrieve the latent factor representation for a customer from the matrix factorization model.

**Endpoint**: `GET /latent-factors/{customer_id}`

**Path Parameters**:
| Parameter | Type | Required | Description |
|-----------|------|----------|-------------|
| customer_id | string (UUID) | Yes | Customer identifier |

**Request Example**:
```bash
curl "http://localhost:8000/api/v1/latent-factors/c1a2b3c4-d5e6-f7a8-b9c0-d1e2f3a4b5c6"
```

**Response** (200 OK):
```json
{
  "customer_id": "c1a2b3c4-d5e6-f7a8-b9c0-d1e2f3a4b5c6",
  "latent_factors": [
    0.2341,
    0.5678,
    0.1234,
    0.8765,
    0.4321,
    0.6789,
    0.2468,
    0.1357,
    0.9753,
    0.3141
  ],
  "reconstruction_error": 0.0456
}
```

**Response Fields**:
| Field | Type | Description |
|-------|------|-------------|
| customer_id | string | Customer identifier |
| latent_factors | array[float] | Latent factor vector (length = n_components) |
| reconstruction_error | float | Mean squared error of reconstruction |

**Use Cases**:
- Feature engineering for downstream models
- Customer embeddings for visualization (t-SNE, UMAP)
- Debugging similarity calculations

**Error Responses**:
- **400**: Model not trained
- **404**: Customer ID not found

---

### 5. Get Model Insights

Get insights about the trained model, including component explanations and feature importance.

**Endpoint**: `GET /model/insights`

**Request Example**:
```bash
curl "http://localhost:8000/api/v1/model/insights"
```

**Response** (200 OK):
```json
{
  "message": "Model insights retrieved successfully",
  "data": {
    "model_info": {
      "method": "nmf",
      "n_components": 10,
      "n_customers": 15,
      "n_features": 20,
      "fitted": true
    },
    "component_explanations": [
      {
        "component_index": 0,
        "top_features": [
          {
            "feature": "total_searches",
            "weight": 0.8934
          },
          {
            "feature": "articles_read",
            "weight": 0.7821
          },
          {
            "feature": "fund_factsheet_reads",
            "weight": 0.6543
          }
        ]
      },
      {
        "component_index": 1,
        "top_features": [
          {
            "feature": "risk_tolerance_score",
            "weight": 0.9123
          },
          {
            "feature": "equity_funds_viewed",
            "weight": 0.8456
          }
        ]
      }
    ]
  }
}
```

**Response Fields**:
| Field | Type | Description |
|-------|------|-------------|
| model_info | object | Model configuration and status |
| component_explanations | array | Explanation for each latent component |
| component_index | integer | Index of the latent factor |
| top_features | array | Top 5 contributing features with weights |

**Use Cases**:
- Understanding what each latent factor represents
- Feature importance analysis
- Model debugging and validation

**Error Responses**:
- **400**: Model not trained

---

### 6. Get Model Status

Check if the model has been trained and get detailed training information.

**Endpoint**: `GET /model/status`

**Request Example**:
```bash
curl "http://localhost:8000/api/v1/model/status"
```

**Response** (200 OK):

**When Trained**:
```json
{
  "status": "trained",
  "is_trained": true,
  "message": "Model is ready",
  "training_info": {
    "n_customers": 15,
    "n_features": 20,
    "n_components": 10,
    "method": "nmf",
    "trained_at": "2025-01-15T10:30:00Z"
  }
}
```

**When Not Trained**:
```json
{
  "status": "not_trained",
  "is_trained": false,
  "message": "Model needs to be trained",
  "training_info": null
}
```

**Response Fields**:
| Field | Type | Description |
|-------|------|-------------|
| status | string | Current status (trained, not_trained) |
| is_trained | boolean | Whether the model is trained |
| message | string | Human-readable status message |
| training_info | object | Details about training (null if not trained) |

---

### 7. Reload Data (Admin)

Reload customer data from the data source without retraining.

**Endpoint**: `POST /data/reload`

**Request Example**:
```bash
curl -X POST "http://localhost:8000/api/v1/data/reload"
```

**Response** (200 OK):
```json
{
  "message": "Data reloaded successfully",
  "n_customers": 20
}
```

**Use Cases**:
- Refresh data after external updates
- Clear cached data
- Prepare for retraining

---

### 8. Retrain Model (Admin)

Retrain the model with new parameters.

**Endpoint**: `POST /model/retrain`

**Query Parameters**:
| Parameter | Type | Required | Default | Range | Description |
|-----------|------|----------|---------|-------|-------------|
| method | string | No | current | - | Factorization method ('nmf' or 'svd') |
| n_components | integer | No | current | 2-50 | Number of latent factors |
| customer_filter | string | No | null | - | Filter customers (e.g., 'ACTIVE') |

**Request Example**:
```bash
curl -X POST "http://localhost:8000/api/v1/model/retrain?method=svd&n_components=15"
```

**Response** (200 OK):
```json
{
  "message": "Model retrained successfully",
  "data": {
    "status": "success",
    "n_customers": 15,
    "n_features": 20,
    "model_info": {
      "method": "svd",
      "n_components": 15,
      "fitted": true
    }
  }
}
```

**Error Responses**:
- **409**: Training already in progress
- **400**: Invalid parameters

---

### 9. Get Component Explanation

Get explanation for a specific latent component showing top contributing features.

**Endpoint**: `GET /model/components/{component_index}`

**Path Parameters**:
| Parameter | Type | Required | Description |
|-----------|------|----------|-------------|
| component_index | integer | Yes | Index of the latent component (0-based) |

**Query Parameters**:
| Parameter | Type | Required | Default | Range | Description |
|-----------|------|----------|---------|-------|-------------|
| top_k | integer | No | 5 | 1-20 | Number of top features to return |

**Request Example**:
```bash
curl "http://localhost:8000/api/v1/model/components/0?top_k=5"
```

**Response** (200 OK):
```json
{
  "message": "Explanation for component 0",
  "data": {
    "component_index": 0,
    "top_features": [
      {
        "feature": "total_searches",
        "weight": 0.8934,
        "rank": 1
      },
      {
        "feature": "articles_read",
        "weight": 0.7821,
        "rank": 2
      },
      {
        "feature": "fund_factsheet_reads",
        "weight": 0.6543,
        "rank": 3
      }
    ]
  }
}
```

**Error Responses**:
- **400**: Model not trained
- **404**: Invalid component index

---

### 10. Health Check

Check if the service is running and healthy.

**Endpoint**: `GET /health`

**Request Example**:
```bash
curl "http://localhost:8000/api/v1/health"
```

**Response** (200 OK):
```json
{
  "status": "healthy",
  "service": "Matrix Factorization Service",
  "version": "1.0.0"
}
```

---

## Endpoint Summary

| Endpoint | Method | Purpose | Auth |
|----------|--------|---------|------|
| `/health` | GET | Health check | No |
| `/train` | POST | Train model | No |
| `/model/status` | GET | Check model status | No |
| `/recommendations/{id}` | GET | Get recommendations | No |
| `/similar-customers/{id}` | GET | Find similar customers | No |
| `/latent-factors/{id}` | GET | Get latent factors | No |
| `/model/insights` | GET | Model analysis | No |
| `/model/components/{idx}` | GET | Component explanation | No |
| `/data/reload` | POST | Reload data (admin) | No |
| `/model/retrain` | POST | Retrain model (admin) | No |

## Complete Workflow Example

### Python Example

```python
import requests

BASE_URL = "http://localhost:8000/api/v1"

# 1. Check health
response = requests.get(f"{BASE_URL}/health")
print(response.json())

# 2. Check model status
response = requests.get(f"{BASE_URL}/model/status")
status = response.json()
print(f"Model trained: {status['is_trained']}")

# 3. Train the model (if not trained)
if not status['is_trained']:
    response = requests.post(f"{BASE_URL}/train?customer_filter=ACTIVE")
    training_result = response.json()
    print(f"Trained on {training_result['data']['n_customers']} customers")

# 4. Get recommendations for a customer
customer_id = "c1a2b3c4-d5e6-f7a8-b9c0-d1e2f3a4b5c6"
response = requests.get(f"{BASE_URL}/recommendations/{customer_id}?top_k=5")
recommendations = response.json()

print(f"\nRecommendations for {recommendations['customer_name']}:")
for product in recommendations['recommended_products']:
    print(f"  - {product}")

print(f"Confidence: {recommendations['confidence_score']:.2%}")

# 5. Get similar customers
response = requests.get(f"{BASE_URL}/similar-customers/{customer_id}?top_k=3")
similar_customers = response.json()

print("\nSimilar customers:")
for customer in similar_customers:
    print(f"  - {customer['customer_name']}: {customer['similarity_score']:.2%}")

# 6. Get model insights
response = requests.get(f"{BASE_URL}/model/insights")
insights = response.json()

print("\nLatent factor explanations:")
for component in insights['data']['component_explanations']:
    idx = component['component_index']
    print(f"Component {idx}:")
    for feature in component['top_features']:
        print(f"  - {feature['feature']}: {feature['weight']:.4f}")

# 7. Get specific component explanation
response = requests.get(f"{BASE_URL}/model/components/0?top_k=5")
component_detail = response.json()
print(f"\n{component_detail['message']}")
```

### cURL Example

```bash
#!/bin/bash

BASE_URL="http://localhost:8000/api/v1"
CUSTOMER_ID="c1a2b3c4-d5e6-f7a8-b9c0-d1e2f3a4b5c6"

# 1. Health check
echo "=== Health Check ==="
curl "$BASE_URL/health"
echo -e "\n"

# 2. Check model status
echo "=== Model Status ==="
curl "$BASE_URL/model/status"
echo -e "\n"

# 3. Train model
echo "=== Training Model ==="
curl -X POST "$BASE_URL/train?customer_filter=ACTIVE"
echo -e "\n"

# 4. Get recommendations
echo "=== Recommendations ==="
curl "$BASE_URL/recommendations/$CUSTOMER_ID?top_k=5"
echo -e "\n"

# 5. Get similar customers
echo "=== Similar Customers ==="
curl "$BASE_URL/similar-customers/$CUSTOMER_ID?top_k=3"
echo -e "\n"

# 6. Get latent factors
echo "=== Latent Factors ==="
curl "$BASE_URL/latent-factors/$CUSTOMER_ID"
echo -e "\n"

# 7. Get model insights
echo "=== Model Insights ==="
curl "$BASE_URL/model/insights"
echo -e "\n"

# 8. Get component explanation
echo "=== Component 0 Explanation ==="
curl "$BASE_URL/model/components/0?top_k=5"
echo -e "\n"

# Admin endpoints (use with caution in production)

# 9. Reload data
echo "=== Reload Data ==="
curl -X POST "$BASE_URL/data/reload"
echo -e "\n"

# 10. Retrain with new parameters
echo "=== Retrain Model ==="
curl -X POST "$BASE_URL/model/retrain?method=svd&n_components=15"
echo -e "\n"
```

### JavaScript/TypeScript Example

```typescript
const BASE_URL = "http://localhost:8000/api/v1";

// 1. Train model
async function trainModel() {
  const response = await fetch(`${BASE_URL}/train?customer_filter=ACTIVE`, {
    method: "POST",
  });
  const data = await response.json();
  console.log(`Model trained on ${data.data.n_customers} customers`);
  return data;
}

// 2. Get recommendations
async function getRecommendations(customerId: string, topK: number = 5) {
  const response = await fetch(
    `${BASE_URL}/recommendations/${customerId}?top_k=${topK}`
  );
  const data = await response.json();
  return data;
}

// 3. Get similar customers
async function getSimilarCustomers(customerId: string, topK: number = 5) {
  const response = await fetch(
    `${BASE_URL}/similar-customers/${customerId}?top_k=${topK}`
  );
  const data = await response.json();
  return data;
}

// Usage
(async () => {
  await trainModel();

  const customerId = "c1a2b3c4-d5e6-f7a8-b9c0-d1e2f3a4b5c6";
  const recommendations = await getRecommendations(customerId, 5);

  console.log("Recommended products:", recommendations.recommended_products);
  console.log("Confidence:", recommendations.confidence_score);

  const similarCustomers = await getSimilarCustomers(customerId, 3);
  console.log("Similar customers:", similarCustomers);
})();
```

---

## Error Handling Best Practices

### Handling "Model Not Trained" Errors

```python
import requests

def get_recommendations_safe(customer_id):
    response = requests.get(f"{BASE_URL}/recommendations/{customer_id}")

    if response.status_code == 400:
        # Model not trained, train it first
        print("Training model...")
        train_response = requests.post(f"{BASE_URL}/train")
        if train_response.status_code == 200:
            # Retry recommendation
            response = requests.get(f"{BASE_URL}/recommendations/{customer_id}")

    if response.status_code == 200:
        return response.json()
    elif response.status_code == 404:
        print(f"Customer {customer_id} not found")
        return None
    else:
        print(f"Error: {response.json()}")
        return None
```

### Retry Logic

```python
import time
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

def create_session_with_retry():
    session = requests.Session()
    retry = Retry(
        total=3,
        backoff_factor=1,
        status_forcelist=[500, 502, 503, 504]
    )
    adapter = HTTPAdapter(max_retries=retry)
    session.mount('http://', adapter)
    session.mount('https://', adapter)
    return session

session = create_session_with_retry()
response = session.get(f"{BASE_URL}/recommendations/{customer_id}")
```

---

## Rate Limiting (Future Enhancement)

In production, implement rate limiting:

**Headers**:
```
X-RateLimit-Limit: 100
X-RateLimit-Remaining: 95
X-RateLimit-Reset: 1640995200
```

**Response** (429 Too Many Requests):
```json
{
  "detail": "Rate limit exceeded. Retry after 60 seconds."
}
```

---

## Interactive API Documentation

The service provides interactive API documentation:

**Swagger UI**: `http://localhost:8000/docs`
- Test endpoints directly in the browser
- View request/response schemas
- Download OpenAPI spec

**ReDoc**: `http://localhost:8000/redoc`
- Clean, readable API documentation
- Search functionality
- Code examples

---

## OpenAPI Specification

The OpenAPI (Swagger) specification is available at:

```
http://localhost:8000/openapi.json
```

Use this to generate client libraries in any language:
```bash
# Generate Python client
openapi-generator-cli generate \
  -i http://localhost:8000/openapi.json \
  -g python \
  -o ./python-client

# Generate TypeScript client
openapi-generator-cli generate \
  -i http://localhost:8000/openapi.json \
  -g typescript-fetch \
  -o ./typescript-client
```
