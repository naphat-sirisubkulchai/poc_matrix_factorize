# Quick Start Guide

## Prerequisites

- Docker and Docker Compose installed
- Python 3 (for pretty-printing JSON in tests)

## Using the Makefile

The project includes a comprehensive Makefile for easy server management.

### View all available commands

```bash
make help
```

### Server Management

```bash
# Start the service
make start

# Stop the service
make stop

# Restart the service
make restart

# View logs
make logs

# Follow logs in real-time
make logs-follow

# Check container status
make ps
```

### Testing

```bash
# Run complete test suite
make test

# Check service health
make health

# Check model training status
make status

# Train the model
make train
```

### Development

```bash
# Build Docker image
make build

# Rebuild from scratch (no cache)
make rebuild

# Open shell in running container
make shell

# Clean up containers and volumes
make clean

# Full cleanup (including images)
make clean-all
```

### Documentation

```bash
# Open API documentation in browser
make docs
```

## Using the Test Script

The `test.sh` script provides comprehensive API testing with colored output.

### Run all tests

```bash
./test.sh
```

### What it tests

1. **Health Check** - Verifies service is running
2. **Model Status** - Checks if model is trained
3. **Train Model** - Trains the model (if not already trained)
4. **Get Recommendations** - Tests recommendation endpoint
5. **Get Similar Customers** - Tests similarity search
6. **Get Latent Factors** - Tests factor retrieval
7. **Get Model Insights** - Tests model analysis
8. **Get Component Explanation** - Tests component breakdown
9. **Error Handling** - Tests invalid input handling

### Example Output

```
╔════════════════════════════════════════╗
║  Matrix Factorization Service Tests   ║
╚════════════════════════════════════════╝

========================================
1. Health Check
========================================
{
    "status": "healthy",
    "service": "Matrix Factorization Service",
    "version": "1.0.0"
}
✓ Service is healthy

========================================
2. Model Status
========================================
✓ Model is already trained

... (more tests)

========================================
Test Summary
========================================
All tests completed successfully!
```

## Quick Workflow

### First Time Setup

```bash
# 1. Start the service
make start

# 2. Wait a few seconds for service to be healthy
sleep 3

# 3. Run tests
make test
```

### Daily Development

```bash
# Start service
make start

# Check health
make health

# View logs
make logs-follow

# Run tests after changes
make test

# Stop service when done
make stop
```

### Troubleshooting

```bash
# View container status
make ps

# Check logs for errors
make logs

# Restart service
make restart

# Full cleanup and restart
make clean
make start
```

## Manual cURL Testing

If you prefer manual testing:

```bash
# Health check
curl http://localhost:8000/api/v1/health

# Train model
curl -X POST http://localhost:8000/api/v1/train

# Get recommendations
curl "http://localhost:8000/api/v1/recommendations/c1a2b3c4-d5e6-f7a8-b9c0-d1e2f3a4b5c6?top_k=5"

# Pretty print with jq (if installed)
curl -s http://localhost:8000/api/v1/health | jq

# Or with python
curl -s http://localhost:8000/api/v1/health | python3 -m json.tool
```

## API Documentation

Once the service is running, access interactive documentation:

- **Swagger UI**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc
- **OpenAPI JSON**: http://localhost:8000/openapi.json

## Environment Configuration

Create a `.env` file to customize settings:

```bash
# Copy example
cp .env.example .env

# Edit configuration
nano .env
```

Key settings:
- `N_COMPONENTS` - Number of latent factors (default: 10)
- `FACTORIZATION_METHOD` - Algorithm: nmf or svd (default: nmf)
- `LOG_LEVEL` - Logging level (default: info)

## Next Steps

1. Explore the API documentation at http://localhost:8000/docs
2. Modify `mockdata.json` with your own customer data
3. Adjust model parameters in `.env`
4. Integrate the API into your application

## Common Commands Cheat Sheet

```bash
make start          # Start everything
make test           # Test all endpoints
make logs-follow    # Watch logs
make stop           # Stop everything
make restart        # Restart service
make health         # Quick health check
make docs           # Open API docs
```

---

For more details, see:
- [README.md](README.md) - Full documentation
- [API.md](API.md) - API reference
- [ARCHITECTURE.md](ARCHITECTURE.md) - Architecture details
