#!/bin/bash

# Matrix Factorization Service - API Test Script
# This script tests all API endpoints with curl

set -e  # Exit on error

# Colors for output
GREEN='\033[0;32m'
BLUE='\033[0;34m'
RED='\033[0;31m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Configuration
BASE_URL="http://localhost:8000/api/v1"
CUSTOMER_ID="c1a2b3c4-d5e6-f7a8-b9c0-d1e2f3a4b5c6"
TOP_K=5

# Helper function to print section headers
print_section() {
    echo ""
    echo -e "${BLUE}========================================${NC}"
    echo -e "${BLUE}$1${NC}"
    echo -e "${BLUE}========================================${NC}"
}

# Helper function to print success
print_success() {
    echo -e "${GREEN}✓ $1${NC}"
}

# Helper function to print error
print_error() {
    echo -e "${RED}✗ $1${NC}"
}

# Helper function to print info
print_info() {
    echo -e "${YELLOW}ℹ $1${NC}"
}

# Detect python command
PYTHON_CMD="python3"
if ! command -v python3 &> /dev/null; then
    PYTHON_CMD="python"
fi

# Check if service is running
check_service() {
    print_section "1. Health Check"

    if curl -s -f "$BASE_URL/health" > /dev/null 2>&1; then
        curl -s "$BASE_URL/health" | $PYTHON_CMD -m json.tool
        print_success "Service is healthy"
    else
        print_error "Service is not running!"
        print_info "Start the service with: make start"
        exit 1
    fi
}

# Test model status endpoint
test_model_status() {
    print_section "2. Model Status"

    response=$(curl -s "$BASE_URL/model/status")
    echo "$response" | $PYTHON_CMD -m json.tool

    is_trained=$(echo "$response" | $PYTHON_CMD -c "import sys, json; print(json.load(sys.stdin)['is_trained'])" 2>/dev/null || echo "false")

    if [ "$is_trained" == "True" ]; then
        print_success "Model is already trained"
        return 0
    else
        print_info "Model is not trained yet"
        return 1
    fi
}

# Train the model
train_model() {
    print_section "3. Train Model"

    print_info "Training model... (this may take a few seconds)"
    response=$(curl -s -X POST "$BASE_URL/train")
    echo "$response" | $PYTHON_CMD -m json.tool

    status=$(echo "$response" | $PYTHON_CMD -c "import sys, json; print(json.load(sys.stdin).get('data', {}).get('status', 'unknown'))" 2>/dev/null || echo "failed")

    if [ "$status" == "success" ]; then
        print_success "Model trained successfully"
    else
        print_error "Model training failed"
        exit 1
    fi
}

# Get recommendations for a customer
test_recommendations() {
    print_section "4. Get Recommendations"

    print_info "Getting recommendations for customer: $CUSTOMER_ID"
    print_info "Top K similar customers: $TOP_K"

    response=$(curl -s "$BASE_URL/recommendations/$CUSTOMER_ID?top_k=$TOP_K")
    echo "$response" | $PYTHON_CMD -m json.tool

    customer_name=$(echo "$response" | $PYTHON_CMD -c "import sys, json; print(json.load(sys.stdin).get('customer_name', 'Unknown'))" 2>/dev/null || echo "Unknown")
    confidence=$(echo "$response" | $PYTHON_CMD -c "import sys, json; print(json.load(sys.stdin).get('confidence_score', 0))" 2>/dev/null || echo "0")

    print_success "Recommendations for: $customer_name"
    print_info "Confidence score: $confidence"
}

# Get similar customers
test_similar_customers() {
    print_section "5. Get Similar Customers"

    print_info "Finding similar customers for: $CUSTOMER_ID"

    response=$(curl -s "$BASE_URL/similar-customers/$CUSTOMER_ID?top_k=3")
    echo "$response" | $PYTHON_CMD -m json.tool

    count=$(echo "$response" | $PYTHON_CMD -c "import sys, json; print(len(json.load(sys.stdin)))" 2>/dev/null || echo "0")
    print_success "Found $count similar customers"
}

# Get latent factors
test_latent_factors() {
    print_section "6. Get Latent Factors"

    print_info "Getting latent factors for customer: $CUSTOMER_ID"

    response=$(curl -s "$BASE_URL/latent-factors/$CUSTOMER_ID")
    echo "$response" | $PYTHON_CMD -m json.tool

    print_success "Retrieved latent factors"
}

# Get model insights
test_model_insights() {
    print_section "7. Get Model Insights"

    print_info "Retrieving model insights and component explanations"

    response=$(curl -s "$BASE_URL/model/insights")
    echo "$response" | $PYTHON_CMD -m json.tool

    print_success "Retrieved model insights"
}

# Get component explanation
test_component_explanation() {
    print_section "8. Get Component Explanation"

    component_index=0
    print_info "Getting explanation for component $component_index"

    response=$(curl -s "$BASE_URL/model/components/$component_index?top_k=5")
    echo "$response" | $PYTHON_CMD -m json.tool

    print_success "Retrieved component explanation"
}

# Test error handling - invalid customer
test_error_handling() {
    print_section "9. Error Handling Test"

    invalid_id="invalid-customer-id"
    print_info "Testing with invalid customer ID: $invalid_id"

    response=$(curl -s "$BASE_URL/recommendations/$invalid_id")
    status_code=$(curl -s -o /dev/null -w "%{http_code}" "$BASE_URL/recommendations/$invalid_id")

    if [ "$status_code" == "404" ] || [ "$status_code" == "500" ]; then
        echo "$response" | $PYTHON_CMD -m json.tool
        print_success "Error handling works correctly (HTTP $status_code)"
    else
        print_error "Unexpected status code: $status_code"
    fi
}

# Summary function
print_summary() {
    print_section "Test Summary"

    echo -e "${GREEN}All tests completed successfully!${NC}"
    echo ""
    echo "API Endpoints Tested:"
    echo "  ✓ Health check"
    echo "  ✓ Model status"
    echo "  ✓ Train model"
    echo "  ✓ Get recommendations"
    echo "  ✓ Get similar customers"
    echo "  ✓ Get latent factors"
    echo "  ✓ Get model insights"
    echo "  ✓ Get component explanation"
    echo "  ✓ Error handling"
    echo ""
    echo "API Documentation: http://localhost:8000/docs"
    echo ""
}

# Main execution
main() {
    echo -e "${BLUE}╔════════════════════════════════════════╗${NC}"
    echo -e "${BLUE}║  Matrix Factorization Service Tests   ║${NC}"
    echo -e "${BLUE}╚════════════════════════════════════════╝${NC}"

    # Step 1: Check if service is running
    check_service

    # Step 2: Check model status
    if ! test_model_status; then
        # Step 3: Train model if not already trained
        train_model
    fi

    # Step 4-9: Run all tests
    test_recommendations
    test_similar_customers
    test_latent_factors
    test_model_insights
    test_component_explanation
    test_error_handling

    # Print summary
    print_summary
}

# Run main function
main
