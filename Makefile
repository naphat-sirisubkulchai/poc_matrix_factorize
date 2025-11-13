# Makefile for Matrix Factorization Service

.PHONY: help start stop restart logs build clean test health status train

# Default target
help:
	@echo "Matrix Factorization Service - Available Commands:"
	@echo ""
	@echo "Server Management:"
	@echo "  make start          - Start the service using Docker Compose"
	@echo "  make stop           - Stop the service"
	@echo "  make restart        - Restart the service"
	@echo "  make build          - Build Docker image"
	@echo "  make rebuild        - Rebuild Docker image from scratch"
	@echo "  make logs           - View service logs"
	@echo "  make logs-follow    - Follow service logs"
	@echo ""
	@echo "Testing:"
	@echo "  make test           - Run curl tests"
	@echo "  make health         - Check service health"
	@echo "  make status         - Check model status"
	@echo "  make train          - Train the model"
	@echo ""
	@echo "Development:"
	@echo "  make shell          - Open shell in running container"
	@echo "  make clean          - Remove containers and volumes"
	@echo "  make ps             - Show container status"
	@echo ""
	@echo "Documentation:"
	@echo "  make docs           - Open API documentation in browser"
	@echo ""

# Server Management Commands

start:
	@echo "Starting Matrix Factorization Service..."
	docker-compose up -d
	@echo "Service started successfully!"
	@echo "API: http://localhost:8000"
	@echo "Docs: http://localhost:8000/docs"

stop:
	@echo "Stopping Matrix Factorization Service..."
	docker-compose down
	@echo "Service stopped."

restart: stop start

build:
	@echo "Building Docker image..."
	docker-compose build

rebuild:
	@echo "Rebuilding Docker image from scratch..."
	docker-compose build --no-cache

logs:
	docker-compose logs

logs-follow:
	docker-compose logs -f

ps:
	docker-compose ps

# Testing Commands

test:
	@echo "Running API tests..."
	@chmod +x test.sh
	@./test.sh

health:
	@echo "Checking service health..."
	@curl -s http://localhost:8000/api/v1/health | python3 -m json.tool || echo "Service is not running"

status:
	@echo "Checking model status..."
	@curl -s http://localhost:8000/api/v1/model/status | python3 -m json.tool || echo "Service is not running"

train:
	@echo "Training model..."
	@curl -X POST http://localhost:8000/api/v1/train | python3 -m json.tool

# Development Commands

shell:
	docker-compose exec matrix-factorization /bin/bash

clean:
	@echo "Cleaning up containers and volumes..."
	docker-compose down -v
	@echo "Cleanup complete."

clean-all: clean
	@echo "Removing Docker images..."
	docker-compose down -v --rmi all
	@echo "Full cleanup complete."

# Documentation

docs:
	@echo "Opening API documentation..."
	@open http://localhost:8000/docs || xdg-open http://localhost:8000/docs || echo "Please open http://localhost:8000/docs in your browser"

# Quick start
up: start

down: stop
