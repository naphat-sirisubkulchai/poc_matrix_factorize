"""Repository layer - handles data access."""
from .customer_repository import ICustomerRepository, JsonCustomerRepository

__all__ = ["ICustomerRepository", "JsonCustomerRepository"]
