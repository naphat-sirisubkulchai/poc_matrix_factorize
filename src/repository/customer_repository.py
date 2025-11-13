"""
Customer Repository - handles data access for customer information.
"""
from typing import List, Optional, Dict, Any
from abc import ABC, abstractmethod
import json
from pathlib import Path
from src.domain.models import Customer


class ICustomerRepository(ABC):
    """Customer repository interface."""

    @abstractmethod
    async def get_all_customers(self) -> List[Customer]:
        """Get all customers."""
        pass

    @abstractmethod
    async def get_customer_by_id(self, customer_id: str) -> Optional[Customer]:
        """Get customer by ID."""
        pass

    @abstractmethod
    async def get_customers_by_segment(self, segment: str) -> List[Customer]:
        """Get customers by segment."""
        pass

    @abstractmethod
    async def get_customers_by_risk_profile(self, risk_profile: str) -> List[Customer]:
        """Get customers by risk profile."""
        pass


class JsonCustomerRepository(ICustomerRepository):
    """JSON-based customer repository implementation."""

    def __init__(self, data_file_path: str):
        """
        Initialize the repository with a JSON data file.

        Args:
            data_file_path: Path to the JSON data file
        """
        self.data_file_path = Path(data_file_path)
        self._customers: Optional[List[Customer]] = None
        self._load_data()

    def _load_data(self) -> None:
        """Load customer data from JSON file."""
        try:
            with open(self.data_file_path, 'r') as f:
                data = json.load(f)
                customers_data = data.get('customers', [])
                self._customers = [Customer(**customer) for customer in customers_data]
        except FileNotFoundError:
            raise FileNotFoundError(f"Data file not found: {self.data_file_path}")
        except json.JSONDecodeError as e:
            raise ValueError(f"Invalid JSON in data file: {e}")

    async def get_all_customers(self) -> List[Customer]:
        """Get all customers."""
        if self._customers is None:
            self._load_data()
        return self._customers or []

    async def get_customer_by_id(self, customer_id: str) -> Optional[Customer]:
        """Get customer by ID."""
        customers = await self.get_all_customers()
        for customer in customers:
            if customer.id == customer_id:
                return customer
        return None

    async def get_customers_by_segment(self, segment: str) -> List[Customer]:
        """Get customers by segment."""
        customers = await self.get_all_customers()
        return [c for c in customers if c.segment.value == segment]

    async def get_customers_by_risk_profile(self, risk_profile: str) -> List[Customer]:
        """Get customers by risk profile."""
        customers = await self.get_all_customers()
        return [c for c in customers if c.riskProfile.value == risk_profile]

    async def get_active_customers(self) -> List[Customer]:
        """Get all active customers."""
        customers = await self.get_all_customers()
        return [c for c in customers if c.status.value == "ACTIVE"]

    async def reload_data(self) -> None:
        """Reload data from the JSON file."""
        self._load_data()
