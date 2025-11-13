"""
Pytest configuration and shared fixtures.
"""
import pytest
import sys
from pathlib import Path

# Add project root to Python path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))


@pytest.fixture(scope="session")
def test_data_path():
    """Fixture providing path to test data."""
    return project_root / "mockdata.json"


@pytest.fixture(autouse=True)
def reset_service_state():
    """Reset service state between tests."""
    # This ensures each test starts with a clean state
    # You might want to reset the singleton recommendation service here
    yield
