"""
Mock data fixtures for testing.
"""
from datetime import datetime
from typing import List
from src.domain.models import (
    Customer,
    RiskProfile,
    CustomerSegment,
    CustomerStatus,
    Traits,
    Property
)


def create_mock_customers(n: int = 10) -> List[Customer]:
    """
    Create a list of mock customers for testing.

    Args:
        n: Number of customers to create (default: 10)

    Returns:
        List of Customer objects
    """
    customers = []

    for i in range(n):
        # Create properties for behavioral data
        properties = [
            Property(key="age", value=str(25 + (i * 3)), type="number"),
            Property(key="annual_income", value=str(50000 + (i * 10000)), type="number"),
            Property(key="investment_experience_years", value=str(i % 10), type="number"),
            Property(key="total_searches", value=str(10 + i * 5), type="number"),
            Property(key="fund_factsheet_reads", value=str(5 + i * 2), type="number"),
            Property(key="articles_read", value=str(3 + i), type="number"),
            Property(key="videos_watched", value=str(2 + i), type="number"),
            Property(key="buy_count", value=str(1 + (i % 5)), type="number"),
            Property(key="sell_count", value=str(i % 3), type="number"),
            Property(key="total_transactions", value=str(1 + (i % 7)), type="number"),
            Property(key="avg_transaction_size", value=str(1000 + (i * 500)), type="number"),
            Property(key="equity_funds_viewed", value=str(5 + i * 2), type="number"),
            Property(key="bond_funds_viewed", value=str(3 + i), type="number"),
            Property(key="mixed_funds_viewed", value=str(2 + i), type="number"),
            Property(key="alternative_funds_viewed", value=str(1 + (i % 3)), type="number"),
            Property(key="esg_interest", value=str(i % 2 == 0).lower(), type="boolean"),
            Property(key="crypto_interest", value=str(i % 3 == 0).lower(), type="boolean"),
        ]

        risk_profiles = [RiskProfile.MODERATE, RiskProfile.CONSERVATIVE, RiskProfile.AGGRESSIVE]
        segments = [CustomerSegment.HNI, CustomerSegment.AFFLUENT, CustomerSegment.RETAIL]

        customer = Customer(
            id=f"CUST{i:03d}",
            name=f"Customer {i}",
            title="Mr.",
            email=f"customer{i}@example.com",
            phone=f"555-{i:04d}",
            segment=segments[i % 3],
            aum=str(10000 + (i * 5000)) if i % 2 == 0 else "0",
            accountType=["Individual"],
            assignedRMName=f"RM {i % 3}",
            lastContact=datetime.now(),
            status=CustomerStatus.ACTIVE if i % 3 != 0 else CustomerStatus.INACTIVE,
            riskProfile=risk_profiles[i % 3],
            joinDate=datetime.now(),
            totalProducts=2 + (i % 5),
            address=f"{i} Main St",
            relationshipManagerName=f"RM {i % 3}",
            performanceYTD=str(0.05 + (i * 0.01)) if i % 2 == 0 else "0",
            holdings=[f"Fund{i}", f"Fund{i+1}"],
            contactHistory=5 + i,
            traits=Traits(
                personality=["analytical", "risk-aware"],
                preferences=["equity", "growth"],
                notes=f"Test customer {i}",
                tags=["test", f"group{i%3}"],
                properties=properties,
                relatedPersons=[]
            )
        )
        customers.append(customer)

    return customers


def create_mock_customer(
    customer_id: str = "TEST001",
    status: CustomerStatus = CustomerStatus.ACTIVE,
    age: int = 35,
    annual_income: int = 75000,
    risk_profile: RiskProfile = RiskProfile.MODERATE
) -> Customer:
    """
    Create a single mock customer with customizable attributes.

    Args:
        customer_id: Customer ID
        status: Customer status
        age: Customer age
        annual_income: Annual income
        risk_profile: Risk profile

    Returns:
        Customer object
    """
    properties = [
        Property(key="age", value=str(age), type="number"),
        Property(key="annual_income", value=str(annual_income), type="number"),
        Property(key="investment_experience_years", value="5", type="number"),
        Property(key="total_searches", value="50", type="number"),
        Property(key="fund_factsheet_reads", value="20", type="number"),
        Property(key="articles_read", value="10", type="number"),
        Property(key="videos_watched", value="5", type="number"),
        Property(key="buy_count", value="3", type="number"),
        Property(key="sell_count", value="1", type="number"),
        Property(key="total_transactions", value="4", type="number"),
        Property(key="avg_transaction_size", value="5000", type="number"),
        Property(key="equity_funds_viewed", value="15", type="number"),
        Property(key="bond_funds_viewed", value="10", type="number"),
        Property(key="mixed_funds_viewed", value="8", type="number"),
        Property(key="alternative_funds_viewed", value="2", type="number"),
        Property(key="esg_interest", value="true", type="boolean"),
        Property(key="crypto_interest", value="false", type="boolean"),
    ]

    return Customer(
        id=customer_id,
        name="Test Customer",
        title="Mr.",
        email="test@example.com",
        phone="555-0000",
        segment=CustomerSegment.AFFLUENT,
        aum="50000",
        accountType=["Individual"],
        assignedRMName="Test RM",
        lastContact=datetime.now(),
        status=status,
        riskProfile=risk_profile,
        joinDate=datetime.now(),
        totalProducts=3,
        address="123 Test St",
        relationshipManagerName="Test RM",
        performanceYTD="0.08",
        holdings=["Fund1", "Fund2"],
        contactHistory=10,
        traits=Traits(
            personality=["analytical"],
            preferences=["equity"],
            notes="Test customer",
            tags=["test"],
            properties=properties,
            relatedPersons=[]
        )
    )
