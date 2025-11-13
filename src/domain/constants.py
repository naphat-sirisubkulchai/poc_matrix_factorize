"""
Constants used across the application.
"""

# Feature names for matrix factorization
FEATURE_NAMES = [
    "age",
    "annual_income",
    "investment_experience_years",
    "risk_tolerance_score",
    "total_searches",
    "fund_factsheet_reads",
    "articles_read",
    "videos_watched",
    "buy_count",
    "sell_count",
    "total_transactions",
    "avg_transaction_size",
    "equity_funds_viewed",
    "bond_funds_viewed",
    "mixed_funds_viewed",
    "alternative_funds_viewed",
    "esg_interest",
    "crypto_interest",
    "aum",
    "performance_ytd",
]

# Risk profile mapping
RISK_PROFILE_MAP = {
    "CONSERVATIVE": 0.0,
    "MODERATE": 0.5,
    "AGGRESSIVE": 1.0
}
