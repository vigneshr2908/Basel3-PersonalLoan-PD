"""
Module: schema.py

Author: Vignesh R
Project: Basel III Foundation IRB PD Modelling

Description
-----------
Defines the expected schema for the Personal Loan dataset.
This schema is used during ingestion to validate incoming datasets
before any preprocessing or modelling begins.

Future Enhancements
-------------------
- Load schema dynamically from YAML
- Support multiple portfolios
- Version controlled schema registry

One improvement I'd make before we continue: 
rather than hardcoding the schema in Python, 
we will later migrate it to config/schema.yaml. 
This is the approach used in enterprise data platforms 
because it allows new portfolios or schema changes without 
modifying source code. For learning and initial development, 
however, the Python-based schema above is a good starting point.

"""

from dataclasses import dataclass, field
from typing import Dict, List

@dataclass(frozen=True)
class DatasetSchema:
    """
    Dataset Schema Configuration
    """
    PRIMARY_KEY: str="loan_id"
    TARGET_COLUMN: str="default"
    REQUIRED_COLUMNS: List[str]=(
        "loan_id",
        "age",
        "annual_income",
        "employment_type",
        "employment_length_yrs",
        "home_ownership",
        "loan_amount",
        "term_months",
        "interest_rate",
        "purpose",
        "credit_score",
        "grade",
        "num_open_accounts",
        "utilization",
        "dti",
        "delinq_2yrs",
        "derogatory_public_records",
        "inquiries_6m",
        "credit_history_length_yrs",
        "account_age_years",
        "region",
        "has_coapplicant",
        "default",
    )

    # Expected Data Types
    EXPECTED_DTYPES: Dict[str, str] = field(
    default_factory=lambda: {
        "loan_id": "numeric",          # or "string" if business requires alphanumeric IDs
        "age": "numeric",
        "annual_income": "numeric",
        "employment_type": "string",
        "employment_length_yrs": "numeric",
        "home_ownership": "string",
        "loan_amount": "numeric",
        "term_months": "numeric",
        "interest_rate": "numeric",
        "purpose": "string",
        "credit_score": "numeric",
        "grade": "string",
        "num_open_accounts": "numeric",
        "utilization": "numeric",
        "dti": "numeric",
        "delinq_2yrs": "numeric",
        "derogatory_public_records": "numeric",
        "inquiries_6m": "numeric",
        "credit_history_length_yrs": "numeric",
        "account_age_years": "numeric",
        "region": "string",
        "has_coapplicant": "numeric",
        "default": "numeric"
        }
    )

    # Nullable Columns
    NULLABLE_COLUMNS = {
        "employment_length_yrs",
    }

s = DatasetSchema()
print(s.TARGET_COLUMN)