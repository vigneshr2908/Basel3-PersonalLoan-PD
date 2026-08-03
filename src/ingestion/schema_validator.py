"""
Module: schema_validator.py 

Author: Jyothi S
Project: Basel III Foundation IRB PD Modelling

Description
-----------
Enterprise-grade schema validation framework for validating
Personal Loan datasets before preprocessing and modelling.

Responsibilities
-- Validate dataset structure
-- Validate mandatory columns
-- validate primary key
-- validate target column
-- validate data types
-- Record validation results
-- Generate validation summary

"""

from __future__ import annotations
from pathlib import Path
from typing import Any
import logging
import pandas as pd

from .schema import DatasetSchema
from .exceptions import (
    InvalidSchemaError,
    MissingColumnError,
    DuplicatePrimaryKeyError,
    InvalidDatatypeError,
    InvalidTargetError,
    EmptyDatasetError,    
)

class SchemaValidator:
    """
    Validates the structure of the input dataset against
    the expected schema before downstream processing.

    """

    def __init__(self, dataframe: pd.DataFrame,
                 schema: DatasetSchema,
                 logger: logging.Logger):
        self.df = dataframe
        self.schema = schema
        self.logger = logger

        # stores validation results for reporting
        self.validation_results: list[dict[str, Any]] = []

        self.logger.info("=" * 70)
        self.logger.info("SCHEMA VALIDATOR INITIALIZED")
        self.logger.info("=" * 70)


    def _record_validation(
            self, validation: str, status:str, message:str,
    ) -> None:
        self.validation_results.append({
            "Validation": validation,
            "Status": status,
            "Message": message,
        })

    # MAIN ORCHESTRATOR
    def validate_dataset(self) -> None:
        self.logger.info("Starting schema validation...")
        self.validate_empty_dataset()
        self.validate_required_columns()
        self.validate_primary_key()
        self.validate_target_column()
        self.validate_data_types()
        self.validate_nullable_columns()
        self.validate_unexpected_columns()
        self.export_validation_report()

        self.logger.info("Schema validation completed successfully.")

    def validate_empty_dataset(self) -> None:
        """Validate that the dataset is not empty."""
        
        if self.df.empty:
            self._record_validation(
                validation="Empty Dataset",
                status= "Fail",
                message = "Dataset contains no records"
            )
            raise EmptyDatasetError("Dataset is empty")
        
        self._record_validation(
            validation="Empty Dataset",
            status="PASS",
            message=f"Dataset contains {len(self.df)} records."        
        )

        self.logger.info("Empty dataset validation passed")

    def validate_required_columns(self)-> None:
        missing_columns = [
            column \
            for column in self.schema.REQUIRED_COLUMNS \
            if column not in self.df.columns
        ]

        if missing_columns:
            self._record_validation(
                validation= "Required Columns",
                status="FAIL",
                message=f"Missing columns : {missing_columns}"
            )
        
        self._record_validation(
            validation= "Required Columns",
            status= "PASS",
            message= "All mandatory columns are present."
        )

        self.logger.info("PASS : Required columns validation")

    def validate_primary_key(self) ->None:

        duplicates = self.df[
            self.schema.PRIMARY_KEY
        ].duplicated().sum()

        if duplicates > 0:
            self._record_validation(
                validation= "Primary Key",
                status= "FAILED",
                message= f"{duplicates} duplicate primary key(s) detected."
            )

            raise DuplicatePrimaryKeyError(
                f"{duplicates} duplicate primary key(s) detected."
            )

        self._record_validation(
            "Primary Key",
            "PASS",
            "loan_id is unique.",
        )

        self.logger.info("PASS : Primary key validation.")

    def validate_target_column(self) -> None:

        unique_values = sorted(

            self.df[
                self.schema.TARGET_COLUMN
            ].dropna().unique()

        )

        if unique_values != [0, 1]:

            self._record_validation(
                "Target Column",
                "FAIL",
                f"Invalid Target Values : {unique_values}",
            )

            raise InvalidTargetError(
                "Target column must contain only 0 and 1."
            )

        self._record_validation(
            "Target Column",
            "PASS",
            "Binary target verified.",
        )

        self.logger.info("PASS : Target column validation.")

####################################################################
# Datatype Validation
####################################################################

####################################################################
# Datatype Validation
####################################################################

    def validate_data_types(self) -> None:
        """
        Validate the datatype category of each column.

        Supported datatype categories:
            - numeric
            - string
            - boolean
            - datetime
        """

        datatype_errors = []

        for column, expected_dtype in self.schema.EXPECTED_DTYPES.items():

            if column not in self.df.columns:
                continue

            series = self.df[column]

            if expected_dtype == "numeric":

                if not pd.api.types.is_numeric_dtype(series):

                    datatype_errors.append(
                        f"{column}: Expected Numeric, Actual {series.dtype}"
                    )

            elif expected_dtype == "string":

                if not (
                    pd.api.types.is_object_dtype(series)
                    or pd.api.types.is_string_dtype(series)
                ):

                    datatype_errors.append(
                        f"{column}: Expected String, Actual {series.dtype}"
                    )

            elif expected_dtype == "boolean":

                if not pd.api.types.is_bool_dtype(series):

                    datatype_errors.append(
                        f"{column}: Expected Boolean, Actual {series.dtype}"
                    )

            elif expected_dtype == "datetime":

                if not pd.api.types.is_datetime64_any_dtype(series):

                    datatype_errors.append(
                        f"{column}: Expected Datetime, Actual {series.dtype}"
                    )

            else:

                datatype_errors.append(
                    f"{column}: Unsupported datatype '{expected_dtype}' defined in schema."
                )

        if datatype_errors:

            self._record_validation(
                "Data Types",
                "FAIL",
                "; ".join(datatype_errors),
            )

            raise InvalidDatatypeError(
                "\n".join(datatype_errors)
            )

        self._record_validation(
            "Data Types",
            "PASS",
            "All column datatypes are valid."
        )

        self.logger.info("PASS : Datatype validation.")

####################################################################
# Nullable Columns
####################################################################

    def validate_nullable_columns(self) -> None:

        violations = []

        for column in self.df.columns:

            if column not in self.schema.NULLABLE_COLUMNS:

                if self.df[column].isnull().sum() > 0:

                    violations.append(column)

        if violations:

            self._record_validation(
                "Nullable Columns",
                "FAIL",
                f"Unexpected NULLs found in {violations}",
            )

            raise ValueError(
                f"Unexpected NULL values found in {violations}"
            )

        self._record_validation(
            "Nullable Columns",
            "PASS",
            "Nullable validation passed.",
        )

        self.logger.info("PASS : Nullable column validation.")

####################################################################
# Unexpected Columns
####################################################################

    def validate_unexpected_columns(self) -> None:

        unexpected = [

            column

            for column in self.df.columns

            if column not in self.schema.REQUIRED_COLUMNS

        ]

        if unexpected:

            self._record_validation(
                "Unexpected Columns",
                "WARNING",
                ", ".join(unexpected),
            )

            self.logger.warning(
                f"Unexpected columns detected: {unexpected}"
            )

            return

        self._record_validation(
            "Unexpected Columns",
            "PASS",
            "No unexpected columns.",
        )

        self.logger.info("PASS : Unexpected column validation.")

####################################################################
# Validation Summary
####################################################################

    def generate_validation_summary(self) -> pd.DataFrame:

        return pd.DataFrame(
            self.validation_results
        )

####################################################################
# Export Validation Report
####################################################################

    def export_validation_report(self) -> None:

        report_directory = Path(
            "outputs/reports"
        )

        report_directory.mkdir(
            parents=True,
            exist_ok=True,
        )

        report = self.generate_validation_summary()

        report.to_csv(
            report_directory / "schema_validation_report.csv",
            index=False,
        )

        self.logger.info(
            "Validation report exported successfully."
        )

        self.logger.info("=" * 60)

        self.logger.info("SCHEMA VALIDATION COMPLETED")

        self.logger.info("=" * 60)
