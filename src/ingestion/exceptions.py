class DatasetNotFoundError(Exception):
    """Exception raised when a dataset is not found."""

    def __init__(self, dataset_name: str):
        self.dataset_name = dataset_name
        super().__init__(f"Dataset '{dataset_name}' not found.")

class InvalidSchemaError(Exception):
    """Exception raised when the schema of a dataset is invalid."""
    pass

class MissingColumnError(Exception):
    """Exception raised when the required columns are missing."""
    pass

class DuplicatePrimaryKeyError(Exception):
    """Exception raised when the PK has duplicates."""
    pass

class InvalidDatatypeError(Exception):
    """Exception raised when there is invalid data types."""
    pass

class InvalidTargetError(Exception):
    """Exception raised when there is an unexpected Target error."""
    pass

class EmptyDatasetError(Exception):
    """Exception raised when there is an empty data set."""
    pass