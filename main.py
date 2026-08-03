from src.ingestion.data_loader import load_dataset
from src.ingestion.logger import setup_logger
from src.ingestion.schema import DatasetSchema
from src.ingestion.schema_validator import SchemaValidator

logger = setup_logger()

def main():
    logger.info("Starting Basel III PD Pipeline")
    try:

        df = load_dataset(
            "data/raw/Kotak_Customer_data_Raw.csv"
        )

        validator = SchemaValidator(
            dataframe= df,
            schema= DatasetSchema(),
            logger= logger,
        )

        validator.validate_dataset()
        summary = validator.generate_validation_summary()

        print("\nValidation Summary\n")

        print(summary)

    except Exception as e:
        logger.error(f"Pipeline Aborted: {e}")
        raise e

if __name__ == "__main__":
    main()