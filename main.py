from src.ingestion.logger import setup_logger
from src.preprocessing.data_profiler import DataProfiler
import yaml
import pandas as pd

log = setup_logger()

def load_config(config_path: str = "config/config.yaml") -> dict:
    """Load configuration from a YAML file."""
    with open(config_path, 'r') as file:
        config = yaml.safe_load(file)
        return config

def main():
    log.info("########## PHASE 8 - STEP 2: DATA PROFILING DEMO START ##########")
 
    cfg = load_config()
    raw_path = cfg["dataset"]["raw_path"]
    primary_key = cfg["dataset"]["primary_key"]
 
    log.info("Loading raw data from %s", raw_path)
    df = pd.read_csv(raw_path)
    log.info("Loaded dataset: %d rows, %d columns", df.shape[0], df.shape[1])
 
    profiler = DataProfiler(df, primary_key=primary_key)
    bundle = profiler.run_full_profile()
 
    print("\n" + "=" * 70)
    print("STRUCTURAL PROFILE (first 8 columns)")
    print("=" * 70)
    print(bundle["structural"].head(8).to_string(index=False))
 
    print("\n" + "=" * 70)
    print("STATISTICAL PROFILE (first 8 numeric columns)")
    print("=" * 70)
    print(bundle["statistical"].head(8).to_string(index=False))
 
    print("\n" + "=" * 70)
    print("CATEGORICAL PROFILE")
    print("=" * 70)
    print(bundle["categorical"].to_string(index=False))
 
    print("\n" + "=" * 70)
    print("DUPLICATE REPORT")
    print("=" * 70)
    print(bundle["duplicates"])
 
    log.info("########## PHASE 8 - STEP 2: DATA PROFILING DEMO END ##########")

if __name__ == "__main__":
    main()