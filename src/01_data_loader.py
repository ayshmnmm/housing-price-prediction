import kagglehub
import os
import shutil
import pandas as pd
from glob import glob

def load_local_data():
    local_data_dir = "data/raw"
    file_name = "India_House_Price.csv"
    target_path = os.path.join(local_data_dir, file_name)

    if not os.path.exists(target_path):
        print("Data not found locally. Downloading.")
        os.makedirs(local_data_dir, exist_ok=True)
        
        cache_path = kagglehub.dataset_download("ankushpanday1/india-house-price-prediction")
        print(f"Downloaded to cache: {cache_path}")
        
        found_files = glob(os.path.join(cache_path, "**", "*.csv"), recursive=True)
        
        if not found_files:
            raise FileNotFoundError("Could not find any CSV files in the downloaded dataset.")
        
        source_file = found_files[0]
        
        shutil.copy(source_file, target_path)
        print(f"Successfully moved {os.path.basename(source_file)} to: {target_path}")
    else:
        print(f"Using existing local data at: {target_path}")

    return pd.read_csv(target_path)

if __name__ == "__main__":
    try:
        df = load_local_data()
        print("\nSuccess! Preview of the data:")
        print(df.head())
    except Exception as e:
        print(f"\nFailed to load data: {e}")