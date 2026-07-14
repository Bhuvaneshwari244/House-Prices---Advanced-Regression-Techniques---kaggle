"""
Download script for Kaggle competition data.

Instructions:
1. Get Kaggle API credentials from https://www.kaggle.com/account
2. Place kaggle.json in C:\\Users\\<YourUsername>\\.kaggle\\
3. Run: py download_data.py
"""
import os
from pathlib import Path

try:
    from kaggle.api.kaggle_api_extended import KaggleApi
    
    api = KaggleApi()
    api.authenticate()
    
    print("Downloading competition data...")
    api.competition_download_files('house-prices-advanced-regression-techniques', path='data')
    
    print("\nExtracting files...")
    import zipfile
    
    zip_file = Path('data/house-prices-advanced-regression-techniques.zip')
    if zip_file.exists():
        with zipfile.ZipFile(zip_file, 'r') as zip_ref:
            zip_ref.extractall('data')
        zip_file.unlink()
        print("Data downloaded and extracted successfully!")
        print("\nFiles in data folder:")
        for f in Path('data').glob('*.csv'):
            print(f"  - {f.name}")
    else:
        print("Error: Zip file not found")
        
except Exception as e:
    print(f"Error: {e}")
    print("\nManual download instructions:")
    print("1. Visit: https://www.kaggle.com/c/house-prices-advanced-regression-techniques/data")
    print("2. Download: train.csv, test.csv, sample_submission.csv")
    print("3. Place them in the 'data' folder")
