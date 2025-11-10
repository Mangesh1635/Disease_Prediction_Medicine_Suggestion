# src/build_inventory.py
import pandas as pd
import numpy as np
import os

DATA_DIR = os.path.join(os.path.dirname(__file__), '..', 'data')
os.makedirs(DATA_DIR, exist_ok=True)

def generate_inventory(medicine_list=None, out_file='inventory.csv', seed=42):
    np.random.seed(seed)
    if medicine_list is None:
        df = pd.read_csv("/Users/mangeshdhanmane/Desktop/Disease_Prediction_Inventory/data/disease_medicine_dataset_india.csv")
        unique_medicines = (
            df['Common_Medicines']
            .dropna()  # remove missing values
            .str.split(',')  # split by comma
            .explode()  # flatten lists
            .str.strip()  # remove extra spaces
            .unique()  # get unique values
        )
        unique_medicines_list = unique_medicines.tolist()

    n = len(unique_medicines_list)
    df = pd.DataFrame({
        'medicine_name': unique_medicines_list,
        'stock_remaining': np.random.randint(0, 300, n),
        'reorder_level': np.random.randint(10, 60, n)
    })
    df.to_csv(os.path.join(DATA_DIR, out_file), index=False)
    print(f"Generated inventory -> {os.path.join(DATA_DIR, out_file)}")
    return df

if __name__ == "__main__":
    generate_inventory()
