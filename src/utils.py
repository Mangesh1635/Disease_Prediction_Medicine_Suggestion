# src/utils.py
import joblib
import os

BASE_DIR = os.path.join(os.path.dirname(__file__), '..')
MODEL_PATH = os.path.join(BASE_DIR, 'models', 'disease_model.pkl')
MEDICINE_PATH = os.path.join(BASE_DIR, 'data', 'disease_medicine_dataset_india.csv')
INVENTORY_PATH = os.path.join(BASE_DIR, 'data', 'inventory.csv')

def load_model():
    obj = joblib.load(MODEL_PATH)
    if isinstance(obj, dict):
        model = obj['model']
        feature_names = obj['feature_names']
    else:
        model = obj
        feature_names = list(model.feature_names_in_)
    return model, feature_names

def load_medicine_mapping():
    import pandas as pd
    import re
    import unicodedata

    def norm(s: str) -> str:
        # Normalize Unicode, remove NBSP, collapse spaces, lowercase
        s = unicodedata.normalize("NFKC", str(s)).replace("\u00a0", " ")
        s = re.sub(r"\s+", " ", s).strip().lower()
        return s

    df = pd.read_csv(MEDICINE_PATH)
    # Clean column names
    df.columns = [c.strip() for c in df.columns]
    # Create a normalized disease column for reliable matching
    if "Disease" in df.columns:
        df["Disease_norm"] = df["Disease"].apply(norm)
    else:
        raise ValueError("Column 'Disease' not found in disease_medicine_dataset_india.csv")
    # Ensure Common_Medicines exists (rename if needed)
    if "Common_Medicines" not in df.columns:
        # try to find a close column name
        for c in df.columns:
            if "medicine" in c.lower():
                df = df.rename(columns={c: "Common_Medicines"})
                break
    return df


def load_inventory():
    import pandas as pd
    return pd.read_csv(INVENTORY_PATH)
