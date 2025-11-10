import os
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

DATA_DIR = os.path.join(os.path.dirname(__file__), '..', 'data')
MODEL_DIR = os.path.join(os.path.dirname(__file__), '..', 'models')
os.makedirs(MODEL_DIR, exist_ok=True)

def load_data():
    train = pd.read_csv(os.path.join(DATA_DIR, 'Training.csv'))
    test  = pd.read_csv(os.path.join(DATA_DIR, 'Testing.csv'))

    # Remove unnamed or empty columns
    train = train.loc[:, ~train.columns.str.contains('^Unnamed')]
    test  = test.loc[:, ~test.columns.str.contains('^Unnamed')]
    return train, test


def train_and_save():
    train, test = load_data()

    # assume last column is target 'prognosis' (adjust if column name differs)
    target_col = 'prognosis'
    if target_col not in train.columns:
        raise ValueError(f"Expected target column '{target_col}' in Training.csv")

    X_train = train.drop(columns=[target_col])
    y_train = train[target_col]
    X_test  = test.drop(columns=[target_col])
    y_test  = test[target_col]

    print("Training features shape:", X_train.shape)
    print("Unique diseases (train):", y_train.nunique())

    model = RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)
    print(f"\nTest Accuracy: {acc*100:.2f}%\n")
    print("Classification Report:")
    print(classification_report(y_test, preds))

    # Save model and feature names
    save_path = os.path.join(MODEL_DIR, 'disease_model.pkl')
    joblib.dump({
        'model': model,
        'feature_names': list(X_train.columns)
    }, save_path)
    print(f"Saved model to {save_path}")

    # Optional: save confusion matrix plot
    cm = confusion_matrix(y_test, preds, labels=np.unique(y_test))
    plt.figure(figsize=(12,10))
    sns.heatmap(cm, annot=False, fmt='d', cmap='Blues')
    plt.title('Confusion Matrix (rows=true, cols=pred)')
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.tight_layout()
    plt.savefig(os.path.join(MODEL_DIR, 'confusion_matrix.png'))
    print("Saved confusion matrix image.")

if __name__ == "__main__":
    train_and_save()
