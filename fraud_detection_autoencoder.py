"""
Dataset
-------
Anonymized credit-card transactions from Kaggle:
    https://www.kaggle.com/datasets/whenamancodes/fraud-detection
Usage
-----
    python fraud_detection_autoencoder.py --data creditcard.csv

"""

import argparse
import warnings

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
)

# PyOD's deep-learning AutoEncoder detector.
from pyod.models.auto_encoder import AutoEncoder

# Keep the console output readable by silencing non-critical warnings.
warnings.filterwarnings("ignore")

# Fixed random seed 
RANDOM_STATE = 42


def load_data(csv_path):
    """Load the credit-card dataset and print a short summary."""
    df = pd.read_csv(csv_path)

    n_total = len(df)
    n_fraud = int(df["Class"].sum())
    fraud_pct = 100.0 * n_fraud / n_total

    print("=" * 60)
    print("STEP 1 - LOADING DATA")
    print("=" * 60)
    print(f"Dataset shape          : {df.shape[0]} rows x {df.shape[1]} columns")
    print(f"Genuine transactions   : {n_total - n_fraud}")
    print(f"Fraudulent transactions: {n_fraud}")
    print(f"Fraud ratio            : {fraud_pct:.4f}%")
    print()
    return df


def preprocess(df):
    # Separate features/target and standardize the features.
    print("=" * 60)
    print("STEP 2 - PREPROCESSING")
    print("=" * 60)

    # `Class` is the label; everything else is an input feature.
    X = df.drop(columns=["Class"]).values
    y = df["Class"].values

    # Scale all numeric features to comparable ranges.
    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    print(f"Feature matrix         : {X.shape[0]} rows x {X.shape[1]} features")
    print("Features standardized  : mean ~ 0, std ~ 1")
    print()
    return X, y


def split_data(X, y):
    """Stratified train/test split so the rare fraud cases are present in
    both partitions in the same proportion. The AutoEncoder is unsupervised, so
    the labels are used only for the final evaluation, never for training.
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.30,
        random_state=RANDOM_STATE,
        stratify=y,
    )
    print(f"Training set           : {X_train.shape[0]} transactions")
    print(f"Test set               : {X_test.shape[0]} transactions "
          f"({int(y_test.sum())} frauds)")
    print()
    return X_train, X_test, y_train, y_test


def build_model(contamination):
    """Create the PyOD AutoEncoder.

    The architecture below compresses 30 input features down to an 8-unit
    bottleneck and back out again ([32, 16, 8, 16, 32]). 

    The constructor is wrapped in a try/except so the script works on both the
    current PyTorch-based PyOD (>= 2.0, which uses `hidden_neuron_list`).
    """
    print("=" * 60)
    print("STEP 3 - BUILDING THE AUTOENCODER")
    print("=" * 60)

    layers = [32, 16, 8, 16, 32]
    epochs = 20
    batch_size = 256

    try:
        # PyOD >= 2.0 (PyTorch backend)
        model = AutoEncoder(
            hidden_neuron_list=layers,
            epoch_num=epochs,
            batch_size=batch_size,
            contamination=contamination,
            random_state=RANDOM_STATE,
            verbose=1,
        )
    except TypeError:
        # PyOD < 2.0 (Keras/TensorFlow backend)
        model = AutoEncoder(
            hidden_neurons=layers,
            epochs=epochs,
            batch_size=batch_size,
            contamination=contamination,
            random_state=RANDOM_STATE,
            verbose=1,
        )

    print(f"Hidden layers          : {layers}")
    print(f"Epochs                 : {epochs}")
    print(f"Batch size             : {batch_size}")
    print(f"Contamination          : {contamination:.4f}")
    print()
    return model


def evaluate(model, X_test, y_test):
    """Score the test set and report standard fraud-detection metrics."""
    print("=" * 60)
    print("STEP 5 - EVALUATION ON THE TEST SET")
    print("=" * 60)

    # Continuous anomaly scores (higher = more anomalous = more likely fraud).
    scores = model.decision_function(X_test)
    # Binary predictions using the contamination threshold learned by PyOD.
    y_pred = model.predict(X_test)

    # Ranking metrics use the continuous scores and do not depend on a
    # particular threshold, which is ideal for highly imbalanced data.
    roc_auc = roc_auc_score(y_test, scores)
    avg_prec = average_precision_score(y_test, scores)

    print(f"ROC-AUC                : {roc_auc:.4f}")
    print(f"Average precision (PR) : {avg_prec:.4f}")
    print()
    print("Classification report (threshold = contamination):")
    print(classification_report(y_test, y_pred,
                                target_names=["Genuine", "Fraud"],
                                digits=4))
    print("Confusion matrix [rows = actual, cols = predicted]:")
    cm = confusion_matrix(y_test, y_pred)
    print(f"                 Pred Genuine   Pred Fraud")
    print(f"  Actual Genuine   {cm[0, 0]:>10}   {cm[0, 1]:>10}")
    print(f"  Actual Fraud     {cm[1, 0]:>10}   {cm[1, 1]:>10}")
    print()
    return scores


def show_top_anomalies(df, X, model, top_n=10):
    """Print the transactions with the highest reconstruction error."""
    print("=" * 60)
    print(f"STEP 6 - TOP {top_n} MOST ANOMALOUS TRANSACTIONS")
    print("=" * 60)

    scores = model.decision_function(X)
    order = np.argsort(scores)[::-1][:top_n]

    report = pd.DataFrame({
        "row_index": order,
        "anomaly_score": np.round(scores[order], 4),
        "amount": np.round(df.iloc[order]["Amount"].values, 2),
        "actual_class": df.iloc[order]["Class"].values,
    })
    print(report.to_string(index=False))
    print()


def main():
    parser = argparse.ArgumentParser(
        description="Credit-card fraud detection with a PyOD AutoEncoder."
    )
    parser.add_argument("--data", default="creditcard.csv",
                        help="Path to creditcard.csv")
    args = parser.parse_args()

    # 1. Load
    df = load_data(args.data)

    # 2. Preprocess
    X, y = preprocess(df)

    # 3. Train/test split
    X_train, X_test, y_train, y_test = split_data(X, y)

    # The expected anomaly ratio is simply the observed fraud rate.
    contamination = float(np.clip(y.mean(), 1e-6, 0.5))

    # 4. Build and train the AutoEncoder (unsupervised: only features are used).
    model = build_model(contamination)
    print("=" * 60)
    print("STEP 4 - TRAINING")
    print("=" * 60)
    model.fit(X_train)
    print("Training complete.\n")

    # 5. Evaluate on the held-out test set.
    evaluate(model, X_test, y_test)

    # 6. Inspect the most anomalous transactions across the full dataset.
    show_top_anomalies(df, X, model, top_n=10)

    print("Done.")


if __name__ == "__main__":
    main()