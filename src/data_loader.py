"""
Data Loading, Audit, and Splitting Module
Loads historical transaction data (Kaggle creditcard.csv or fallback synthetic CSV),
audits missing values/duplicates/class balance, and performs leakage-free splits.
"""

import os
import pandas as pd
from sklearn.model_selection import train_test_split


def inspect_dataset(df, target_col):
    """Computes dataset summary statistics for the project audit deliverable."""
    missing_total = int(df.isna().sum().sum())
    duplicate_rows = int(df.duplicated().sum())
    class_counts = df[target_col].value_counts().to_dict()
    total = len(df)
    fraud_count = int(class_counts.get(1, 0))
    genuine_count = int(class_counts.get(0, 0))

    summary = {
        "total_rows": int(total),
        "total_columns": int(df.shape[1]),
        "missing_values": missing_total,
        "duplicate_rows": duplicate_rows,
        "genuine_count": genuine_count,
        "fraud_count": fraud_count,
        "fraud_percentage": float((fraud_count / total) * 100.0) if total > 0 else 0.0,
    }
    return summary


def load_and_split_data(
    data_path=None,
    test_size=0.20,
    val_size=0.20,
    split_strategy="stratified",
    drop_duplicates=False,
    random_state=42,
):
    """
    Loads the transaction dataset and splits it into Train (60%), Validation (20%),
    and untouched Test (20%) sets without data leakage.

    Parameters:
        data_path (str, optional): CSV path. Defaults to data/creditcard.csv if present.
        test_size (float): Test fraction (default 0.20).
        val_size (float): Validation fraction of total dataset (default 0.20).
        split_strategy (str): 'stratified' (default) or 'chronological' (if Time/timestamp exists).
        drop_duplicates (bool): Whether to remove exact duplicate rows before splitting.
        random_state (int): Seed for reproducibility.

    Returns:
        tuple: (X_train, X_val, X_test, y_train, y_val, y_test, metadata)
    """
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_dir = os.path.join(base_dir, "data")

    if data_path is None:
        creditcard_file = os.path.join(data_dir, "creditcard.csv")
        ecommerce_file = os.path.join(data_dir, "ecommerce_transactions.csv")
        if os.path.exists(creditcard_file):
            data_path = creditcard_file
        elif os.path.exists(ecommerce_file):
            data_path = ecommerce_file
        else:
            raise FileNotFoundError(
                f"No dataset found in {data_dir}. Run download_real_kaggle_dataset.py first."
            )

    print(f"[DataLoader] Loading dataset from: {data_path}")
    df = pd.read_csv(data_path)

    if "Class" in df.columns:
        target_col = "Class"
        dataset_type = "kaggle_creditcard"
    elif "is_fraud" in df.columns:
        target_col = "is_fraud"
        dataset_type = "ecommerce"
    else:
        target_col = df.columns[-1]
        dataset_type = "generic"

    audit = inspect_dataset(df, target_col)
    print(
        f"[DataLoader] Audit: {audit['total_rows']:,} rows, {audit['total_columns']} cols | "
        f"Missing: {audit['missing_values']} | Duplicates: {audit['duplicate_rows']:,} | "
        f"Fraud: {audit['fraud_count']:,} ({audit['fraud_percentage']:.4f}%)"
    )

    if drop_duplicates and audit["duplicate_rows"] > 0:
        df = df.drop_duplicates().reset_index(drop=True)
        print(f"[DataLoader] Removed duplicates -> remaining rows: {len(df):,}")

    # Drop non-predictive identifier columns that could leak labels
    id_cols = [c for c in ["transaction_id", "timestamp", "id", "TransactionID"] if c in df.columns]
    if id_cols:
        print(f"[DataLoader] Dropping identifier columns: {id_cols}")
        df = df.drop(columns=id_cols)

    if split_strategy == "chronological" and "Time" in df.columns:
        df = df.sort_values("Time").reset_index(drop=True)
        n = len(df)
        train_end = int(n * (1.0 - test_size - val_size))
        val_end = int(n * (1.0 - test_size))
        df_train = df.iloc[:train_end]
        df_val = df.iloc[train_end:val_end]
        df_test = df.iloc[val_end:]
        X_train, y_train = df_train.drop(columns=[target_col]), df_train[target_col].astype(int)
        X_val, y_val = df_val.drop(columns=[target_col]), df_val[target_col].astype(int)
        X_test, y_test = df_test.drop(columns=[target_col]), df_test[target_col].astype(int)
    else:
        y = df[target_col].astype(int)
        X = df.drop(columns=[target_col])
        X_temp, X_test, y_temp, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        val_ratio_of_temp = val_size / (1.0 - test_size)
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp, test_size=val_ratio_of_temp, random_state=random_state, stratify=y_temp
        )

    metadata = {
        "data_path": data_path,
        "dataset_type": dataset_type,
        "target_col": target_col,
        "split_strategy": split_strategy,
        "audit": audit,
        "total_samples": int(len(df)),
        "train_samples": int(len(X_train)),
        "val_samples": int(len(X_val)),
        "test_samples": int(len(X_test)),
        "fraud_ratio_total": float(audit["fraud_count"] / audit["total_rows"]),
        "fraud_ratio_train": float(y_train.mean()),
        "fraud_ratio_val": float(y_val.mean()),
        "fraud_ratio_test": float(y_test.mean()),
        "feature_names": list(X_train.columns),
    }

    print(f"[DataLoader] Split complete ({split_strategy}):")
    print(f"  - Train Set:      {len(X_train):,} samples (Fraud: {y_train.sum():,}, {y_train.mean()*100:.3f}%)")
    print(f"  - Validation Set: {len(X_val):,} samples (Fraud: {y_val.sum():,}, {y_val.mean()*100:.3f}%)")
    print(f"  - Test Set:       {len(X_test):,} samples (Fraud: {y_test.sum():,}, {y_test.mean()*100:.3f}%)")

    return X_train, X_val, X_test, y_train, y_val, y_test, metadata
