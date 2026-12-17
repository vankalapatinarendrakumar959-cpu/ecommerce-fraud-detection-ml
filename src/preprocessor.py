"""
Feature Preprocessing Pipeline Module
Fits imputation, scaling, and encoding strictly on X_train to prevent data leakage.
"""

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler, StandardScaler


def build_preprocessor(X_train):
    """Builds a scikit-learn ColumnTransformer tailored to numeric and categorical columns."""
    numeric_cols = []
    categorical_cols = []

    for col in X_train.columns:
        if X_train[col].dtype.name in ["object", "category", "string"]:
            categorical_cols.append(col)
        else:
            numeric_cols.append(col)

    amount_cols = [c for c in numeric_cols if "amount" in c.lower() or "time" in c.lower()]
    other_numeric = [c for c in numeric_cols if c not in amount_cols]

    transformers = []
    if amount_cols:
        transformers.append((
            "robust_scaler",
            Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", RobustScaler())]),
            amount_cols,
        ))
    if other_numeric:
        transformers.append((
            "std_scaler",
            Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]),
            other_numeric,
        ))
    if categorical_cols:
        transformers.append((
            "cat_encoder",
            Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]),
            categorical_cols,
        ))

    preprocessor = ColumnTransformer(transformers=transformers, remainder="drop")
    return preprocessor, numeric_cols, categorical_cols


def preprocess_datasets(X_train, X_val, X_test):
    """Fits the preprocessor strictly on X_train and transforms Train, Val, and Test."""
    preprocessor, _, _ = build_preprocessor(X_train)

    print("[Preprocessor] Fitting ColumnTransformer strictly on Training set...")
    X_train_proc = preprocessor.fit_transform(X_train)
    X_val_proc = preprocessor.transform(X_val)
    X_test_proc = preprocessor.transform(X_test)

    feature_names = []
    for _, trans, cols in preprocessor.transformers_:
        if hasattr(trans, "get_feature_names_out"):
            feature_names.extend(list(trans.get_feature_names_out(cols)))
        else:
            feature_names.extend(list(cols))

    print(f"[Preprocessor] Preprocessed dimension: {X_train_proc.shape[1]} features.")
    return X_train_proc, X_val_proc, X_test_proc, preprocessor, feature_names
