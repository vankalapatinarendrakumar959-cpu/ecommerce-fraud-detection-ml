"""
Classical Machine Learning Models Module
Compares three classical ML algorithms:
1. Logistic Regression (Baseline)
2. Random Forest (Primary Candidate)
3. HistGradientBoosting (Challenger)

Supports both unweighted (naive baseline) and class-weighted configurations
to empirically verify the impact of imbalance handling.
"""

import time
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression


def get_models(random_state=42, class_weight="balanced"):
    """Returns a dictionary of the three classical ML classifiers."""
    return {
        "Logistic Regression": LogisticRegression(
            class_weight=class_weight,
            max_iter=1000,
            solver="lbfgs",
            C=1.0,
            random_state=random_state,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=150,
            max_depth=14,
            min_samples_split=5,
            min_samples_leaf=2,
            class_weight=class_weight,
            n_jobs=-1,
            random_state=random_state,
        ),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            max_iter=150,
            learning_rate=0.08,
            max_depth=8,
            class_weight=class_weight,
            random_state=random_state,
        ),
    }


def train_models(models, X_train, y_train):
    """Trains each classical ML model on the preprocessed training set."""
    trained_models = {}
    training_times = {}

    for name, model in models.items():
        print(f"[Model Training] Training {name}...")
        t0 = time.time()
        model.fit(X_train, y_train)
        elapsed = time.time() - t0
        trained_models[name] = model
        training_times[name] = elapsed
        print(f"[Model Training] {name} finished in {elapsed:.2f}s.")

    return trained_models, training_times
