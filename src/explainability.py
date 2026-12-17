"""
Feature Importance & Interpretability Module
Extracts classical ML feature importances (with appropriate caveats for PCA features).
"""

import numpy as np
import pandas as pd


def get_feature_importances(model, feature_names, top_n=12):
    """Returns top-N normalized feature importances for tree-based or linear models."""
    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
        method = "Gini Impurity Decrease"
    elif hasattr(model, "coef_"):
        coefs = np.abs(model.coef_[0])
        importances = coefs / np.sum(coefs) if np.sum(coefs) > 0 else coefs
        method = "Normalized Absolute Coefficient"
    else:
        return pd.DataFrame(), "Not Supported"

    df_imp = (
        pd.DataFrame({"Feature": feature_names, "Importance": importances})
        .sort_values(by="Importance", ascending=False)
        .reset_index(drop=True)
    )
    return df_imp.head(top_n), method
