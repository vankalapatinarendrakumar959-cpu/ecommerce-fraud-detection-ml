"""
Unit and Integration Test Suite for the Classical ML Fraud Detection Pipeline.
"""

import os
import sys
import unittest
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data_loader import load_and_split_data
from src.preprocessor import preprocess_datasets
from src.models import get_models
from src.threshold_tuner import optimize_threshold_fpr_constrained
from demo import load_champion, predict_transaction


class TestFraudDetectionPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        cc_path = os.path.join(base_dir, "data", "creditcard.csv")
        fallback_path = os.path.join(base_dir, "data", "sample_new_transactions.csv")
        data_path = cc_path if os.path.exists(cc_path) else fallback_path
        cls.X_train, cls.X_val, cls.X_test, cls.y_train, cls.y_val, cls.y_test, cls.meta = (
            load_and_split_data(data_path=data_path, test_size=0.20, val_size=0.20, random_state=42)
        )
        cls.X_train_proc, cls.X_val_proc, cls.X_test_proc, cls.preproc, cls.features = (
            preprocess_datasets(cls.X_train, cls.X_val, cls.X_test)
        )

    def test_01_stratified_split_proportions(self):
        """Train, validation, and test splits must preserve fraud prevalence."""
        self.assertAlmostEqual(self.y_train.mean(), self.y_val.mean(), delta=0.001)
        self.assertAlmostEqual(self.y_train.mean(), self.y_test.mean(), delta=0.001)

    def test_02_preprocessing_no_nans(self):
        """Preprocessed arrays must have matching dimensions and zero NaNs."""
        self.assertFalse(np.isnan(self.X_train_proc).any())
        self.assertFalse(np.isnan(self.X_val_proc).any())
        self.assertFalse(np.isnan(self.X_test_proc).any())
        self.assertEqual(self.X_train_proc.shape[1], self.X_test_proc.shape[1])

    def test_03_classical_models_probabilities(self):
        """All 3 classical ML models must output probabilities in [0, 1]."""
        sub_X = self.X_train_proc[:3000]
        sub_y = self.y_train[:3000]
        for name, model in get_models(random_state=42).items():
            model.fit(sub_X, sub_y)
            probs = model.predict_proba(sub_X)[:, 1]
            self.assertTrue(np.all((probs >= 0.0) & (probs <= 1.0)), f"{name} invalid probs")

    def test_04_adaptive_threshold_enforces_fpr(self):
        """Threshold tuner must honor the maximum FPR constraint on validation data."""
        y_val_dummy = np.array([0] * 990 + [1] * 10)
        rng = np.random.default_rng(42)
        probs = np.concatenate([rng.uniform(0.0, 0.4, 990), rng.uniform(0.5, 1.0, 10)])
        opt = optimize_threshold_fpr_constrained(y_val_dummy, probs, max_fpr=0.01)
        self.assertLessEqual(opt["val_fpr"], 0.01)
        self.assertGreaterEqual(opt["optimal_threshold"], 0.0)
        self.assertLessEqual(opt["optimal_threshold"], 1.0)

    def test_05_end_to_end_inference(self):
        """Saved champion package must produce complete risk predictions."""
        package = load_champion()
        sample_txn = {col: 0.0 for col in package["raw_feature_cols"]}
        res = predict_transaction(sample_txn, package)
        for key in ["fraud_probability", "optimal_threshold", "is_fraud_predicted", "classification", "risk_tier", "recommended_action"]:
            self.assertIn(key, res)
        self.assertIn(res["is_fraud_predicted"], [0, 1])

    def test_06_dashboard_rendering_and_samples(self):
        """Verify dashboard HTML builder and sample predictions work without errors."""
        import app
        html = app.build_html()
        self.assertIn("Adaptive Transaction Fraud &amp; Phishing Link Verifier", html)
        samples = app.load_sample_transactions()
        self.assertIn("genuine", samples)
        res = app.predict_transaction(samples["fraud_1"], app.ACTIVE_TXN_PKG)
        self.assertEqual(res["is_fraud_predicted"], 1)

    def test_07_phishing_url_detector_live(self):
        """Verify classical ML phishing URL classifier scores legitimate and phishing URLs."""
        from src.phishing_detector import load_phishing_detector, predict_url
        phish_pkg = load_phishing_detector()
        legit = predict_url("https://www.amazon.com/gp/cart/view.html", phish_pkg)
        phish = predict_url("http://paypa1-secure-verify-account.xyz/login.php?cmd=_update", phish_pkg)
        self.assertIn(legit["is_phishing"], [0, 1])
        self.assertEqual(phish["is_phishing"], 1)
        self.assertGreater(phish["phishing_probability"], legit["phishing_probability"])

    def test_08_new_dataset_training_and_batch_scoring(self):
        """Verify live training on a new CSV schema and batch scoring with URL checks."""
        import tempfile
        import pandas as pd
        from src.custom_dataset_service import score_transaction_csv, train_on_new_dataset

        rng = np.random.default_rng(7)
        n = 300
        y = np.array([0] * 260 + [1] * 40)
        df = pd.DataFrame({
            "amount": np.where(y == 1, rng.uniform(500, 2000, n), rng.uniform(10, 150, n)),
            "velocity_24h": np.where(y == 1, rng.integers(3, 8, n), rng.integers(0, 2, n)),
            "account_age_days": np.where(y == 1, rng.integers(1, 5, n), rng.integers(60, 500, n)),
            "payment_url": np.where(
                y == 1,
                "http://secure-verify-login.xyz/cmd=update",
                "https://www.shop-legit.com/checkout",
            ),
            "is_fraud": y,
        })
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = os.path.join(tmpdir, "new_ecommerce.csv")
            df.drop(columns=["payment_url"]).to_csv(csv_path, index=False)
            pkg, df_comp = train_on_new_dataset(csv_path, save_as_active=False)
            self.assertGreater(len(df_comp), 0)

            batch_path = os.path.join(tmpdir, "batch_check.csv")
            df.head(20).to_csv(batch_path, index=False)
            df_out, summary = score_transaction_csv(batch_path, pkg)
            self.assertEqual(summary["total_checked"], 20)
            self.assertIn("ml_prediction", df_out.columns)
            self.assertIn("url_verdict", df_out.columns)


if __name__ == "__main__":
    unittest.main()
