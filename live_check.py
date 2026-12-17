"""
Live Verification CLI Tool
Allows checking:
1. Phishing links / URLs (--url)
2. Adding & training on a new CSV dataset (--train-dataset)
3. Batch-checking a new CSV of transactions (--score-csv)
4. Combined transaction + phishing link verification demo (default)
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from demo import load_champion, predict_transaction
from src.custom_dataset_service import score_transaction_csv, train_on_new_dataset
from src.phishing_detector import load_phishing_detector, predict_url


def print_url_result(res):
    print("\n" + "=" * 68)
    print("  PHISHING LINK VERIFICATION (CLASSICAL ML)")
    print("=" * 68)
    print(f"  URL Analyzed        : {res['url']}")
    print(f"  ML Model            : {res['model_name']}")
    print(f"  Verdict             : {res['classification']}")
    print(f"  Phishing Risk Score : {res['phishing_probability'] * 100:.2f}% (Cutoff: {res['threshold'] * 100:.1f}%)")
    print("  Detected Signals:")
    for sig in res["risk_signals"]:
        print(f"    - {sig}")
    print("=" * 68)


def main():
    parser = argparse.ArgumentParser(description="Live Fraud Transaction & Phishing Link Verifier")
    parser.add_argument("--url", type=str, help="Verify whether a URL / payment link is legitimate or phishing")
    parser.add_argument("--train-dataset", type=str, help="Path to a new labelled CSV dataset to train classical ML models on")
    parser.add_argument("--target-col", type=str, default=None, help="Target column name for --train-dataset (auto-detected if omitted)")
    parser.add_argument("--score-csv", type=str, help="Path to a CSV of transactions to verify as genuine or fraudulent")
    parser.add_argument("--url-col", type=str, default=None, help="Optional URL column in --score-csv for phishing checks")
    parser.add_argument("--out-csv", type=str, default=None, help="Optional path to save scored predictions CSV")
    args = parser.parse_args()

    if args.train_dataset:
        print(f"\n[LiveCheck] Training classical ML models on new dataset: {args.train_dataset}")
        pkg, df_comp = train_on_new_dataset(args.train_dataset, target_col=args.target_col, save_as_active=True)
        print("\n>>> NEW DATASET TEST SET COMPARISON:")
        print(df_comp.to_string())
        print(f"\n[LiveCheck] Active model updated to {pkg['model_name']} (Threshold={pkg['optimal_threshold']:.4f})")

    if args.score_csv:
        pkg = load_champion()
        print(f"\n[LiveCheck] Checking transactions in: {args.score_csv}")
        df_out, summary = score_transaction_csv(args.score_csv, pkg, url_column=args.url_col)
        print(f"  Total Checked   : {summary['total_checked']:,}")
        print(f"  Genuine         : {summary['genuine_count']:,}")
        print(f"  Flagged Fraud   : {summary['flagged_fraud_count']:,}")
        if "ground_truth_metrics" in summary:
            gm = summary["ground_truth_metrics"]
            print(f"  Ground-Truth Check -> Recall: {gm['Recall']*100:.2f}% | Precision: {gm['Precision']*100:.2f}% | FPR: {gm['False Positive Rate (FPR)']*100:.3f}%")
        if args.out_csv:
            df_out.to_csv(args.out_csv, index=False)
            print(f"  Saved predictions to: {args.out_csv}")
        else:
            cols_show = [c for c in ["ml_prediction", "ml_fraud_probability", "url_verdict", "url_phishing_probability", "combined_verdict"] if c in df_out.columns]
            print("\n>>> Sample Scored Rows (Top 10):")
            print(df_out[cols_show].head(10).to_string())

    if args.url:
        phish_pkg = load_phishing_detector()
        res = predict_url(args.url, phish_pkg)
        print_url_result(res)

    if not any([args.train_dataset, args.score_csv, args.url]):
        phish_pkg = load_phishing_detector()
        for sample_url in [
            "https://www.amazon.com/gp/cart/view.html",
            "http://paypa1-secure-verify-account.xyz/login.php?cmd=_update&id=8821",
            "https://github.com/scikit-learn/scikit-learn",
            "http://192.168.1.45/apple-id-verification/signin.html",
        ]:
            print_url_result(predict_url(sample_url, phish_pkg))


if __name__ == "__main__":
    main()
