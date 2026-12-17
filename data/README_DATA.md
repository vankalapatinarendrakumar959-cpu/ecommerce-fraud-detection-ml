# Dataset Documentation

## Primary Dataset: Kaggle Credit Card Fraud Detection (`creditcard.csv`)
- **Records:** 284,807 historical European cardholder transactions (492 fraudulent, ~0.173%).
- **Features:** `Time`, `Amount`, and 28 PCA-anonymized features (`V1`–`V28`). Target column: `Class` (`0` = Genuine, `1` = Fraud).
- **Note for Report:** Because features `V1`–`V28` are PCA-transformed for confidentiality and this is a card-payment dataset rather than an e-commerce storefront order table, any feature-importance findings apply to those anonymized components rather than named shopping-cart attributes.

## Re-downloading the Dataset
Run from the `fraud_detection_ml` directory:
```powershell
python download_real_kaggle_dataset.py
```
