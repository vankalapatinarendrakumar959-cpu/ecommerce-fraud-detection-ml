# Adaptive E-Commerce Transaction Fraud Detection & Phishing Link Verification

<p align="center">

###  Live Application

**[OPEN LIVE FRAUD DETECTION DASHBOARD](https://ecommerce-fraud-detection-ml.onrender.com)**

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Render-success?style=for-the-badge&logo=render)](https://ecommerce-fraud-detection-ml.onrender.com)
[![Python](https://img.shields.io/badge/Python-3.x-blue?style=for-the-badge&logo=python)](https://www.python.org/)
[![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Scikit--learn-orange?style=for-the-badge)](https://scikit-learn.org/)
[![Deployment](https://img.shields.io/badge/Deployment-Live-brightgreen?style=for-the-badge)](https://ecommerce-fraud-detection-ml.onrender.com)

</p>

##  Project Overview

An end-to-end Machine Learning project that identifies potentially fraudulent payment transactions and suspicious phishing URLs.

The system combines classical ML algorithms, adaptive decision thresholds, and URL classification to detect suspicious activity while reducing false alarms on genuine transactions.

**Key objective:** Improve fraud detection performance while maintaining a controlled False Positive Rate.

##  Key Features

- **Transaction Fraud Detection:** Predicts fraudulent transactions using trained ML models.
- **Three-Model Comparison:** Evaluates Logistic Regression, Random Forest, and HistGradientBoosting.
- **Adaptive Threshold Tuning:** Optimizes fraud detection thresholds using validation data.
- **Phishing URL Detection:** Identifies suspicious payment and checkout links.
- **CSV Batch Verification:** Upload transaction datasets and evaluate multiple records.
- **Live Web Dashboard:** Interactive interface for transaction scoring and URL verification.
- **Model Persistence:** Uses pre-trained `.joblib` models for cloud deployment.

##  Live Application

**Live Dashboard:** https://ecommerce-fraud-detection-ml.onrender.com

The deployed application supports:
- Transaction fraud prediction.
- Fraud probability and risk scoring.
- Phishing URL verification.
- CSV upload and batch analysis.

*Note: The free Render instance may take approximately 50 seconds or more to wake up after inactivity.*

---

##  Project Architecture & Workflow

The project follows a modular Machine Learning pipeline.

```text
          Input Data
              |
      +-------+-------+
      |               |
 Transaction Data   URL Data
      |               |
 Data Preprocessing  URL Feature
      |              Extraction
      |               |
      v               v
 Classical ML      TF-IDF + Lexical
 Models             Features
      |               |
      v               v
 Fraud Prediction  Phishing Prediction
      |               |
 Threshold Tuning    URL Risk Result
      |               |
      +-------+-------+
              |
       Risk Assessment
              |
       Web Dashboard
              |
       Final Prediction
```

### Workflow

1. Load and validate transaction and URL datasets.
2. Preprocess transaction features and extract URL characteristics.
3. Train and evaluate classical ML models.
4. Tune classification thresholds using validation data.
5. Save trained models for future predictions.
6. Deploy the application using Render.
7. Accept new transactions and URLs through the web dashboard.

##  Machine Learning Algorithms

### Transaction Fraud Detection

| Algorithm | Purpose |
|---|---|
| Logistic Regression | Baseline classification |
| Random Forest | Ensemble-based fraud classification |
| HistGradientBoosting | Gradient boosting classification |

**Additional techniques:**
- Stratified 60/20/20 train-validation-test split.
- Class imbalance handling using balanced class weights.
- Validation-based threshold optimization.
- Precision, Recall, F1-score, PR-AUC and False Positive Rate evaluation.

### Phishing URL Detection

Uses a Logistic Regression classifier with:

- TF-IDF character n-gram features.
- 16 lexical URL features.
- URL pattern and structural analysis.
- Probability-based classification.

---

##  Experimental Results

### Transaction Fraud Detection

Evaluation on 56,962 untouched test transactions, including 98 fraud cases.

| Model & Threshold | Recall | Precision | F1-Score | PR-AUC | FPR |
|---|---:|---:|---:|---:|---:|
| Logistic Regression (0.500) | 91.84% | 6.13% | 0.1149 | 0.7193 | 2.425% |
| Logistic Regression (0.840) | 88.78% | 16.73% | 0.2816 | 0.7193 | 0.762% |
| Random Forest (0.500) | 83.67% | 82.83% | 0.8325 | **0.8408** | 0.030% |
| Random Forest (0.060) | 89.80% | 16.39% | 0.2772 | **0.8408** | 0.790% |
| HistGradientBoosting (0.500) | 87.76% | 46.24% | 0.6056 | 0.7342 | 0.176% |
| HistGradientBoosting (0.230) | **90.82%** | 26.33% | 0.4083 | 0.7342 | **0.438%** |

### Phishing URL Detection

| Metric | Result |
|---|---:|
| Unseen URLs evaluated | 16,000 |
| PR-AUC | **0.9619** |
| Recall | 91.01% |
| Precision | 88.18% |

*Results are from the project's offline experimental evaluation, not a guarantee of live production performance.*

---

## Live Application Demonstration

Test the deployed application here:

**[👉 OPEN LIVE APPLICATION](https://ecommerce-fraud-detection-ml.onrender.com)**

### Demonstration 1: Transaction Fraud Detection

1. Open the live dashboard.
2. Enter transaction details or use the available sample data.
3. Run the fraud prediction.
4. Review the predicted class, fraud probability, risk tier, and recommended action.

### Demonstration 2: Phishing URL Verification

1. Enter a payment or checkout URL.
2. Submit it for verification.
3. Review the phishing classification and risk result.

### Demonstration 3: CSV Batch Verification

1. Upload a transaction CSV file.
2. Select the CSV scoring or verification option.
3. Run the analysis.
4. Review individual transaction predictions and risk scores.

*Use synthetic or authorized test data for demonstrations.*

##  Application Screenshots

Add screenshots of your actual deployed application in the repository's `screenshots/` folder.

Suggested screenshots:

| Screenshot | Description |
|---|---|
| `dashboard.png` | Main application dashboard |
| `fraud-detection.png` | Transaction fraud prediction |
| `phishing-detection.png` | Phishing URL verification |
| `csv-upload.png` | CSV upload and batch verification |
| `results.png` | Prediction results and risk scores |

Example Markdown to display them:

```markdown
![Dashboard](screenshots/dashboard.png)

![Fraud Detection](screenshots/fraud-detection.png)

![Phishing Detection](screenshots/phishing-detection.png)

![CSV Verification](screenshots/csv-upload.png)
```

##  Repository Structure

```text
fraud_detection_ml/
│
├── app.py
├── demo.py
├── live_check.py
├── train_and_evaluate.py
├── download_real_kaggle_dataset.py
│
├── models_saved/
│   ├── champion_fraud_detector.joblib
│   └── phishing_url_detector.joblib
│
├── data/
│   ├── sample_new_transactions.csv
│   └── README_DATA.md
│
├── src/
│   ├── data_loader.py
│   ├── models.py
│   ├── preprocessor.py
│   ├── threshold_tuner.py
│   ├── phishing_detector.py
│   ├── evaluation.py
│   └── explainability.py
│
├── reports/
├── tests/
│   └── test_pipeline.py
│
├── fraud_detection_experiment.ipynb
├── requirements.txt
├── Procfile
├── render.yaml
└── README.md
```

## ⚙️ Run Locally

**1. Clone the repository**

```bash
git clone https://github.com/vankalapatinarendrakumar959-cpu/ecommerce-fraud-detection-ml.git
cd ecommerce-fraud-detection-ml
```

**2. Install dependencies**

```bash
pip install -r requirements.txt
```

**3. Start the application**

```bash
python app.py
```

**4. Open the dashboard**

http://127.0.0.1:5000

**5. Run the test suite**

```bash
python -m unittest tests/test_pipeline.py -v
```

##  Cloud Deployment

The project is deployed using **Render** and connected to the GitHub repository.

- Source code: GitHub
- Hosting platform: Render
- Runtime: Python
- Start command: `python app.py`
- Health check: `/health`
- Saved models: `models_saved/`

## Dataset & Project Limitations

- Transaction experiments use the ULB / Kaggle Credit Card Fraud Detection benchmark containing 284,807 transactions and 492 fraud cases.
- The `V1`–`V28` transaction features are PCA-anonymized components, not actual e-commerce order attributes.
- The model's predictions depend on the quality and distribution of its training data.
- The system is an academic demonstration and should not independently authorize or decline real financial transactions.
- Phishing classification indicates model-estimated risk; it does not guarantee that a URL is safe or malicious.
- Live performance may differ from offline experimental results.

## Future Enhancements

- Integrate real-time payment gateway data.
- Add explainable AI using SHAP or similar techniques.
- Develop a transaction monitoring and alert system.
- Improve model performance using larger and more diverse datasets.
- Add user authentication and role-based access.
- Build fraud analytics dashboards and historical reports.
- Explore deployment using scalable cloud infrastructure.

##  Project Information

**Project Title:** Adaptive E-Commerce Transaction Fraud Detection & Phishing Link Verification

**Domain:** Machine Learning | Cybersecurity | Financial Fraud Detection

**Technology Stack:**
- Python
- Scikit-learn
- Pandas & NumPy
- Matplotlib & Seaborn
- TF-IDF
- Flask / Python Web Server
- GitHub
- Render

**Project Type:** Academic / Applied Machine Learning Project

---

<p align="center">

*Built as an applied Machine Learning project focused on safer digital transactions.*

</p>
