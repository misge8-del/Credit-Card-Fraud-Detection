# Real-Time Credit Card Fraud Detection Using Machine Learning

**An imbalanced-learning project comparing Logistic Regression, a Deep Neural Network, and Random Forest for credit card fraud classification.**

---
## Table of Contents

- [Project Overview](#project-overview)
- [Problem Statement](#problem-statement)
- [Project Objectives](#project-objectives)
- [Target Users](#target-users)
- [Dataset Description](#dataset-description)
- [Exploratory Data Analysis](#exploratory-data-analysis)
- [Methodology](#methodology)
  - [Data Preprocessing](#data-preprocessing)
  - [Train-Test Split](#train-test-split)
  - [Handling Class Imbalance](#handling-class-imbalance)
- [Machine Learning Models](#machine-learning-models)
  - [Logistic Regression Baseline](#logistic-regression-baseline)
  - [Neural Network with SMOTE](#neural-network-with-smote)
  - [Random Forest with SMOTE](#random-forest-with-smote)
- [Model Evaluation](#model-evaluation)
- [Prediction Pipeline and Test Cases](#prediction-pipeline-and-test-cases)
- [Results and Discussion](#results-and-discussion)
- [Limitations](#limitations)
- [Future Improvements](#future-improvements)
- [Technologies Used](#technologies-used)
- [Repository Structure](#repository-structure)
- [Installation and Usage](#installation-and-usage)
- [Dataset Citation](#dataset-citation)
- [Author](#author)

---

## Project Overview

Credit card fraud is a significant challenge for banks, payment processors, merchants, and cardholders. Fraudulent transactions are rare compared with legitimate transactions, making automated detection difficult. A model can achieve high overall accuracy while still failing to identify a meaningful proportion of fraudulent transactions.

This project develops a supervised binary classification workflow to distinguish fraudulent transactions from legitimate ones using the ULB Credit Card Fraud Detection dataset. Three models are implemented and evaluated:

1. Logistic Regression as a baseline model.
2. A feedforward Neural Network trained with SMOTE-resampled data.
3. A Random Forest classifier trained with SMOTE-resampled data.

The notebook compares the models using fraud-class precision, recall, F1-score, and ROC-AUC. It also includes visual evaluation and a helper function that returns fraud probability estimates for transaction records.

> **Implementation scope:** The current notebook is an offline machine-learning experiment. It does not yet deploy a live authorization API or demonstrate production millisecond latency. Real-time scoring is the intended application context and a future development objective.

## Problem Statement

Traditional rule-based fraud detection systems can struggle to adapt to changing fraud patterns and may generate excessive false alerts. The central problem addressed in this project is identifying fraudulent transactions within a large volume of legitimate transactions under severe class imbalance.

In the dataset used here, only 492 of 284,807 transactions are labelled as fraudulent (approximately 0.173%). This makes accuracy alone an inadequate measure of model quality. The project therefore emphasizes the model's ability to identify the minority fraud class while considering false-positive alerts.

## Project Objectives

- Build supervised binary classifiers to distinguish fraudulent and legitimate transactions.
- Establish Logistic Regression as a baseline and compare it with neural-network and ensemble approaches.
- Investigate SMOTE as a method for addressing severe class imbalance in the training data.
- Evaluate models using fraud-class precision, recall, F1-score, confusion matrices, and ROC-AUC.
- Compare the trade-off between detecting more fraudulent transactions and generating false-positive alerts.
- Implement a transaction-scoring helper function that returns model probability estimates.

The original project proposal also identifies cost-sensitive learning, threshold calibration, and low-latency deployment as desired system capabilities. These are not implemented in the current notebook and are listed under [Future Improvements](#future-improvements).

## Target Users

The proposed system is relevant to:

- **Fraud analysts and risk teams:** Review transaction alerts and investigate suspected cases.
- **Data science and machine-learning teams:** Develop, evaluate, and monitor fraud-detection models.
- **Banks and payment providers:** Explore automated transaction-risk scoring.
- **Cardholders and merchants:** Who are affected by undetected fraud and unnecessary transaction declines.

## Dataset Description

The project uses the **ULB Credit Card Fraud Detection** dataset, published on Kaggle.

| Dataset property        |          Description |
| ----------------------- | -------------------: |
| Total transactions      |              284,807 |
| Legitimate transactions |              284,315 |
| Fraudulent transactions |                  492 |
| Total columns           |                   31 |
| Input features          |                   30 |
| Target column           |              `Class` |
| Fraud prevalence        | Approximately 0.173% |

The dataset contains transactions made by European cardholders over two days in September 2013.

### Features

- `V1`–`V28`: Anonymized features obtained through Principal Component Analysis (PCA).
- `Time`: Seconds elapsed between each transaction and the first transaction in the dataset.
- `Amount`: Transaction amount.
- `Class`: Target label, where `0` represents a legitimate transaction and `1` represents a fraudulent transaction.

The target column is excluded from the model input features.

## Exploratory Data Analysis

The notebook examines the target-class distribution and creates a class-distribution visualization. The observed distribution confirms that legitimate transactions substantially outnumber fraudulent transactions.

This imbalance has important implications:

- A model that predicts every transaction as legitimate could still achieve very high accuracy.
- Fraud-class recall is important because it measures the proportion of actual fraud cases detected.
- Fraud-class precision is important because it measures how many transactions flagged as fraud are actually fraudulent.
- ROC-AUC provides a threshold-independent view of the model's ability to rank positive cases above negative cases.

The notebook saves the class distribution chart as `class_imbalance_plot.png`.

## Methodology

The implemented workflow consists of dataset loading, feature scaling, stratified splitting, SMOTE resampling, model training, evaluation, and transaction-probability prediction.

### Data Preprocessing

The notebook standardizes the `Amount` and `Time` columns using `StandardScaler`. The transformed columns are named `scaled_amount` and `scaled_time`, and the original `Amount` and `Time` columns are removed from the model feature matrix.

The 28 PCA-transformed features (`V1`–`V28`) are retained. The resulting model input contains 30 features.

### Train-Test Split

The dataset is split using a stratified 80:20 train-test split with `random_state=42`.

| Partition    | Number of records |
| ------------ | ----------------: |
| Training set |           227,845 |
| Test set     |            56,962 |
| **Total**    |       **284,807** |

Stratification preserves the class proportions across the two partitions. The held-out test set contains 98 fraudulent transactions.

### Handling Class Imbalance

The notebook applies **Synthetic Minority Over-sampling Technique (SMOTE)** to the training partition. SMOTE generates synthetic minority-class examples to increase the representation of fraudulent transactions during model training.

After resampling, the training data contains:

| Class          | Resampled training records |
| -------------- | -------------------------: |
| Legitimate (0) |                    227,451 |
| Fraud (1)      |                    227,451 |
| **Total**      |                **454,902** |

SMOTE is applied to the training partition rather than the test partition. The test set retains the original class distribution for evaluation.

## Machine Learning Models

Three supervised classification models are implemented.

### Logistic Regression Baseline

Logistic Regression is trained on the original, imbalanced training data and serves as the baseline for comparison.

Notebook configuration:

- `max_iter=1000`
- `random_state=42`

The model provides a reference point for assessing the impact of SMOTE-based training and more complex classifiers.

### Neural Network with SMOTE

A feedforward neural network is implemented using TensorFlow/Keras. Its architecture is:

| Layer         | Configuration   |
| ------------- | --------------- |
| Input         | 30 features     |
| Dense layer 1 | 64 units, ReLU  |
| Dropout       | 0.3             |
| Dense layer 2 | 32 units, ReLU  |
| Dropout       | 0.3             |
| Output        | 1 unit, Sigmoid |

Training configuration:

- Optimizer: Adam
- Loss function: Binary cross-entropy
- Epochs: 10
- Batch size: 64
- Training data: SMOTE-resampled training set

The sigmoid output produces a score between 0 and 1 that is treated as the model's estimated fraud probability.

### Random Forest with SMOTE

A Random Forest classifier is trained using the SMOTE-resampled training data.

Notebook configuration:

- `n_estimators=100`
- `max_depth=12`
- `random_state=42`
- `n_jobs=-1`

The model combines predictions from multiple decision trees and supports probability estimates through `predict_proba`.

## Model Evaluation

The models are evaluated on the held-out test set. The notebook reports precision, recall, F1-score for each class, and ROC-AUC.

### Performance Comparison

The following values are taken from the saved classification reports and evaluation outputs in the notebook. Values are rounded to two decimal places except ROC-AUC.

| Model                  | Fraud Precision | Fraud Recall | Fraud F1-score |    ROC-AUC |
| ---------------------- | --------------: | -----------: | -------------: | ---------: |
| Logistic Regression    |            0.83 |         0.64 |           0.72 |     0.9573 |
| Neural Network + SMOTE |            0.64 |         0.84 |           0.72 |     0.9687 |
| Random Forest + SMOTE  |            0.53 |         0.85 |           0.65 | **0.9807** |

### Evaluation Visualizations

The notebook generates the following visualizations:

- **Class distribution:** Illustrates the imbalance between legitimate and fraudulent transactions.
- **Confusion matrix:** Summarizes correct and incorrect classifications for the neural network.
- **Training accuracy:** Plots training and validation accuracy over the 10 epochs.
- **Training loss:** Plots training and validation loss over the 10 epochs.
- **ROC curve comparison:** Compares the discrimination performance of the three models across classification thresholds.

The notebook saves the class-distribution, confusion-matrix, training-accuracy, and training-loss figures as PNG files. The ROC comparison is displayed in the notebook.

## Prediction Pipeline and Test Cases

The notebook defines a `predict_transaction()` helper function. It accepts a transaction record containing `Time`, `Amount`, and the 28 PCA features, preprocesses the record, and returns probability estimates from all three trained models.

Three example scenarios are evaluated:

| Test scenario                      | Logistic Regression | Neural Network + SMOTE | Random Forest + SMOTE |
| ---------------------------------- | ------------------: | ---------------------: | --------------------: |
| Standard transaction example       |               0.01% |                  0.00% |                 0.56% |
| Fraud transaction example          |              69.70% |                100.00% |                99.98% |
| High-amount edge case ($1,000,000) |               0.05% |                  0.00% |                 3.52% |

These are outputs from the notebook's constructed examples, not a production-system validation or a guarantee that high-value transactions are legitimate. A transaction's amount alone is not sufficient to determine whether it is fraudulent.

## Results and Discussion

The saved notebook results show different strengths across the three models.

- **Logistic Regression** obtains the highest fraud precision (0.83), meaning that a larger proportion of the transactions it flags are actually fraudulent. Its fraud recall is 0.64.
- **Neural Network + SMOTE** increases fraud recall to 0.84, while fraud precision is 0.64. Its ROC-AUC is 0.9687.
- **Random Forest + SMOTE** obtains the highest ROC-AUC (0.9807) and fraud recall (0.85), but its fraud precision is lower at 0.53.

The Random Forest model therefore achieves the strongest ROC-AUC and recall in this experiment, but it also produces more false-positive alerts at the default classification threshold. The Logistic Regression baseline has higher precision, but misses a larger share of fraudulent transactions.

There is no single metric that captures every operational requirement. In a real payment environment, the preferred model and decision threshold would depend on the relative costs of missed fraud, unnecessary declines, and manual investigations.

## Limitations

The current notebook is an experimental implementation and has limitations that should be considered when interpreting its results:

1. **Preprocessing leakage risk:** `StandardScaler` is fitted on the full dataset before the train-test split. For a leakage-safe evaluation, the split should occur first and scalers should be fitted only on training data.
2. **Neural-network validation:** The test set is passed as `validation_data` during neural-network training. A separate validation set should be created, leaving the test set untouched until final evaluation.
3. **Scaler reuse in prediction:** The same scaler object is fitted first on `Amount` and then on `Time`. The prediction helper consequently does not reproduce the original feature-scaling process correctly. Separate fitted scalers should be used for the two columns.
4. **Threshold selection:** The classifiers use their default decision behavior (0.5 for the neural network's explicit probability cutoff). A dedicated validation procedure for selecting a business-appropriate threshold has not been implemented.
5. **Probability calibration:** ROC-AUC measures ranking/discrimination, not whether predicted probabilities are calibrated. Calibration should be assessed separately before treating scores as reliable risk probabilities.
6. **No production deployment:** The notebook does not implement a live API, authorization-engine integration, streaming feedback loop, or millisecond-latency benchmark.
7. **Dataset scope:** The dataset represents transactions collected over a limited historical period. Performance on this dataset does not establish performance on current or future transaction patterns.

The reported metrics are therefore the notebook's experimental results and should be interpreted with these limitations in mind.

## Future Improvements

The project proposal identifies several extensions for a more robust fraud-detection system:

- **Leakage-safe preprocessing:** Fit separate transformations on training data and reuse them consistently for validation, test, and inference data.
- **Separate validation set:** Use a stratified train-validation-test split and reserve the test set for final evaluation.
- **Cost-sensitive learning:** Investigate class weights and model-specific imbalance parameters as alternatives or complements to resampling.
- **Gradient boosting:** Implement and compare XGBoost and LightGBM against the current models.
- **Threshold calibration:** Tune the classification threshold on validation data using fraud-focused metrics or a business cost function.
- **Precision-recall analysis:** Add PR-AUC and precision-recall curves, which are particularly informative for highly imbalanced classification.
- **Probability calibration:** Evaluate calibration before interpreting output scores as reliable probabilities.
- **Explainability:** Use feature importance and SHAP-based explanations to help analysts understand model predictions.
- **Real-time deployment:** Package the preprocessing and model into a low-latency API for transaction scoring.
- **Feedback and monitoring:** Record analyst decisions and monitor model performance to support periodic retraining and recalibration.

## Technologies Used

- **Python** — Core programming language
- **Pandas** — Data loading and manipulation
- **NumPy** — Numerical operations
- **Matplotlib** — Visualization
- **Seaborn** — Statistical visualization
- **Scikit-learn** — Preprocessing, Logistic Regression, Random Forest, data splitting, and evaluation
- **Imbalanced-learn** — SMOTE oversampling
- **TensorFlow / Keras** — Neural-network implementation
- **Jupyter Notebook / Google Colab** — Interactive development environment
- **Kaggle** — Dataset source

## Repository Structure

The following is a suggested repository layout for publishing the project:

```text
Credit-Card-Fraud-Detection/
│
├── README.md
├── notebooks/
│   └── Credit_Card_Fraud_Detection.ipynb
│
├── images/
│   ├── class_imbalance_plot.png
│   ├── confusion_matrix.png
│   ├── training_accuracy.png
│   └── training_loss.png
│
├── requirements.txt
└── .gitignore
```

The notebook currently saves the four listed PNG figures when the relevant cells are executed. Place the generated files in the `images/` directory and update image references here if you add them to the README.

## Installation and Usage

### 1. Clone the repository

```bash
git clone https://github.com/YOUR-USERNAME/Credit-Card-Fraud-Detection.git
cd Credit-Card-Fraud-Detection
```

Replace `YOUR-USERNAME` with the GitHub account or organization that hosts the repository.

### 2. Install dependencies

Create a `requirements.txt` file with the following packages:

```text
numpy
pandas
matplotlib
seaborn
scikit-learn
imbalanced-learn
tensorflow
kaggle
```

Install them with:

```bash
pip install -r requirements.txt
```

### 3. Download the dataset

Download `creditcard.csv` from the [Kaggle dataset page](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud).

The notebook was developed in Google Colab and uses the Kaggle CLI to download and extract the dataset. If using Kaggle API credentials, configure them privately in the runtime. **Never commit `kaggle.json`, API tokens, or other credentials to GitHub.**

### 4. Run the notebook

Open `notebooks/Credit_Card_Fraud_Detection.ipynb` in Jupyter Notebook or Google Colab and execute the cells in order.

The notebook performs data loading, preprocessing, stratified splitting, SMOTE resampling, model training, evaluation, visualization, and example transaction scoring.

## Dataset Citation

The project uses the ULB Credit Card Fraud Detection dataset:

- **Dataset:** [Credit Card Fraud Detection — Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
- **Original research context:** European cardholder transactions collected over two days in September 2013.
- **Dataset license shown on Kaggle:** DbCL-1.0. Review the dataset's terms before redistributing the data.

The dataset is not included in this repository. Users should obtain it from its original source.

## Author

**Project:** Real-Time Credit Card Fraud Detection Using Machine Learning

**Maintainer:** Misgina Gebregergs **

Contributions, suggestions, and feedback are welcome.

