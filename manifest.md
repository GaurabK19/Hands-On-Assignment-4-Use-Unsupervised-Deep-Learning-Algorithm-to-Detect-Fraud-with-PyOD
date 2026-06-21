# Manifest

## Project

Fraud Detection with a Deep Learning AutoEncoder Unsupervised anomaly detection on anonymized credit-card transactions using the PyOD AutoEncoder.

## Repository Contents

| File | Description |
|------|-------------|
| `fraud_detection_autoencoder.py` | Main Python source code. Loads the data, preprocesses it, builds and trains the PyOD AutoEncoder, and evaluates the results. |
| `requirements.txt` | Dependency list used to reproduce the Python environment. |
| `manifest.md` | This file. Describes the project, its contents, and how to run it. |
| `creditcard.csv` | Input dataset (not committed, downloaded separately from Kaggle). |

## Dataset

Anonymized credit-card transactions from Kaggle:
https://www.kaggle.com/datasets/whenamancodes/fraud-detection


## Dependencies

| Package | Minimum Version | Purpose |
|---------|-----------------|---------|
| pyod | 2.0.0 | Outlier-detection library that provides the AutoEncoder |
| torch | 2.0.0 | Deep-learning backend used by PyOD's AutoEncoder |
| numpy | 1.24.0 | Numerical arrays |
| pandas | 2.0.0 | Reading and handling the CSV dataset |
| scikit-learn | 1.3.0 | Scaling, train/test split, evaluation metrics |
| matplotlib | 3.7.0 | Plotting the reconstruction-error distribution |

Tested with Python 3.10 to 3.12.

## Setup

```
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Download `creditcard.csv` from the Kaggle link above and place it in the project
folder.

## How to Run

```
python fraud_detection_autoencoder.py --data creditcard.csv
```

## Output

The program prints each stage of the pipeline to the console: loading and
summarizing the data, preprocessing, building and training the AutoEncoder,
evaluating on a held-out test set with ROC-AUC, average precision, a
classification report and a confusion matrix, and finally the ten most anomalous
transactions ranked by reconstruction error.