# Electric Load Forecasting

[English](README.md) | [简体中文](README.zh-CN.md)

## 1. Overview

This project implements an end-to-end modeling workflow for hourly electric load forecasting based on historical load data. An XGBoost regressor is employed, with input features covering temporal attributes, recent-window load features, and the load observed at the same time on the previous day. The workflow consists of two stages, model training and load prediction, which are implemented in `src/train.py` and `src/predict.py` respectively.

## 2. Project Structure

| Path | Description |
| --- | --- |
| `src/train.py` | Training entry point, responsible for data analysis, feature engineering, model training, evaluation, and persistence |
| `src/predict.py` | Prediction entry point, responsible for constructing prediction features, loading the model, performing prediction, and producing evaluation results |
| `utils/common.py` | Utility functions for data loading, time formatting, sorting, deduplication, and error metrics |
| `utils/log.py` | Logging wrapper |
| `data/` | Directory for input data and generated figures |
| `model/` | Directory for persisted model files |
| `log/` | Directory for runtime logs |
| `util/` | Reserved directory; the active utility logic resides in `utils/` |

## 3. Environment and Dependencies

### 3.1 Runtime

- Python 3.8 or later.
- The development and validation environment used for this project is Python 3.13.9.

### 3.2 Third-Party Dependencies

The following third-party packages are required:

- `pandas`
- `numpy`
- `matplotlib`
- `scikit-learn`
- `xgboost`
- `joblib`

They can be installed with:

```bash
pip install pandas numpy matplotlib scikit-learn xgboost joblib
```

The major versions used in the validated environment are `xgboost 3.4.1`, `scikit-learn 1.7.2`, and `matplotlib 3.10.6`. Since the model file is serialized with `joblib` and is sensitive to the `xgboost` version, it is recommended to pin dependency versions in real deployments, for example by recording the environment with `pip freeze > requirements.txt`. This avoids compatibility issues when loading the model across different versions.

## 4. Data Preparation

Place the training data in `data/train.csv` and the prediction data in `data/test.csv`. Both files must contain the following two columns:

| Column | Meaning | Requirement |
| --- | --- | --- |
| `time` | Timestamp corresponding to the load | Must be parsable as a datetime by `pandas` |
| `power_load` | Electric load at that timestamp | Must be numeric |

After loading, the program normalizes timestamps to the `YYYY-MM-DD HH:MM:SS` format, sorts records in ascending chronological order, and removes duplicates. The input data should have continuous timestamps and no missing load values, so that no null samples are produced during feature construction.

## 5. Usage

### 5.1 Prerequisites

The scripts use resource paths relative to the current working directory, such as `../data`, `../model`, and `../log`. Meanwhile, utility modules are imported from the `utils` package located in the project root. Therefore, the following two conditions must be satisfied at runtime:

1. The current working directory is `src`;
2. The project root is added to the Python module search path `PYTHONPATH`.

### 5.2 Windows PowerShell

From the project root, execute:

```powershell
Set-Location D:\PythonDevelop\ElectricDemandForecasting
$env:PYTHONPATH = (Get-Location).Path
Set-Location src
python train.py
python predict.py
```

Here, `python train.py` retrains the model, and `python predict.py` performs prediction with an existing model. On first use, the training workflow should be executed before prediction.

### 5.3 macOS / Linux

From the project root, execute:

```bash
cd /path/to/ElectricDemandForecasting
export PYTHONPATH="$PWD:$PYTHONPATH"
cd src
python train.py
python predict.py
```

### 5.4 Integrated Development Environment

When running from an IDE, configure the working directory as `src` and add the project root to the interpreter's module search path. Then run `src/train.py` and `src/predict.py` separately.

## 6. Workflow

### 6.1 Training Workflow

When `src/train.py` is executed, the program performs the following steps in sequence:

1. Read `data/train.csv` and apply time formatting, sorting, and deduplication;
2. Analyze the load distribution, hourly trend, monthly trend, and the difference between weekdays and weekends, and generate an analysis figure;
3. Perform feature engineering to extract one-hot encoded hour and month features, lagged load features from recent time windows, and the load at the same time on the previous day; samples containing null values are removed;
4. Split the samples chronologically into a training set and a test set, with the earlier portion used for training and the later portion used for testing by default;
5. Instantiate and train an `XGBRegressor`, and report the mean squared error and mean absolute error on both the training and test sets;
6. Save the trained model to `model/xgb.pkl`. This operation overwrites any existing model file.

### 6.2 Prediction Workflow

When `src/predict.py` is executed, the program performs the following steps in sequence:

1. Read `data/test.csv` and apply the same preprocessing as in the training stage;
2. Load the model from `model/xgb.pkl`;
3. Construct features for each target timestamp one by one, using only historical loads prior to that timestamp so that future information is not introduced;
4. Invoke the model to produce predictions, compute the mean absolute error, and generate a comparison plot of the actual and predicted loads.

## 7. Output Artifacts

| Artifact | Stage | Description |
| --- | --- | --- |
| `data/fig/负荷分析图.png` | Training | Figure of load distribution and temporal trends |
| `model/xgb.pkl` | Training | Serialized model file |
| `log/train_*.log` | Training | Training logs, with generation time included in the file name |
| `log/predict_*.log` | Prediction | Prediction logs, with generation time included in the file name |
| `data/fig/预测效果.png` | Prediction | Comparison plot of actual and predicted loads |

The log and figure directories are created automatically at runtime. Each execution generates a new log file with a timestamp, which facilitates distinguishing between different runs.

## 8. Notes

1. The training workflow overwrites the existing model file under `model/`. If historical models need to be retained, back them up before retraining.
2. The model file is dependent on dependency versions. If a model loading failure occurs after migrating to another environment, retraining should be performed in the new environment.
3. The prediction workflow requires an existing model file. On first use, or when the model file is missing, the training workflow should be executed first.
4. The training stage splits the dataset chronologically. The evaluation metrics reflect the ability to forecast future periods and should not be directly compared with metrics obtained from a random split.
5. The `utils/` directory contains the active utility package, while `util/` is reserved. The two should not be used interchangeably.
