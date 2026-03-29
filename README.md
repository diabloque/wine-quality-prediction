# Wine Quality Prediction

A machine learning project that uses physicochemical properties of red wine to predict quality scores, turning raw data into interpretable signals about what makes a high-quality wine.

## Overview

- **Dataset:** `winequality-red.csv` — 11 physicochemical features (acidity, pH, alcohol, sulphates, etc.) with quality scores from 0–10
- **Approach:** Feature analysis, regression, and classification
- **Goal:** Identify which features contribute most to high wine quality

## Project Structure

```
wine-quality-prediction/
├── winequality-red.csv  # Main data file
├── wine .ipynb          # Notebook with full analysis
├── demo.py              # Quick script to run predictions
├── run_demo.ps1         # PowerShell shortcut for Windows
├── requirements.txt     # Python packages to install
└── README.md            # Project guide
```

## Getting Started

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the quick demo
```bash
python demo.py
```

Optional:

```bash
# Save model artifacts after training
python demo.py --save-artifacts

# Reuse saved model + scaler
python demo.py --load-artifacts
```

Windows PowerShell shortcut:

```powershell
.\run_demo.ps1
.\run_demo.ps1 -SaveArtifacts
.\run_demo.ps1 -LoadArtifacts
```

### 3. Run the notebook
```bash
jupyter notebook "wine .ipynb"
```

## What the notebook covers

1. **Exploratory Data Analysis (EDA)** — distributions, correlations, outliers
2. **Feature importance** — which physicochemical properties matter most
3. **Regression model** — predict continuous quality score
4. **Classification model** — classify wine as low / medium / high quality
5. **Evaluation** — accuracy, RMSE, feature importance charts

## Tech Stack

- Python
- pandas / numpy
- scikit-learn
- matplotlib / seaborn
