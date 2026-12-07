# 🏠 House Prices – Advanced Regression Techniques

![Python](https://img.shields.io/badge/Python-3.8+-blue?logo=python)
![Pandas](https://img.shields.io/badge/Pandas-Data%20Analysis-150458?logo=pandas)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-Machine%20Learning-orange?logo=scikitlearn)
![XGBoost](https://img.shields.io/badge/XGBoost-Regression-red)
![Kaggle](https://img.shields.io/badge/Kaggle-Competition-20BEFF?logo=kaggle)
![Status](https://img.shields.io/badge/Project-Completed-success)

## 📌 Project Overview

**House Prices – Advanced Regression Techniques** is a Machine Learning project based on the Kaggle House Prices competition.

The objective is to predict the final sale price of residential properties in Ames, Iowa, using different property-related features such as:

- Overall material and finishing quality.
- Living area and basement size.
- Number of bedrooms and bathrooms.
- Garage size and capacity.
- Construction and remodeling year.
- Neighborhood and property condition.

This project follows an end-to-end Machine Learning workflow, including data collection, exploratory data analysis, preprocessing, feature engineering, model building, evaluation, model comparison, and prediction generation.

Multiple regression algorithms are implemented and compared to identify a model that produces more accurate house-price predictions.

## 🎯 Project Objectives

- Understand and analyze residential property data.
- Perform Exploratory Data Analysis (EDA).
- Identify missing values and important features.
- Perform data preprocessing and feature engineering.
- Build regression models for price prediction.
- Compare different Machine Learning algorithms.
- Evaluate models using cross-validation.
- Improve prediction performance using advanced models.
- Generate prediction files for Kaggle submission.

## 🏡 Problem Statement

House prices depend on several factors, including property size, location, construction quality, age, and available facilities.

The challenge is to identify relationships between these features and the final selling price.

**Problem Type:** Supervised Machine Learning

**Learning Category:** Regression

**Target Variable:** `SalePrice`

**Objective:** Predict a continuous numerical value representing the sale price of a house.

## 📊 Dataset Description

The project uses the Kaggle **House Prices: Advanced Regression Techniques** dataset.

The dataset contains information about residential properties in Ames, Iowa.

| Dataset | Records | Columns |
|---|---:|---:|
| Training dataset | 1,460 | 81 |
| Testing dataset | 1,459 | 80 |

The training dataset contains the target variable `SalePrice`, while the test dataset does not.

### Important Features

| Feature | Description |
|---|---|
| `OverallQual` | Overall material and finish quality |
| `OverallCond` | Overall condition of the property |
| `GrLivArea` | Above-ground living area |
| `GarageCars` | Garage capacity in cars |
| `GarageArea` | Garage area |
| `TotalBsmtSF` | Total basement area |
| `1stFlrSF` | First-floor area |
| `FullBath` | Number of full bathrooms |
| `TotRmsAbvGrd` | Total rooms above ground |
| `YearBuilt` | Original construction year |
| `YearRemodAdd` | Remodeling year |
| `SalePrice` | Final property sale price |

### Dataset Files

- `train.csv` – Training dataset containing house features and sale prices.
- `test.csv` – Testing dataset used to generate predictions.
- `sample_submission.csv` – Example format required for Kaggle submission.
- `data_description.txt` – Detailed explanation of the dataset features.

**Dataset Source:** [Kaggle – House Prices: Advanced Regression Techniques](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques)

## 🔍 Exploratory Data Analysis (EDA)

Exploratory Data Analysis is the process of examining datasets to understand their structure, identify patterns, detect anomalies, and discover relationships between variables.

The project explores:

- Dataset dimensions and data types.
- Descriptive statistical information.
- Missing-value distribution.
- Correlation between numerical features.
- Relationships between property features and sale prices.
- Important variables influencing house prices.

### EDA Techniques

**1. Descriptive Statistics**

Used to understand the distribution of numerical data through:

- Mean
- Median
- Standard deviation
- Minimum and maximum values
- Quartiles

**2. Missing Value Analysis**

Identifies columns containing missing information and helps determine suitable preprocessing strategies.

**3. Correlation Analysis**

Measures the relationship between numerical variables.

**4. Data Visualization**

Uses graphical representations such as histograms, scatter plots, and correlation heatmaps to understand patterns in the data.

## 🧹 Data Preprocessing

Data preprocessing converts raw data into a suitable format for Machine Learning algorithms.

The project includes:

- Handling missing values.
- Selecting relevant features.
- Separating numerical and categorical variables.
- Encoding categorical variables.
- Preparing training and testing datasets.
- Transforming features where necessary.

### Missing Value Handling

Missing values can affect model training and prediction quality.

Common strategies include:

- Mean imputation for numerical features.
- Median imputation for numerical features with skewed distributions.
- Mode imputation for categorical features.
- Domain-based replacement where an empty value represents the absence of a feature.

### Categorical Encoding

Machine Learning algorithms generally require numerical inputs.

Label Encoding is used in the documented advanced feature-processing workflow to convert categorical values into numerical representations.

Example:

```python
from sklearn.preprocessing import LabelEncoder

encoder = LabelEncoder()

df['Neighborhood'] = encoder.fit_transform(
    df['Neighborhood']
)
```

## ⚙️ Feature Engineering

Feature Engineering is the process of creating meaningful new variables from existing features to improve the information available to a Machine Learning model.

The advanced model includes several engineered features.

### 1. Aggregate Features

**TotalSF – Total Square Footage**

Combines basement, first-floor, and second-floor areas.

```python
df['TotalSF'] = (
    df['TotalBsmtSF'] +
    df['1stFlrSF'] +
    df['2ndFlrSF']
)
```

**TotalBath – Total Bathrooms**

Combines full and half bathrooms using weighted values.

```python
df['TotalBath'] = (
    df['FullBath'] +
    0.5 * df['HalfBath'] +
    df['BsmtFullBath'] +
    0.5 * df['BsmtHalfBath']
)
```

**TotalPorchSF – Total Porch Area**

Combines different porch and deck areas to represent the property's total outdoor space.

### 2. Age-Based Features

**HouseAge**

Represents the age of the property at the time of sale.

```python
df['HouseAge'] = (
    df['YrSold'] - df['YearBuilt']
)
```

**RemodAge**

Represents the number of years since the property was last remodeled.

```python
df['RemodAge'] = (
    df['YrSold'] - df['YearRemodAdd']
)
```

### 3. Binary Indicator Features

Binary features represent whether a particular property facility is available.

Examples:

- `HasPool`
- `Has2ndFloor`
- `HasGarage`
- `HasBsmt`
- `HasFireplace`

These features help models distinguish between properties with and without specific facilities.

### 4. Quality-Based Features

**OverallScore**

Combines overall quality and condition.

```python
df['OverallScore'] = (
    df['OverallQual'] * df['OverallCond']
)
```

**GarageScore**

Combines garage area and garage capacity.

```python
df['GarageScore'] = (
    df['GarageArea'] * df['GarageCars']
)
```

## 🤖 Machine Learning Models

Regression is a supervised Machine Learning technique used to predict continuous numerical values.

The project evaluates multiple regression algorithms.

### 1. Linear Regression

Linear Regression predicts a continuous target variable by identifying a linear relationship between input features and the target.

It is used as a baseline regression model.

### 2. Ridge Regression

Ridge Regression is a regularized form of Linear Regression that applies L2 regularization.

It helps reduce the impact of large coefficients and can improve generalization.

### 3. Lasso Regression

Lasso Regression applies L1 regularization.

It can reduce some feature coefficients to zero, making it useful for feature selection.

### 4. Random Forest Regressor

Random Forest is an ensemble learning algorithm that combines predictions from multiple decision trees.

It can capture nonlinear relationships and complex patterns in property data.

### 5. Gradient Boosting Regressor

Gradient Boosting builds decision trees sequentially, with each new tree attempting to correct the errors of previous trees.

It is useful for improving predictive performance on structured datasets.

### 6. XGBoost Regressor

XGBoost stands for Extreme Gradient Boosting.

It is an optimized gradient boosting algorithm designed for efficient and accurate predictions.

The advanced model uses XGBoost with optimized hyperparameters.

## 📈 Model Evaluation

Model evaluation measures how accurately a trained model predicts unseen data.

The project uses **5-Fold Cross-Validation** to evaluate model performance.

### 5-Fold Cross-Validation

The training dataset is divided into five subsets.

- Four subsets are used for training.
- One subset is used for validation.
- The process is repeated five times.
- The validation scores are combined to calculate an overall performance estimate.

### Evaluation Metric: RMSE

RMSE stands for Root Mean Squared Error.

It measures the difference between actual and predicted values, with larger errors receiving greater weight.

For this Kaggle competition, the evaluation metric is calculated using the logarithms of predicted and actual sale prices.

\[
RMSLE =
\sqrt{
\frac{1}{n}
\sum_{i=1}^{n}
(\log(\hat{y}_i)-\log(y_i))^2
}
\]

Where:

- \(n\) = Number of observations.
- \(y_i\) = Actual house price.
- \(\hat{y}_i\) = Predicted house price.

A lower RMSE indicates better predictive performance.

## 🏆 Model Performance Results

The repository documents the following cross-validation results:

### Baseline Models

| Model | CV RMSE |
|---|---:|
| Linear Regression | 0.15479 |
| Ridge Regression | 0.15462 |
| Lasso Regression | 0.15492 |
| Random Forest | 0.14762 |

### Advanced Models

| Model | CV RMSE |
|---|---:|
| Random Forest | 0.13957 |
| Gradient Boosting | 0.13201 |
| XGBoost | **0.12821** |

### Overall Comparison

| Model | CV RMSE | Features |
|---|---:|---:|
| Baseline Random Forest | 0.14762 | 36 |
| Advanced XGBoost | **0.12821** | 91 |
| Ensemble Model | 0.12821 | 91 |

<text_placeholder/>

**Best documented single model:** XGBoost Regressor

**Best documented CV RMSE:** 0.12821

The repository reports approximately 13% improvement over the baseline Random Forest result.

*These are the cross-validation results documented in the repository, not a verified Kaggle public leaderboard score.*

## 🔗 Ensemble Learning

Ensemble Learning combines predictions from multiple Machine Learning models to produce a final prediction.

The project includes an ensemble approach using:

- Random Forest
- Gradient Boosting
- XGBoost

A weighted average of model predictions is used to combine their outputs.

This approach aims to improve prediction robustness by utilizing the strengths of different algorithms.

## 🔄 Complete Machine Learning Workflow

```text
Problem Definition
        |
        v
Data Collection
        |
        v
Data Loading
        |
        v
Data Understanding
        |
        v
Exploratory Data Analysis
        |
        v
Data Preprocessing
        |
        v
Feature Engineering
        |
        v
Categorical Encoding
        |
        v
Model Building
        |
        v
Cross-Validation
        |
        v
Model Comparison
        |
        v
Advanced XGBoost Model
        |
        v
Ensemble Prediction
        |
        v
Generate Submission CSV
        |
        v
Kaggle Submission
```

## 📁 Project Structure

```text
House-Prices---Advanced-Regression-Techniques---kaggle/
│
├── .kiro/
│   └── hooks/
│
├── data/
│   ├── train.csv
│   ├── test.csv
│   ├── sample_submission.csv
│   └── data_description.txt
│
├── src/
│   ├── eda.py
│   ├── baseline_model.py
│   └── advanced_model.py
│
├── submissions/
│   ├── baseline_submission.csv
│   ├── advanced_submission.csv
│   └── ensemble_submission.csv
│
├── GETTING_STARTED.md
├── README.md
├── download_data.py
├── requirements.txt
└── house-prices-advanced-regression-techniques.zip
```

## 🧰 Technologies and Libraries

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Jupyter Notebook | Interactive data analysis |
| Pandas | Data manipulation and analysis |
| NumPy | Numerical computations |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Scikit-learn | Regression models and evaluation |
| XGBoost | Advanced gradient boosting |
| Kaggle | Dataset and competition platform |

## 🚀 Installation and Setup

### Prerequisites

Install the following:

- Python 3.8 or above
- pip
- Git
- Jupyter Notebook
- Kaggle account

### Step 1: Clone the Repository

```bash
git clone https://github.com/Bhuvaneshwari244/House-Prices---Advanced-Regression-Techniques---kaggle.git
```

### Step 2: Navigate to the Project Folder

```bash
cd House-Prices---Advanced-Regression-Techniques---kaggle
```

### Step 3: Create a Virtual Environment

```bash
python -m venv env
```

Activate the environment on Windows:

```bash
env\Scripts\activate
```

### Step 4: Install Required Libraries

```bash
py -m pip install -r requirements.txt
```

The `requirements.txt` file includes:

```text
numpy>=1.24.0
pandas>=2.0.0
scikit-learn>=1.3.0
xgboost>=2.0.0
matplotlib>=3.7.0
seaborn>=0.12.0
jupyter>=1.0.0
```

### Step 5: Download the Kaggle Dataset

The dataset can be downloaded manually from Kaggle or through the Kaggle API.

**Using Kaggle API:**

Install the Kaggle package:

```bash
py -m pip install kaggle
```

Configure your Kaggle API credentials using the `kaggle.json` file.

Download the competition data:

```bash
kaggle competitions download -c house-prices-advanced-regression-techniques
```

Extract the downloaded files into the `data/` folder.

**Manual Download:**

Visit the [Kaggle Competition Data Page](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/data) and download:

- `train.csv`
- `test.csv`
- `sample_submission.csv`
- `data_description.txt`

Place the files inside the `data/` directory.

### Step 6: Run Exploratory Data Analysis

```bash
py src/eda.py
```

This performs dataset exploration, missing-value analysis, correlation analysis, and visualization generation.

### Step 7: Train Baseline Models

```bash
py src/baseline_model.py
```

This trains and evaluates the baseline regression models using cross-validation.

### Step 8: Train the Advanced Model

```bash
py src/advanced_model.py
```

This runs the advanced feature-engineering and model-training workflow.

### Step 9: Generate Kaggle Submission

The generated prediction files are saved in the `submissions/` directory.

Upload the required CSV file to the Kaggle competition submission page.

## 📤 Kaggle Submission

Kaggle submissions require an output CSV containing:

- `Id`
- `SalePrice`

Example:

```csv
Id,SalePrice
1461,169000.50
1462,187724.12
1463,175221.00
```

The predicted prices should be generated by the trained model and formatted according to the competition requirements.

[Kaggle Competition – Submit Predictions](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/submit)

## 🔍 Key Insights

The repository's exploratory analysis identifies several features with strong correlations to house sale prices.

| Feature | Correlation with SalePrice |
|---|---:|
| OverallQual | 0.791 |
| GrLivArea | 0.709 |
| GarageCars | 0.640 |
| GarageArea | 0.623 |
| TotalBsmtSF | 0.614 |
| 1stFlrSF | 0.606 |
| FullBath | 0.561 |
| TotRmsAbvGrd | 0.534 |
| YearBuilt | 0.523 |
| YearRemodAdd | 0.507 |

These findings suggest that property quality, living space, garage facilities, and construction-related characteristics are important predictors of house prices.

## 🔮 Future Enhancements

Potential improvements include:

- Advanced missing-value imputation.
- More effective categorical encoding.
- Feature selection using Recursive Feature Elimination.
- Additional feature interaction techniques.
- Hyperparameter optimization using GridSearchCV or RandomizedSearchCV.
- LightGBM and CatBoost model comparisons.
- Advanced stacking with a meta-model.
- Improved outlier detection.
- Model explainability using feature importance and SHAP.

## 🎓 Learning Outcomes

Through this project, I gained practical experience in:

- Understanding supervised Machine Learning.
- Solving regression problems.
- Performing Exploratory Data Analysis.
- Handling missing values.
- Working with numerical and categorical features.
- Applying feature engineering techniques.
- Understanding Linear, Ridge, and Lasso Regression.
- Implementing Random Forest and Gradient Boosting.
- Building an XGBoost regression model.
- Understanding ensemble learning.
- Evaluating models using cross-validation and RMSE.
- Generating predictions for Kaggle competitions.
- Following an end-to-end Machine Learning workflow.

## 👩‍💻 Author

**Bhuvaneshwari Rebba**

GitHub: [Bhuvaneshwari244](https://github.com/Bhuvaneshwari244)

Project Repository: [House Prices – Advanced Regression Techniques](https://github.com/Bhuvaneshwari244/House-Prices---Advanced-Regression-Techniques---kaggle)

## 🙏 Acknowledgements

- [Kaggle](https://www.kaggle.com/) for hosting the House Prices competition.
- Dean De Cock for compiling the Ames Housing dataset.
- The open-source Python and Machine Learning community.

---

⭐ If you find this project useful, feel free to explore the repository!

**Built with Python and Machine Learning.**
