# House Prices - Advanced Regression Techniques

Kaggle competition solution for predicting house prices in Ames, Iowa using advanced regression techniques.

## 🏆 Competition Overview

- **Competition**: [House Prices - Advanced Regression Techniques](https://www.kaggle.com/c/house-prices-advanced-regression-techniques)
- **Goal**: Predict the sales price for each house
- **Evaluation Metric**: RMSE between log(predicted) and log(actual) prices
- **Dataset**: 79 explanatory variables describing residential homes in Ames, Iowa

## 📊 Results

| Model | CV RMSE | Features | Description |
|-------|---------|----------|-------------|
| Baseline Random Forest | 0.14762 | 36 | Simple numeric features only |
| **Advanced XGBoost** | **0.12821** | **91** | **Engineered features + optimized hyperparameters** |
| Ensemble Model | 0.12821 | 91 | Combination of RF, GB, and XGBoost |

## 🚀 Quick Start

### 1. Installation

```bash
py -m pip install -r requirements.txt
```

### 2. Download Data

Download from [Kaggle](https://www.kaggle.com/c/house-prices-advanced-regression-techniques/data):
- `train.csv`
- `test.csv`
- `sample_submission.csv`

Place them in the `data/` folder.

### 3. Run Analysis

**Exploratory Data Analysis:**
```bash
py src/eda.py
```

**Baseline Model:**
```bash
py src/baseline_model.py
```

**Advanced Model:**
```bash
py src/advanced_model.py
```

## 📁 Project Structure

```
├── data/                          # Dataset files
│   ├── train.csv                  # Training data
│   ├── test.csv                   # Test data
│   ├── sample_submission.csv      # Submission format
│   └── data_description.txt       # Feature descriptions
├── src/                           # Source code
│   ├── eda.py                     # Exploratory data analysis
│   ├── baseline_model.py          # Baseline models
│   └── advanced_model.py          # Advanced models with feature engineering
├── submissions/                   # Generated submission files
│   ├── baseline_submission.csv
│   ├── advanced_submission.csv
│   └── ensemble_submission.csv
├── notebooks/                     # Jupyter notebooks (optional)
├── requirements.txt               # Python dependencies
└── README.md                      # This file
```

## 🔧 Feature Engineering

The advanced model includes the following engineered features:

### Aggregate Features
- **TotalSF**: Total square footage (basement + 1st floor + 2nd floor)
- **TotalBath**: Total bathrooms (full + half bathrooms × 0.5)
- **TotalPorchSF**: Combined porch area (open + enclosed + screen + wood deck)

### Age Features
- **HouseAge**: Years since construction (YrSold - YearBuilt)
- **RemodAge**: Years since remodeling (YrSold - YearRemodAdd)

### Binary Indicators
- **HasPool**: Property has a pool
- **Has2ndFloor**: Property has a second floor
- **HasGarage**: Property has a garage
- **HasBsmt**: Property has a basement
- **HasFireplace**: Property has a fireplace

### Quality Scores
- **OverallScore**: OverallQual × OverallCond
- **GarageScore**: GarageArea × GarageCars

### Encoding
- Label encoding for all categorical variables (43 features)

## 🤖 Models

### Baseline Models
- **Linear Regression**: Simple linear model (RMSE: 0.15479)
- **Ridge Regression**: L2 regularization (RMSE: 0.15462)
- **Lasso Regression**: L1 regularization (RMSE: 0.15492)
- **Random Forest**: Ensemble decision trees (RMSE: 0.14762)

### Advanced Models
- **Random Forest**: 300 estimators, max_depth=20 (RMSE: 0.13957)
- **Gradient Boosting**: 300 estimators, learning_rate=0.05 (RMSE: 0.13201)
- **XGBoost**: 300 estimators, learning_rate=0.05, optimized params (RMSE: 0.12821) ⭐

### Ensemble
Weighted average of all three advanced models for robust predictions.

## 📈 Model Performance

**Cross-Validation Strategy**: 5-Fold Cross-Validation

**Best Single Model**: XGBoost
- CV RMSE: 0.12821
- ~13% improvement over baseline

## 🎯 Key Insights from EDA

Top 10 Features Correlated with Sale Price:
1. OverallQual (0.791)
2. GrLivArea (0.709)
3. GarageCars (0.640)
4. GarageArea (0.623)
5. TotalBsmtSF (0.614)
6. 1stFlrSF (0.606)
7. FullBath (0.561)
8. TotRmsAbvGrd (0.534)
9. YearBuilt (0.523)
10. YearRemodAdd (0.507)

## 📦 Dependencies

- numpy >= 1.24.0
- pandas >= 2.0.0
- scikit-learn >= 1.3.0
- xgboost >= 2.0.0
- matplotlib >= 3.7.0
- seaborn >= 0.12.0
- jupyter >= 1.0.0

## 🔮 Future Improvements

- [ ] Hyperparameter tuning with GridSearchCV/RandomizedSearchCV
- [ ] Stacking ensemble with meta-learner
- [ ] Deep learning approach (Neural Networks)
- [ ] Advanced imputation techniques for missing values
- [ ] Polynomial features and interactions
- [ ] Feature selection using RFE or feature importance
- [ ] LightGBM and CatBoost models
- [ ] Outlier detection and removal

## 📝 License

This project is for educational purposes as part of the Kaggle competition.

## 🙏 Acknowledgments

- The Ames Housing dataset was compiled by Dean De Cock for use in data science education
- Kaggle for hosting this getting-started competition
- Photo by Tom Thain on Unsplash

## 👤 Author

**Bhuvaneshwari**
- GitHub: [@Bhuvaneshwari244](https://github.com/Bhuvaneshwari244)

---

⭐ If you found this helpful, please star the repository!
