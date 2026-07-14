# Getting Started with House Prices Competition

## Step 1: Download Competition Data

You need to download the data from Kaggle:

### Option A: Using Kaggle API (Recommended)

1. Install Kaggle API:
   ```
   py -m pip install kaggle
   ```

2. Get your Kaggle API credentials:
   - Go to https://www.kaggle.com/
   - Click on your profile picture → Account
   - Scroll to "API" section → Click "Create New API Token"
   - This downloads `kaggle.json`
   - Place it in: `C:\Users\<YourUsername>\.kaggle\kaggle.json`

3. Download the competition data:
   ```
   kaggle competitions download -c house-prices-advanced-regression-techniques
   ```

4. Extract files to `data/` folder

### Option B: Manual Download

1. Visit: https://www.kaggle.com/c/house-prices-advanced-regression-techniques/data
2. Download these files:
   - `train.csv`
   - `test.csv`
   - `sample_submission.csv`
3. Place them in the `data/` folder

## Step 2: Run Exploratory Data Analysis

```bash
py src/eda.py
```

This will:
- Show dataset statistics
- Analyze missing values
- Display correlations with SalePrice
- Generate visualization plots in `data/` folder

## Step 3: Train Baseline Model

```bash
py src/baseline_model.py
```

This will:
- Train multiple regression models (Linear, Ridge, Lasso, Random Forest)
- Perform 5-fold cross-validation
- Select the best model
- Generate submission file in `submissions/` folder

## Step 4: Submit to Kaggle

1. Go to: https://www.kaggle.com/c/house-prices-advanced-regression-techniques/submit
2. Upload `submissions/baseline_submission.csv`
3. View your score on the leaderboard!

## Next Steps for Improvement

1. **Feature Engineering**:
   - Create new features from existing ones
   - Handle categorical variables properly
   - Deal with missing values more intelligently

2. **Advanced Models**:
   - Try XGBoost, LightGBM, CatBoost
   - Ensemble multiple models
   - Hyperparameter tuning

3. **Feature Selection**:
   - Remove low-importance features
   - Check for multicollinearity
   - Use domain knowledge

## Kaggle Competition Metrics

- **Evaluation**: Root-Mean-Squared-Error (RMSE) on log scale
- **Formula**: RMSE between log(predicted) and log(actual)
- **Why log scale**: Treats errors on expensive and cheap houses equally

Good luck! 🏆
