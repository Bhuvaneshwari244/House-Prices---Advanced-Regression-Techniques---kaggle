"""
Advanced Model with Feature Engineering for House Prices Competition
"""
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import cross_val_score, KFold
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.preprocessing import LabelEncoder
import xgboost as xgb
import warnings
warnings.filterwarnings('ignore')

def load_data():
    data_path = Path('data')
    train = pd.read_csv(data_path / 'train.csv')
    test = pd.read_csv(data_path / 'test.csv')
    return train, test

def feature_engineering(train, test):
    """Advanced feature engineering"""
    print("Feature Engineering...")
    
    y_train = train['SalePrice']
    train_id = train['Id']
    test_id = test['Id']
    
    train = train.drop(['Id', 'SalePrice'], axis=1)
    test = test.drop(['Id'], axis=1)
    
    all_data = pd.concat([train, test], axis=0, ignore_index=True)
    
    # Total square footage
    all_data['TotalSF'] = all_data['TotalBsmtSF'] + all_data['1stFlrSF'] + all_data['2ndFlrSF']
    
    # Total bathrooms
    all_data['TotalBath'] = (all_data['FullBath'] + 
                             all_data['HalfBath'] * 0.5 + 
                             all_data['BsmtFullBath'] + 
                             all_data['BsmtHalfBath'] * 0.5)
    
    # Total porch area
    all_data['TotalPorchSF'] = (all_data['OpenPorchSF'] + 
                                all_data['3SsnPorch'] + 
                                all_data['EnclosedPorch'] + 
                                all_data['ScreenPorch'] + 
                                all_data['WoodDeckSF'])
    
    # House age
    all_data['HouseAge'] = all_data['YrSold'] - all_data['YearBuilt']
    all_data['RemodAge'] = all_data['YrSold'] - all_data['YearRemodAdd']
    
    # Has features
    all_data['HasPool'] = (all_data['PoolArea'] > 0).astype(int)
    all_data['Has2ndFloor'] = (all_data['2ndFlrSF'] > 0).astype(int)
    all_data['HasGarage'] = (all_data['GarageArea'] > 0).astype(int)
    all_data['HasBsmt'] = (all_data['TotalBsmtSF'] > 0).astype(int)
    all_data['HasFireplace'] = (all_data['Fireplaces'] > 0).astype(int)
    
    # Quality features
    all_data['OverallScore'] = all_data['OverallQual'] * all_data['OverallCond']
    all_data['GarageScore'] = all_data['GarageArea'] * all_data['GarageCars']
    
    # Handle missing values
    # For numeric columns, fill with 0 (many missing values mean absence of feature)
    numeric_cols = all_data.select_dtypes(include=[np.number]).columns
    all_data[numeric_cols] = all_data[numeric_cols].fillna(0)
    
    # For categorical columns, fill with 'None'
    categorical_cols = all_data.select_dtypes(include=['object']).columns
    all_data[categorical_cols] = all_data[categorical_cols].fillna('None')
    
    # Label encode categorical variables
    label_encoders = {}
    for col in categorical_cols:
        le = LabelEncoder()
        all_data[col] = le.fit_transform(all_data[col].astype(str))
        label_encoders[col] = le
    
    # Split back
    X_train = all_data.iloc[:len(train)]
    X_test = all_data.iloc[len(train):]
    
    print(f"Training shape: {X_train.shape}")
    print(f"Test shape: {X_test.shape}")
    print(f"Features: {X_train.shape[1]}")
    
    return X_train, y_train, X_test, test_id

def evaluate_models(X_train, y_train):
    """Train and evaluate multiple models"""
    print("\n" + "="*50)
    print("Training and Evaluating Models")
    print("="*50)
    
    kfold = KFold(n_splits=5, shuffle=True, random_state=42)
    
    models = {
        'Random Forest': RandomForestRegressor(
            n_estimators=300,
            max_depth=20,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1
        ),
        'Gradient Boosting': GradientBoostingRegressor(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=4,
            min_samples_split=5,
            min_samples_leaf=3,
            random_state=42
        ),
        'XGBoost': xgb.XGBRegressor(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=4,
            min_child_weight=3,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            n_jobs=-1
        )
    }
    
    results = {}
    trained_models = {}
    
    for name, model in models.items():
        scores = cross_val_score(
            model, X_train, np.log1p(y_train),
            cv=kfold,
            scoring='neg_mean_squared_error',
            n_jobs=-1
        )
        rmse_scores = np.sqrt(-scores)
        results[name] = rmse_scores.mean()
        
        print(f"\n{name}:")
        print(f"  CV RMSE: {rmse_scores.mean():.5f} (+/- {rmse_scores.std():.5f})")
        
        # Train on full data
        model.fit(X_train, np.log1p(y_train))
        trained_models[name] = model
    
    return results, trained_models

def create_ensemble(trained_models, X_train, y_train, X_test):
    """Create ensemble of top models"""
    print("\n" + "="*50)
    print("Creating Ensemble Predictions")
    print("="*50)
    
    predictions = []
    weights = []
    
    for name, model in trained_models.items():
        pred = np.expm1(model.predict(X_test))
        predictions.append(pred)
        weights.append(1.0)  # Equal weights
    
    # Weighted average ensemble
    predictions = np.array(predictions)
    weights = np.array(weights) / sum(weights)
    ensemble_pred = np.average(predictions, axis=0, weights=weights)
    
    return ensemble_pred

def create_submission(test_id, predictions, filename):
    submission = pd.DataFrame({
        'Id': test_id,
        'SalePrice': predictions
    })
    
    filepath = Path('submissions') / filename
    submission.to_csv(filepath, index=False)
    print(f"\nSubmission saved: {filepath}")
    print(f"\nSample predictions:")
    print(submission.head(10))
    print(f"\nPrediction statistics:")
    print(f"  Mean: ${predictions.mean():,.2f}")
    print(f"  Median: ${np.median(predictions):,.2f}")
    print(f"  Min: ${predictions.min():,.2f}")
    print(f"  Max: ${predictions.max():,.2f}")

if __name__ == '__main__':
    print("="*50)
    print("Advanced House Prices Model")
    print("="*50)
    
    # Load and prepare data
    train, test = load_data()
    X_train, y_train, X_test, test_id = feature_engineering(train, test)
    
    # Train and evaluate models
    results, trained_models = evaluate_models(X_train, y_train)
    
    # Select best single model
    best_model_name = min(results, key=results.get)
    print("\n" + "="*50)
    print(f"Best Single Model: {best_model_name}")
    print(f"CV RMSE: {results[best_model_name]:.5f}")
    print("="*50)
    
    # Create predictions
    best_predictions = np.expm1(trained_models[best_model_name].predict(X_test))
    create_submission(test_id, best_predictions, 'advanced_submission.csv')
    
    # Create ensemble
    ensemble_predictions = create_ensemble(trained_models, X_train, y_train, X_test)
    create_submission(test_id, ensemble_predictions, 'ensemble_submission.csv')
    
    print("\n" + "="*50)
    print("Complete! Generated submissions:")
    print("  1. advanced_submission.csv (Best single model)")
    print("  2. ensemble_submission.csv (Ensemble of all models)")
    print("="*50)
