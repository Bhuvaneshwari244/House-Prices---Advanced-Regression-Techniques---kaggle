"""
Baseline Model for House Prices Competition
"""
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import cross_val_score
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
import warnings
warnings.filterwarnings('ignore')

def load_data():
    """Load train and test datasets"""
    data_path = Path('data')
    train = pd.read_csv(data_path / 'train.csv')
    test = pd.read_csv(data_path / 'test.csv')
    return train, test

def prepare_data(train, test):
    """Basic feature engineering and data preparation"""
    print("Preparing data...")
    
    # Separate target
    y_train = train['SalePrice']
    
    # Combine train and test for consistent preprocessing
    train_id = train['Id']
    test_id = test['Id']
    
    # Drop Id and target
    train = train.drop(['Id', 'SalePrice'], axis=1)
    test = test.drop(['Id'], axis=1)
    
    # Combine
    all_data = pd.concat([train, test], axis=0, ignore_index=True)
    
    # Select only numeric columns for baseline
    numeric_cols = all_data.select_dtypes(include=[np.number]).columns
    all_data = all_data[numeric_cols]
    
    # Fill missing values with median
    all_data = all_data.fillna(all_data.median())
    
    # Split back
    X_train = all_data.iloc[:len(train)]
    X_test = all_data.iloc[len(train):]
    
    print(f"Training shape: {X_train.shape}")
    print(f"Test shape: {X_test.shape}")
    print(f"Features: {X_train.shape[1]}")
    
    return X_train, y_train, X_test, test_id

def evaluate_model(model, X, y, model_name):
    """Evaluate model using cross-validation"""
    # RMSE on log scale (competition metric)
    scores = cross_val_score(model, X, np.log1p(y), 
                            cv=5, 
                            scoring='neg_mean_squared_error')
    rmse_scores = np.sqrt(-scores)
    
    print(f"\n{model_name}:")
    print(f"  CV RMSE: {rmse_scores.mean():.5f} (+/- {rmse_scores.std():.5f})")
    
    return rmse_scores.mean()

def train_and_predict(model, X_train, y_train, X_test, model_name):
    """Train model and generate predictions"""
    print(f"\nTraining {model_name}...")
    
    # Train on log scale
    model.fit(X_train, np.log1p(y_train))
    
    # Predict on test set
    predictions = np.expm1(model.predict(X_test))
    
    return predictions

def create_submission(test_id, predictions, filename='submission.csv'):
    """Create submission file"""
    submission = pd.DataFrame({
        'Id': test_id,
        'SalePrice': predictions
    })
    
    filepath = Path('submissions') / filename
    submission.to_csv(filepath, index=False)
    print(f"\nSubmission saved to: {filepath}")
    print(f"Sample predictions:")
    print(submission.head())

if __name__ == '__main__':
    print("="*50)
    print("House Prices - Baseline Model")
    print("="*50)
    
    # Load and prepare data
    train, test = load_data()
    X_train, y_train, X_test, test_id = prepare_data(train, test)
    
    # Define models
    models = {
        'Linear Regression': LinearRegression(),
        'Ridge Regression': Ridge(alpha=10),
        'Lasso Regression': Lasso(alpha=0.001, max_iter=10000),
        'Random Forest': RandomForestRegressor(n_estimators=100, 
                                              max_depth=15,
                                              min_samples_split=5,
                                              random_state=42,
                                              n_jobs=-1)
    }
    
    # Evaluate models
    print("\n" + "="*50)
    print("Cross-Validation Results")
    print("="*50)
    
    results = {}
    for name, model in models.items():
        score = evaluate_model(model, X_train, y_train, name)
        results[name] = score
    
    # Select best model
    best_model_name = min(results, key=results.get)
    best_model = models[best_model_name]
    
    print("\n" + "="*50)
    print(f"Best Model: {best_model_name}")
    print(f"CV RMSE: {results[best_model_name]:.5f}")
    print("="*50)
    
    # Train best model and create submission
    predictions = train_and_predict(best_model, X_train, y_train, X_test, best_model_name)
    create_submission(test_id, predictions, 'baseline_submission.csv')
    
    print("\n" + "="*50)
    print("Complete! Next steps:")
    print("1. Review data/correlation_heatmap.png")
    print("2. Submit submissions/baseline_submission.csv to Kaggle")
    print("3. Improve with feature engineering")
    print("="*50)
