"""
Exploratory Data Analysis for House Prices Competition
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Set style
sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (12, 6)

def load_data():
    """Load train and test datasets"""
    data_path = Path('data')
    train = pd.read_csv(data_path / 'train.csv')
    test = pd.read_csv(data_path / 'test.csv')
    return train, test

def basic_info(df, name='Dataset'):
    """Display basic information about the dataset"""
    print(f"\n{'='*50}")
    print(f"{name} Information")
    print(f"{'='*50}")
    print(f"Shape: {df.shape}")
    print(f"\nColumn Types:")
    print(df.dtypes.value_counts())
    print(f"\nMissing Values:")
    missing = df.isnull().sum()
    missing = missing[missing > 0].sort_values(ascending=False)
    if len(missing) > 0:
        print(missing)
    else:
        print("No missing values")
    return missing

def analyze_target(train):
    """Analyze the target variable SalePrice"""
    print(f"\n{'='*50}")
    print("Target Variable Analysis (SalePrice)")
    print(f"{'='*50}")
    print(train['SalePrice'].describe())
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Distribution
    axes[0].hist(train['SalePrice'], bins=50, edgecolor='black')
    axes[0].set_title('SalePrice Distribution')
    axes[0].set_xlabel('Price')
    axes[0].set_ylabel('Frequency')
    
    # Log distribution
    axes[1].hist(np.log1p(train['SalePrice']), bins=50, edgecolor='black', color='orange')
    axes[1].set_title('Log(SalePrice) Distribution')
    axes[1].set_xlabel('Log Price')
    axes[1].set_ylabel('Frequency')
    
    plt.tight_layout()
    plt.savefig('data/target_distribution.png', dpi=100, bbox_inches='tight')
    print("\nSaved plot: data/target_distribution.png")
    plt.close()

def correlation_analysis(train, top_n=10):
    """Analyze correlations with target variable"""
    print(f"\n{'='*50}")
    print(f"Top {top_n} Correlations with SalePrice")
    print(f"{'='*50}")
    
    # Select only numeric columns
    numeric_cols = train.select_dtypes(include=[np.number]).columns
    correlations = train[numeric_cols].corr()['SalePrice'].sort_values(ascending=False)
    
    print(correlations.head(top_n + 1))  # +1 because SalePrice correlates with itself
    
    # Correlation heatmap for top features
    top_features = correlations.head(top_n + 1).index
    plt.figure(figsize=(10, 8))
    sns.heatmap(train[top_features].corr(), annot=True, fmt='.2f', cmap='coolwarm', center=0)
    plt.title(f'Correlation Heatmap - Top {top_n} Features')
    plt.tight_layout()
    plt.savefig('data/correlation_heatmap.png', dpi=100, bbox_inches='tight')
    print("\nSaved plot: data/correlation_heatmap.png")
    plt.close()
    
    return correlations

if __name__ == '__main__':
    print("Starting Exploratory Data Analysis...")
    
    # Load data
    train, test = load_data()
    
    # Basic info
    basic_info(train, 'Training Set')
    basic_info(test, 'Test Set')
    
    # Target analysis
    analyze_target(train)
    
    # Correlation analysis
    correlations = correlation_analysis(train)
    
    print("\n" + "="*50)
    print("EDA Complete!")
    print("="*50)
