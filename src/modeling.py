"""
Modeling module for polymer prediction
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import cross_val_score
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler


def get_models():
    """Get a list of models to try"""
    models = {}
    
    # Linear models
    models['linear'] = LinearRegression()
    models['ridge'] = Ridge(alpha=1.0)
    models['lasso'] = Lasso(alpha=0.1)
    
    # Tree-based models
    models['rf'] = RandomForestRegressor(n_estimators=100, random_state=42)
    models['gbm'] = GradientBoostingRegressor(n_estimators=100, random_state=42)
    
    # Try to import additional models
    try:
        import xgboost as xgb
        models['xgb'] = xgb.XGBRegressor(n_estimators=100, random_state=42)
    except ImportError:
        pass
    
    try:
        import lightgbm as lgb
        models['lgb'] = lgb.LGBMRegressor(n_estimators=100, random_state=42)
    except ImportError:
        pass
    
    return models


def evaluate_models(X, y, models, cv=5):
    """Evaluate models using cross-validation"""
    results = {}
    
    for name, model in models.items():
        print(f"Evaluating {name}...")
        
        # Cross-validation
        cv_scores = cross_val_score(model, X, y, cv=cv, scoring='neg_mean_squared_error')
        rmse_scores = np.sqrt(-cv_scores)
        
        results[name] = {
            'mean_rmse': rmse_scores.mean(),
            'std_rmse': rmse_scores.std(),
            'model': model
        }
        
        print(f"  {name}: RMSE = {rmse_scores.mean():.4f} (+/- {rmse_scores.std() * 2:.4f})")
    
    return results


def prepare_modeling_data(train_df, test_df, target_cols):
    """Prepare data for modeling"""
    # Remove target columns from features
    feature_cols = [col for col in train_df.columns if col not in target_cols]
    
    # Handle missing values
    train_features = train_df[feature_cols].fillna(0)
    test_features = test_df[feature_cols].fillna(0)
    
    # Ensure same columns in both datasets
    common_cols = list(set(train_features.columns) & set(test_features.columns))
    train_features = train_features[common_cols]
    test_features = test_features[common_cols]
    
    # Scale features
    scaler = StandardScaler()
    train_features_scaled = scaler.fit_transform(train_features)
    test_features_scaled = scaler.transform(test_features)
    
    return train_features_scaled, test_features_scaled, scaler, common_cols


def train_models_for_targets(X_train, y_dict, models):
    """Train models for multiple targets"""
    trained_models = {}
    
    for target_name, y in y_dict.items():
        print(f"\n{'='*50}")
        print(f"Training models for target: {target_name}")
        print(f"{'='*50}")
        
        # Evaluate models
        results = evaluate_models(X_train, y, models, cv=3)
        
        # Find best model
        best_model_name = min(results.keys(), key=lambda x: results[x]['mean_rmse'])
        best_model = results[best_model_name]['model']
        
        # Train best model on full data
        best_model.fit(X_train, y)
        
        # Store model
        trained_models[target_name] = {
            'model': best_model,
            'best_model_name': best_model_name,
            'best_score': results[best_model_name]['mean_rmse']
        }
        
        print(f"Best model for {target_name}: {best_model_name}")
        print(f"Best RMSE: {results[best_model_name]['mean_rmse']:.4f}")
    
    return trained_models
