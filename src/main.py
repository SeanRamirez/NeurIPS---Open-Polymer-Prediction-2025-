"""
Main script for polymer prediction
"""

import pandas as pd
import numpy as np
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

from feature_engineering import engineer_features
from modeling import get_models, prepare_modeling_data, train_models_for_targets


def main():
    """Main execution function"""
    print("NeurIPS Open Polymer Prediction 2025")
    print("=" * 50)
    
    # Load data
    data_dir = Path("../data")
    
    # Check if data exists
    train_path = data_dir / "train.csv"
    test_path = data_dir / "test.csv"
    
    if not train_path.exists() or not test_path.exists():
        print("Data files not found!")
        print("Please download competition data to the data/ directory")
        print("Expected files:")
        print("  - data/train.csv")
        print("  - data/test.csv")
        return
    
    print("Loading data...")
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    
    print(f"Training data shape: {train_df.shape}")
    print(f"Test data shape: {test_df.shape}")
    
    # Identify target columns
    target_cols = [col for col in train_df.columns if 'value' in col.lower() or 'target' in col.lower()]
    if not target_cols:
        print("No target columns found. Please check your data structure.")
        return
    
    print(f"Target columns: {target_cols}")
    
    # Feature engineering
    print("\nEngineering features...")
    train_eng, encoders = engineer_features(train_df, target_cols=target_cols, is_training=True)
    test_eng = engineer_features(test_df, target_cols=target_cols, is_training=False, encoders=encoders)
    
    print(f"Training features: {train_eng.shape[1]}")
    print(f"Test features: {test_eng.shape[1]}")
    
    # Prepare data for modeling
    print("\nPreparing data for modeling...")
    X_train, X_test, scaler, feature_cols = prepare_modeling_data(train_eng, test_eng, target_cols)
    
    # Prepare targets
    y_dict = {target: train_eng[target].values for target in target_cols}
    
    # Get models
    models = get_models()
    print(f"Available models: {list(models.keys())}")
    
    # Train models
    print("\nTraining models...")
    trained_models = train_models_for_targets(X_train, y_dict, models)
    
    # Make predictions
    print("\nMaking predictions...")
    predictions = {}
    
    for target, model_info in trained_models.items():
        model = model_info['model']
        
        # Make predictions
        pred = model.predict(X_test)
        predictions[target] = pred
        
        print(f"Predictions for {target}: {len(pred)} samples")
    
    # Create submission
    submission_df = pd.DataFrame(predictions)
    
    # Add ID column if needed
    if 'id' in test_df.columns:
        submission_df.insert(0, 'id', test_df['id'])
    
    # Save submission
    submission_path = Path("../submissions/submission.csv")
    submission_path.parent.mkdir(exist_ok=True)
    submission_df.to_csv(submission_path, index=False)
    
    print(f"\nSubmission saved to: {submission_path}")
    print(f"Submission shape: {submission_df.shape}")
    print("\nSubmission preview:")
    print(submission_df.head())
    
    # Save models
    models_dir = Path("../models")
    models_dir.mkdir(exist_ok=True)
    
    import joblib
    for target, model_info in trained_models.items():
        model_path = models_dir / f"{target}_model.joblib"
        joblib.dump(model_info['model'], model_path)
        print(f"Model saved: {model_path}")
    
    print("\nAll done! Ready for Kaggle submission.")


if __name__ == "__main__":
    main()
