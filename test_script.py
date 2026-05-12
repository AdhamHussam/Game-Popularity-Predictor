import argparse
import pickle
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, 
    f1_score, 
    classification_report,
    mean_squared_error, 
    mean_absolute_error, 
    r2_score
)

# Notice we are importing from the src folder!
from src.preprocessing import Preprocessor

"""
for classification:
    python test_script.py --test-data "path/to/unseen_data.csv" --model-path "models/best_classification_model.pkl" --task classification --target-col "GamePopularity"

for regression:
    python test_script.py --test-data "path/to/unseen_data.csv" --model-path "models/best_regression_model.pkl" --task regression --target-col "RecommenderCount"

    
Open your terminal, make sure you are in the root directory of your project, and run these two commands:
1. `python src/train_regression.py`
2. `python src/train_classification.py`

This will train your models and save them as .pkl files in the "models" directory. Then you can use the above commands to test them on unseen data.
"""
def main():
    parser = argparse.ArgumentParser(description="Unified Test Script for Milestone 1 & 2")
    parser.add_argument("--test-data", type=str, required=True, 
                        help="Path to the unseen test CSV file")
    parser.add_argument("--model-path", type=str, required=True, 
                        help="Path to the saved trained model (.pkl)")
    parser.add_argument("--task", type=str, choices=["classification", "regression"], required=True,
                        help="Specify if this is a classification or regression task")
    parser.add_argument("--target-col", type=str, required=True, 
                        help="The target column name (e.g., 'GamePopularity' or 'RecommenderCount')")
    args = parser.parse_args()

    print(f"\n--- Loading model from {args.model_path} ---")
    with open(args.model_path, 'rb') as f:
        model = pickle.load(f)

    print(f"--- Loading and preprocessing test data from {args.test_data} ---")
    # Initialize your unified preprocessor
    preprocessor = Preprocessor(file_path=args.test_data, target_col=args.target_col)
    
    # Preprocess test data (do not drop problematic rows to maintain row count for predictions)
    df_processed = preprocessor.preprocess(drop_problematic=False)
    
    # Run the data through your feature selection preparation mapping
    X_test, y_true = preprocessor.prepare_for_feature_selection(df_processed)

    # Align columns: Ensure test data has the exact same features the model was trained on
    if hasattr(model, "feature_names_in_"):
        expected_features = list(model.feature_names_in_)
        
        # Add any missing features with default value 0 (happens if an unseen category wasn't encoded)
        missing_cols = set(expected_features) - set(X_test.columns)
        for col in missing_cols:
            X_test[col] = 0
            
        # Keep only the features the model expects, in the exact correct order
        X_test = X_test[expected_features]

    print("--- Generating predictions ---")
    y_pred = model.predict(X_test)

    # Save predictions to a CSV file
    output_df = pd.DataFrame({"Actual": y_true, "Predicted": y_pred})
    output_csv = f"test_predictions_{args.task}.csv"
    output_df.to_csv(output_csv, index=False)
    print(f"Predictions successfully saved to {output_csv}\n")

    # Evaluate the model and show required metrics
    print("=== Evaluation Metrics ===")
    if args.task == "classification":
        acc = accuracy_score(y_true, y_pred)
        f1_w = f1_score(y_true, y_pred, average="weighted")
        print(f"Classification Accuracy: {acc:.4f}")
        print(f"Weighted F1 Score:       {f1_w:.4f}\n")
        print("Classification Report:")
        print(classification_report(y_true, y_pred, zero_division=0))
        
    elif args.task == "regression":
        r2 = r2_score(y_true, y_pred)
        mse = mean_squared_error(y_true, y_pred)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(y_true, y_pred)
        print(f"R2 Score:                    {r2:.4f}")
        print(f"Root Mean Squared Error:     {rmse:.4f}")
        print(f"Mean Absolute Error (MAE):   {mae:.4f}")

if __name__ == "__main__":
    main()