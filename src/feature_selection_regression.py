import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

from preprocessing import Preprocessor

class FeatureSelectorRegression:
    """
    Simple milestone 1 feature-selection pipeline:
    1) preprocess using the shared Preprocessor
    2) train a baseline regressor
    3) rank features by model importance
    4) save top-k dataset for downstream training
    """

    def __init__(self, file_path, target_col="RecommendationCount", random_state=42):
        self.file_path = file_path
        self.target_col = target_col
        self.random_state = random_state
        self.preprocessor = Preprocessor(file_path=file_path, target_col=target_col)

    def run(self, top_k=20, test_size=0.2, output_dir="milestone1"):
        df_processed = self.preprocessor.preprocess(drop_problematic=False)
        X, y = self.preprocessor.prepare_for_feature_selection(df_processed)

        # Removed stratify=y because this is regression
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=test_size,
            random_state=self.random_state
        )

        # Swapped to Regressor and removed class_weight
        model = RandomForestRegressor(
            n_estimators=400,
            random_state=self.random_state,
            n_jobs=-1,
        )
        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)
        
        # Swapped classification metrics for regression metrics
        mse = mean_squared_error(y_test, y_pred)
        metrics = {
            "mse": mse,
            "rmse": np.sqrt(mse),
            "mae": mean_absolute_error(y_test, y_pred),
            "r2": r2_score(y_test, y_pred)
        }

        importance = pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=False)
        selected_features = importance.head(top_k).index.tolist()
        df_topk = df_processed[selected_features + [self.target_col]].copy()

        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        topk_path = out_dir / f"train_data_top{top_k}_regression.csv"
        importance_path = out_dir / f"feature_importance_top{top_k}_regression.csv"
        report_path = out_dir / f"baseline_report_top{top_k}_regression.txt"

        df_topk.to_csv(topk_path, index=False)
        importance.to_csv(importance_path, header=["importance"])

        with report_path.open("w", encoding="utf-8") as f:
            f.write("Baseline model: RandomForestRegressor\n")
            f.write(f"Target: {self.target_col}\n")
            f.write(f"Top-k: {top_k}\n")
            f.write(f"R2 Score: {metrics['r2']:.4f}\n")
            f.write(f"Root Mean Squared Error (RMSE): {metrics['rmse']:.4f}\n")
            f.write(f"Mean Absolute Error (MAE): {metrics['mae']:.4f}\n\n")
            f.write("Top selected features:\n")
            for i, feat in enumerate(selected_features, start=1):
                f.write(f"{i}. {feat}\n")

        return {
            "metrics": metrics,
            "selected_features": selected_features,
            "topk_path": str(topk_path),
            "importance_path": str(importance_path),
            "report_path": str(report_path),
        }


def main():
    parser = argparse.ArgumentParser(description="Milestone 1 Regression feature selection pipeline")
    parser.add_argument(
        "--file-path",
        type=str,
        default="data/milestone1_train.csv", # Update this default path to match your data structure
        help="Path to training CSV file",
    )
    parser.add_argument("--target-col", type=str, default="RecommendationCount", help="Regression target column")
    parser.add_argument("--top-k", type=int, default=20, help="Number of top features to keep")
    parser.add_argument("--test-size", type=float, default=0.2, help="Test split ratio")
    parser.add_argument("--output-dir", type=str, default="milestone1", help="Output folder")
    parser.add_argument("--random-state", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    selector = FeatureSelectorRegression(
        file_path=args.file_path,
        target_col=args.target_col,
        random_state=args.random_state,
    )
    results = selector.run(
        top_k=args.top_k,
        test_size=args.test_size,
        output_dir=args.output_dir,
    )

    print("Regression Feature selection complete.")
    print(f"R2 Score: {results['metrics']['r2']:.4f}")
    print(f"RMSE: {results['metrics']['rmse']:.4f}")
    print("Selected features:")
    for i, feat in enumerate(results["selected_features"], start=1):
        print(f"{i}. {feat}")
    print(f"Saved top-k dataset: {results['topk_path']}")


if __name__ == "__main__":
    main()