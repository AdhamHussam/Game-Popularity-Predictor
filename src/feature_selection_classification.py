import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split

from preprocessing import Preprocessor


class FeatureSelector:
    """
    Simple milestone2 feature-selection pipeline:
    1) preprocess using the shared Preprocessor
    2) train a baseline classifier
    3) rank features by model importance
    4) save top-k dataset for downstream training
    """

    def __init__(self, file_path, target_col="GamePopularity", random_state=42):
        self.file_path = file_path
        self.target_col = target_col
        self.random_state = random_state
        self.preprocessor = Preprocessor(file_path=file_path, target_col=target_col)

    def run(self, top_k=20, test_size=0.2, output_dir="milestone2"):
        df_processed = self.preprocessor.preprocess(drop_problematic=False)
        X, y = self.preprocessor.prepare_for_feature_selection(df_processed)

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=test_size,
            random_state=self.random_state,
            stratify=y,
        )

        model = RandomForestClassifier(
            n_estimators=400,
            random_state=self.random_state,
            class_weight="balanced_subsample",
            n_jobs=-1,
        )
        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)
        metrics = {
            "accuracy": accuracy_score(y_test, y_pred),
            "f1_weighted": f1_score(y_test, y_pred, average="weighted"),
        }

        importance = pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=False)
        selected_features = importance.head(top_k).index.tolist()
        df_topk = df_processed[selected_features + [self.target_col]].copy()

        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        topk_path = out_dir / f"train_data_top{top_k}_classification.csv"
        importance_path = out_dir / f"feature_importance_top{top_k}.csv"
        report_path = out_dir / f"baseline_report_top{top_k}.txt"

        df_topk.to_csv(topk_path, index=False)
        importance.to_csv(importance_path, header=["importance"])

        with report_path.open("w", encoding="utf-8") as f:
            f.write("Baseline model: RandomForestClassifier\n")
            f.write(f"Target: {self.target_col}\n")
            f.write(f"Top-k: {top_k}\n")
            f.write(f"Accuracy: {metrics['accuracy']:.4f}\n")
            f.write(f"Weighted F1: {metrics['f1_weighted']:.4f}\n\n")
            f.write("Classification report:\n")
            f.write(classification_report(y_test, y_pred))
            f.write("\nTop selected features:\n")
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
    parser = argparse.ArgumentParser(description="Milestone2 simple feature selection pipeline")
    parser.add_argument(
        "--file-path",
        type=str,
        default="Milestone 2 Updated Datasets/Datasets train splits/Online Games Popularity Predcition/train_data.csv",
        help="Path to training CSV file",
    )
    parser.add_argument("--target-col", type=str, default="GamePopularity", help="Classification target column")
    parser.add_argument("--top-k", type=int, default=20, help="Number of top features to keep")
    parser.add_argument("--test-size", type=float, default=0.2, help="Test split ratio")
    parser.add_argument("--output-dir", type=str, default="milestone2", help="Output folder")
    parser.add_argument("--random-state", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    selector = FeatureSelector(
        file_path=args.file_path,
        target_col=args.target_col,
        random_state=args.random_state,
    )
    results = selector.run(
        top_k=args.top_k,
        test_size=args.test_size,
        output_dir=args.output_dir,
    )

    print("Feature selection complete.")
    print(f"Accuracy: {results['metrics']['accuracy']:.4f}")
    print(f"Weighted F1: {results['metrics']['f1_weighted']:.4f}")
    print("Selected features:")
    for i, feat in enumerate(results["selected_features"], start=1):
        print(f"{i}. {feat}")
    print(f"Saved top-k dataset: {results['topk_path']}")
    print(f"Saved feature importances: {results['importance_path']}")
    print(f"Saved baseline report: {results['report_path']}")


if __name__ == "__main__":
    main()
