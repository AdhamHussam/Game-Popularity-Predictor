import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from preprocessing import Preprocessor


def build_models(random_state):
    """
    Five models with >=3 different architectures for CLASSIFICATION:
    - linear model
    - kernel model
    - instance-based model
    - bagging tree ensemble
    - boosting tree ensemble
    """
    return {
        "logistic_regression": (
            Pipeline(
                [
                    ("scaler", StandardScaler()),
                    (
                        "model",
                        LogisticRegression(
                            max_iter=5000,
                            class_weight="balanced",
                            random_state=random_state,
                        ),
                    ),
                ]
            ),
            {
                "model__C": np.logspace(-3, 2, 12),
                "model__solver": ["lbfgs", "saga"],
            },
        ),
        "svm_rbf": (
            Pipeline(
                [
                    ("scaler", StandardScaler()),
                    (
                        "model",
                        SVC(
                            kernel="rbf",
                            class_weight="balanced",
                            probability=False,
                            random_state=random_state,
                        ),
                    ),
                ]
            ),
            {
                "model__C": np.logspace(-2, 2, 10),
                "model__gamma": ["scale", "auto", 0.001, 0.01, 0.1],
            },
        ),
        "knn": (
            Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("model", KNeighborsClassifier()),
                ]
            ),
            {
                "model__n_neighbors": [3, 5, 7, 9, 11, 15, 21],
                "model__weights": ["uniform", "distance"],
                "model__p": [1, 2],
            },
        ),
        "random_forest": (
            RandomForestClassifier(
                random_state=random_state,
                class_weight="balanced_subsample",
                n_jobs=-1,
            ),
            {
                "n_estimators": [200, 400, 700],
                "max_depth": [None, 10, 20, 35],
                "min_samples_split": [2, 5, 10],
                "min_samples_leaf": [1, 2, 4],
                "max_features": ["sqrt", "log2", None],
            },
        ),
        "hist_gradient_boosting": (
            HistGradientBoostingClassifier(
                random_state=random_state,
            ),
            {
                "learning_rate": [0.01, 0.03, 0.05, 0.1],
                "max_depth": [None, 5, 10, 20],
                "max_iter": [150, 250, 400],
                "min_samples_leaf": [20, 40, 80],
                "l2_regularization": [0.0, 0.01, 0.1, 1.0],
            },
        ),
    }


def load_selected_features(feature_file, target_col, top_k):
    importance_df = pd.read_csv(feature_file)
    feature_col = importance_df.columns[0]
    selected = [str(v) for v in importance_df[feature_col].dropna().tolist()]
    selected = [c for c in selected if c != target_col]
    if top_k is not None:
        selected = selected[:top_k]
    return selected


def prepare_data(data_path, target_col, feature_file=None, top_k=None):
    preprocessor = Preprocessor(file_path=data_path, target_col=target_col)
    df_processed = preprocessor.preprocess(drop_problematic=False)
    X_all, y = preprocessor.prepare_for_feature_selection(df_processed)

    if feature_file:
        requested_features = load_selected_features(feature_file, target_col, top_k=top_k)
    else:
        requested_features = list(X_all.columns)
        if top_k is not None:
            requested_features = requested_features[:top_k]

    selected_features = [c for c in requested_features if c in X_all.columns]
    X = X_all[selected_features].copy()
    return X, y, selected_features


def train_and_tune(
    data_path,
    target_col,
    output_dir,
    feature_file=None,
    top_k=None,
    test_size=0.2,
    random_state=42,
    n_iter=20,
    cv_folds=3,
):
    X, y, selected_features = prepare_data(
        data_path=data_path,
        target_col=target_col,
        feature_file=feature_file,
        top_k=top_k,
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
    models = build_models(random_state=random_state)

    rows = []
    report_text = []
    tuning_details = {}

    # Track the best overall model to save it later
    best_overall_model = None
    best_overall_score = -1

    for model_name, (base_model, param_dist) in models.items():
        search = RandomizedSearchCV(
            estimator=base_model,
            param_distributions=param_dist,
            n_iter=n_iter,
            scoring="f1_weighted",
            n_jobs=-1,
            cv=cv,
            random_state=random_state,
            verbose=0,
        )
        search.fit(X_train, y_train)

        best_model = search.best_estimator_
        y_pred = best_model.predict(X_test)

        acc = accuracy_score(y_test, y_pred)
        f1_w = f1_score(y_test, y_pred, average="weighted")
        f1_m = f1_score(y_test, y_pred, average="macro")

        # Update absolute best model if this one is better
        if search.best_score_ > best_overall_score:
            best_overall_score = search.best_score_
            best_overall_model = search.best_estimator_

        rows.append(
            {
                "model": model_name,
                "accuracy": acc,
                "f1_weighted": f1_w,
                "f1_macro": f1_m,
                "best_cv_score_f1_weighted": search.best_score_,
            }
        )

        tuning_details[model_name] = {
            "best_cv_score_f1_weighted": float(search.best_score_),
            "best_params": search.best_params_,
        }

        report_text.append(f"=== {model_name} ===")
        report_text.append(f"Best CV f1_weighted: {search.best_score_:.4f}")
        report_text.append(f"Test accuracy: {acc:.4f}")
        report_text.append(f"Test f1_weighted: {f1_w:.4f}")
        report_text.append(f"Test f1_macro: {f1_m:.4f}")
        report_text.append(f"Best params: {search.best_params_}")
        report_text.append("Classification report:")
        report_text.append(classification_report(y_test, y_pred, zero_division=0))
        report_text.append("")

    results_df = pd.DataFrame(rows).sort_values(by="f1_weighted", ascending=False).reset_index(drop=True)

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Save the absolutely best model for the test script
    models_dir = Path("models")
    models_dir.mkdir(parents=True, exist_ok=True)
    best_model_path = models_dir / "best_classification_model.pkl"
    with open(best_model_path, 'wb') as f:
        pickle.dump(best_overall_model, f)

    results_path = out_dir / "model_tuning_results_classification.csv"
    tuning_path = out_dir / "tuning_details_classification.json"
    report_path = out_dir / "model_reports_classification.txt"
    features_path = out_dir / "selected_features_used_classification.txt"

    results_df.to_csv(results_path, index=False)
    with tuning_path.open("w", encoding="utf-8") as f:
        json.dump(tuning_details, f, indent=2)
    with report_path.open("w", encoding="utf-8") as f:
        f.write("Milestone 2 Classification model tuning reports\n")
        f.write(f"Target: {target_col}\n")
        f.write(f"Train rows: {len(X_train)}, Test rows: {len(X_test)}\n")
        f.write(f"Selected feature count: {len(selected_features)}\n\n")
        f.write("\n".join(report_text))
        f.write(f"\nBest model saved to: {best_model_path}\n")
    with features_path.open("w", encoding="utf-8") as f:
        for i, feat in enumerate(selected_features, start=1):
            f.write(f"{i}. {feat}\n")

    return results_df, results_path, tuning_path, report_path, features_path


def main():
    parser = argparse.ArgumentParser(description="Train + tune 5 models for milestone 2 classification")
    parser.add_argument(
        "--data-path",
        type=str,
        default="data/milestone2_train.csv", # Keep this updated to your final structure
        help="Path to training CSV",
    )
    parser.add_argument("--target-col", type=str, default="GamePopularity", help="Classification target")
    parser.add_argument(
        "--feature-file",
        type=str,
        default="milestone2/feature_importance_top15.csv", # Point this to your feature selection output
        help="Feature ranking CSV from feature_selection_classification.py",
    )
    parser.add_argument("--top-k", type=int, default=15, help="How many ranked features to use")
    parser.add_argument("--test-size", type=float, default=0.2, help="Test split ratio")
    parser.add_argument("--n-iter", type=int, default=20, help="RandomizedSearch iterations per model")
    parser.add_argument("--cv-folds", type=int, default=3, help="Cross-validation folds")
    parser.add_argument("--random-state", type=int, default=42, help="Random seed")
    parser.add_argument("--output-dir", type=str, default="milestone2/training", help="Output directory")
    args = parser.parse_args()

    feature_file = args.feature_file if Path(args.feature_file).exists() else None

    results_df, results_path, tuning_path, report_path, features_path = train_and_tune(
        data_path=args.data_path,
        target_col=args.target_col,
        output_dir=args.output_dir,
        feature_file=feature_file,
        top_k=args.top_k,
        test_size=args.test_size,
        random_state=args.random_state,
        n_iter=args.n_iter,
        cv_folds=args.cv_folds,
    )

    print("Training + tuning complete.")
    print(f"Results table: {results_path}")
    print(f"Tuning details: {tuning_path}")
    print(f"Detailed reports: {report_path}")
    print(f"Features used: {features_path}")
    print("\nLeaderboard (sorted by test f1_weighted):")
    print(results_df.to_string(index=False))


if __name__ == "__main__":
    main()