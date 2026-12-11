"""Run config-driven model comparisons on the labelled Queens sales table.

Development runs use expanding monthly folds from January through June 2025.
The separate holdout command scores July-December once and saves the selected
model, metadata, drift metrics, permutation importance, and an example.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.inspection import permutation_importance
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GridSearchCV, PredefinedSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = ROOT / "app" / "output" / "labelled_2025.csv"
CONFIG_DIR = ROOT / "app" / "configs"
OUTPUT_DIR = ROOT / "app" / "output"

CATEGORICAL = ["zipcode", "bldgclass"]
NUMERIC = ["lotarea", "bldgarea", "numfloors", "building_age"]


def load_config(path: str | Path) -> dict[str, Any]:
    """Read one JSON experiment configuration."""
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def make_preprocessor(scale_numeric: bool) -> ColumnTransformer:
    """Build fold-fitted imputers, optional numeric scaling, and one-hot encoding."""
    numeric_steps: list[Any] = [
        ("impute", SimpleImputer(strategy="median", add_indicator=True)),
    ]
    if scale_numeric:
        numeric_steps.append(("scale", StandardScaler()))
    numeric_pipeline = Pipeline(numeric_steps)
    categorical_pipeline = Pipeline(
        [
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        [
            ("numeric", numeric_pipeline, NUMERIC),
            ("categorical", categorical_pipeline, CATEGORICAL),
        ]
    )


def make_estimator(config: dict[str, Any]) -> Any:
    """Create the configured benchmark or classifier with its fixed parameters."""
    model = config["model"]
    params = config.get("fixed_params", {})
    if model == "dummy":
        return DummyClassifier(strategy="most_frequent")
    if model == "logistic":
        return LogisticRegression(max_iter=2_000, random_state=42, **params)
    if model == "random_forest":
        return RandomForestClassifier(
            random_state=42,
            n_jobs=-1,
            **params,
        )
    raise ValueError(f"Unsupported model: {model}")


def make_pipeline(config: dict[str, Any]) -> Pipeline:
    """Combine the model-appropriate preprocessing and estimator."""
    model = config["model"]
    scale_numeric = model == "logistic"
    return Pipeline(
        [
            ("preprocess", make_preprocessor(scale_numeric)),
            ("model", make_estimator(config)),
        ]
    )


def development_folds(development: pd.DataFrame) -> tuple[np.ndarray, PredefinedSplit]:
    """Define April, May, and June as expanding-window validation folds."""
    months = development["sale_date"].dt.month
    test_fold = np.full(len(development), -1, dtype=int)
    test_fold[months == 4] = 0
    test_fold[months == 5] = 1
    test_fold[months == 6] = 2
    if set(test_fold[test_fold >= 0]) != {0, 1, 2}:
        raise ValueError("Development data does not contain April, May, and June")
    return test_fold, PredefinedSplit(test_fold)


def run_development(input_csv: str | Path, config_path: str | Path) -> dict[str, Any]:
    """Tune/evaluate one config on Jan–Jun and save its CV result and search."""
    config = load_config(config_path)
    labelled = pd.read_csv(input_csv, parse_dates=["sale_date"])
    development = labelled[labelled["sale_date"] < "2025-07-01"].copy()
    X = development[CATEGORICAL + NUMERIC]
    y = development["label"].to_numpy()

    test_fold, predefined_cv = development_folds(development)
    pipeline = make_pipeline(config)
    grid = config.get("param_grid")
    search_prefix = "model__"
    if config["model"] == "dummy" or not grid:
        search = GridSearchCV(
            pipeline,
            param_grid={},
            cv=predefined_cv,
            scoring="balanced_accuracy",
            refit=True,
            n_jobs=-1,
        )
    else:
        param_grid = {search_prefix + key: values for key, values in grid.items()}
        search = GridSearchCV(
            pipeline,
            param_grid=param_grid,
            cv=predefined_cv,
            scoring="balanced_accuracy",
            refit=True,
            n_jobs=-1,
        )

    search.fit(X, y)
    cv_scores = search.cv_results_
    mean_scores = cv_scores["mean_test_score"]
    best_index = int(np.argmax(mean_scores))
    result = {
        "config": config["name"],
        "model": config["model"],
        "primary_metric": "balanced_accuracy",
        "cv_mean_balanced_accuracy": float(search.cv_results_["mean_test_score"][best_index]),
        "cv_fold_scores": [
            float(search.cv_results_[f"split{i}_test_score"][best_index])
            for i in range(3)
        ],
        "best_params": search.best_params_,
        "development_rows": int(len(development)),
        "development_positive_share": float(y.mean()),
    }

    output = OUTPUT_DIR / "results"
    output.mkdir(parents=True, exist_ok=True)
    result_path = output / f"{config['name']}.json"
    with open(result_path, "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)

    model_dir = OUTPUT_DIR / "cv_models"
    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(search, model_dir / f"{config['name']}.joblib")
    return result


def psi(expected: pd.Series, actual: pd.Series, bins: int = 10) -> float:
    """Measure numeric feature drift using expected-value quantile bins."""
    expected = pd.to_numeric(expected, errors="coerce").dropna()
    actual = pd.to_numeric(actual, errors="coerce").dropna()
    if expected.empty or actual.empty:
        return float("nan")
    quantiles = expected.quantile(np.linspace(0, 1, bins + 1)).to_numpy()
    quantiles = np.unique(quantiles)
    if len(quantiles) < 2:
        return 0.0
    expected_counts = np.histogram(expected, bins=quantiles)[0]
    actual_counts = np.histogram(actual, bins=quantiles)[0]
    expected_share = expected_counts / max(expected_counts.sum(), 1)
    actual_share = actual_counts / max(actual_counts.sum(), 1)
    expected_share = np.clip(expected_share, 1e-6, None)
    actual_share = np.clip(actual_share, 1e-6, None)
    return float(np.sum((actual_share - expected_share) * np.log(actual_share / expected_share)))


def choose_fold_model(search: GridSearchCV, X: pd.DataFrame, y: np.ndarray, fold: int) -> Pipeline:
    months = X["_month"]
    if fold == 0:
        train_mask = months == 1
        test_mask = months == 4
    elif fold == 1:
        train_mask = months.isin([1, 2, 3, 4])
        test_mask = months == 5
    else:
        train_mask = months.isin([1, 2, 3, 4, 5])
        test_mask = months == 6
    model = clone(search.best_estimator_)
    model.fit(X[train_mask][CATEGORICAL + NUMERIC], y[train_mask])
    return model


def final_holdout(input_csv: str | Path, config_name: str) -> dict[str, Any]:
    """Score one chosen config on Jul–Dec and write the A5 handoff artifacts."""
    config_path = CONFIG_DIR / f"{config_name}.json"
    config = load_config(config_path)
    search = joblib.load(OUTPUT_DIR / "cv_models" / f"{config_name}.joblib")
    labelled = pd.read_csv(input_csv, parse_dates=["sale_date"])
    development = labelled[labelled["sale_date"] < "2025-07-01"].copy()
    holdout = labelled[labelled["sale_date"] >= "2025-07-01"].copy()
    X_dev = development[CATEGORICAL + NUMERIC]
    y_dev = development["label"].to_numpy()
    X_holdout = holdout[CATEGORICAL + NUMERIC]
    y_holdout = holdout["label"].to_numpy()

    chosen = search.best_estimator_
    predictions = chosen.predict(X_holdout)
    holdout_score = balanced_accuracy_score(y_holdout, predictions)

    dev_predictions = chosen.predict(X_dev)
    predicted_class_share_dev = float(dev_predictions.mean())
    predicted_class_share_holdout = float(predictions.mean())

    psi_values = {
        feature: psi(development[feature], holdout[feature])
        for feature in ["lotarea", "bldgarea", "numfloors"]
    }

    development_with_month = X_dev.copy()
    development_with_month["_month"] = development["sale_date"].dt.month.to_numpy()
    y_dev_array = y_dev
    importance_rows = []
    fold_masks = [
        (development["sale_date"].dt.month <= 3, development["sale_date"].dt.month == 4),
        (development["sale_date"].dt.month <= 4, development["sale_date"].dt.month == 5),
        (development["sale_date"].dt.month <= 5, development["sale_date"].dt.month == 6),
    ]
    for train_mask, test_mask in fold_masks:
        fold_model = clone(search.best_estimator_)
        fold_model.fit(X_dev[train_mask], y_dev_array[train_mask])
        importance = permutation_importance(
            fold_model,
            X_dev[test_mask],
            y_dev_array[test_mask],
            scoring="balanced_accuracy",
            n_repeats=5,
            random_state=42,
        )
        importance_rows.append(importance.importances_mean)
    mean_importance = np.mean(importance_rows, axis=0)
    std_importance = np.std(importance_rows, axis=0)
    permutation = [
        {
            "feature": feature,
            "mean_importance": float(mean_importance[index]),
            "std_importance": float(std_importance[index]),
        }
        for index, feature in enumerate(CATEGORICAL + NUMERIC)
    ]
    permutation.sort(key=lambda item: item["mean_importance"], reverse=True)

    result = {
        "config": config_name,
        "model": config["model"],
        "holdout_score": float(holdout_score),
        "holdout_rows": int(len(holdout)),
        "holdout_positive_share": float(y_holdout.mean()),
        "development_positive_share": float(y_dev.mean()),
        "predicted_class_share_development": predicted_class_share_dev,
        "predicted_class_share_holdout": predicted_class_share_holdout,
        "psi": psi_values,
        "permutation_importance": permutation,
        "holdout_scored_once": True,
        "best_params": search.best_params_,
    }

    metadata = {
        "model_version": "1.0",
        "training_date_range": ["2025-01-01", "2025-06-30"],
        "pluto_version": "24v2",
        "feature_list": CATEGORICAL + NUMERIC,
        "decision_threshold": "standard",
        "config": config_name,
        "holdout_score": float(holdout_score),
    }
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(chosen, OUTPUT_DIR / "chosen_model.joblib")
    with open(OUTPUT_DIR / "model_metadata.json", "w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)
    with open(OUTPUT_DIR / "final_holdout.json", "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)

    example = holdout.iloc[[0]].copy()
    example_features = example[CATEGORICAL + NUMERIC]
    example_prediction = chosen.predict(example_features)[0]
    raw_features = {}
    for feature in CATEGORICAL + NUMERIC:
        value = example_features.iloc[0][feature]
        if pd.isna(value):
            raw_features[feature] = None
        elif feature in CATEGORICAL:
            raw_features[feature] = str(value)
        else:
            raw_features[feature] = float(value)
    example_record = {
        "raw_inputs": {
            "bbl": int(example.iloc[0]["bbl"]),
            "address": str(example.iloc[0]["address"]),
            "zipcode": str(example.iloc[0]["zipcode"]),
            "proposed_sale_date": str(example.iloc[0]["sale_date"].date()),
        },
        "features": raw_features,
        "prediction": int(example_prediction),
    }
    with open(OUTPUT_DIR / "saved_example.json", "w", encoding="utf-8") as handle:
        json.dump(example_record, handle, indent=2)
    return result


def main() -> None:
    """Run one development config or the separate final-holdout command."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default=str(DEFAULT_INPUT))
    parser.add_argument("--config")
    parser.add_argument("--holdout-config")
    args = parser.parse_args()

    if args.config:
        print(json.dumps(run_development(args.input, args.config), indent=2))
        return
    if args.holdout_config:
        print(json.dumps(final_holdout(args.input, args.holdout_config), indent=2))
        return
    raise SystemExit("Use --config <path> or --holdout-config <config-name>")


if __name__ == "__main__":
    main()
