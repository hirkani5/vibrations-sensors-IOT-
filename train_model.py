
from pathlib import Path
import json
import warnings

import joblib
import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
)
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent
INPUT_FILE = ROOT / "outputs" / "bearing_features.csv"
OUTPUT_DIR = ROOT / "outputs"
MODEL_DIR = ROOT / "models"

TARGET = "condition"
GROUP = "source_file"
RANDOM_STATE = 42

# Only these 18 measured signal features may enter the models.
FEATURE_COLUMNS = [
    "mean",
    "std",
    "variance",
    "rms",
    "peak",
    "peak_to_peak",
    "mean_absolute",
    "crest_factor",
    "shape_factor",
    "impulse_factor",
    "skewness",
    "kurtosis",
    "dominant_frequency",
    "spectral_centroid",
    "spectral_spread",
    "spectral_entropy",
    "low_band_power",
    "high_band_power",
]


def build_models():
    return {
        "Logistic Regression": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(
                max_iter=3000,
                class_weight="balanced",
                random_state=RANDOM_STATE,
            )),
        ]),
        "Decision Tree": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", DecisionTreeClassifier(
                max_depth=5,
                min_samples_leaf=2,
                class_weight="balanced",
                random_state=RANDOM_STATE,
            )),
        ]),
        "Random Forest": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", RandomForestClassifier(
                n_estimators=200,
                max_depth=8,
                min_samples_leaf=2,
                class_weight="balanced",
                random_state=RANDOM_STATE,
                n_jobs=-1,
            )),
        ]),
    }


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Feature dataset not found: {INPUT_FILE}\n"
            "Run extract_features.py first."
        )

    df = pd.read_csv(INPUT_FILE)

    required = {TARGET, GROUP, *FEATURE_COLUMNS}
    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            "The feature CSV is missing required columns: "
            f"{sorted(missing)}\n"
            "Check extract_features.py and regenerate "
            "outputs/bearing_features.csv."
        )

    # Remove invalid numeric values before training.
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna(subset=[TARGET, GROUP]).reset_index(drop=True)

    # Explicit selection prevents metadata from becoming predictors.
    X = df[FEATURE_COLUMNS].copy()
    y = df[TARGET].astype(str)
    groups = df[GROUP].astype(str)

    # Check whether each recording has only one condition label.
    labels_per_recording = df.groupby(GROUP)[TARGET].nunique()

    if (labels_per_recording > 1).any():
        bad = labels_per_recording[
            labels_per_recording > 1
        ].index.tolist()
        raise ValueError(
            f"Recordings have inconsistent labels: {bad}"
        )

    class_recordings = df.groupby(TARGET)[GROUP].nunique()

    print("=" * 60)
    print("BEARING CONDITION CLASSIFICATION")
    print("=" * 60)
    print("Windows:", len(df))
    print("Signal features:", len(FEATURE_COLUMNS))
    print("Feature names:", ", ".join(FEATURE_COLUMNS))
    print("Classes:", sorted(y.unique()))
    print("Independent recordings:", groups.nunique())

    print("\nWindows per class:")
    print(y.value_counts().sort_index().to_string())

    print("\nRecordings per class:")
    print(class_recordings.sort_index().to_string())

    if class_recordings.min() < 2:
        raise ValueError(
            "Every class needs at least two recordings "
            "for held-out-recording evaluation."
        )

    models = build_models()
    logo = LeaveOneGroupOut()

    result_rows = []
    prediction_rows = []
    summaries = {}

    for model_name, model in models.items():
        print("\n" + "-" * 60)
        print(model_name)

        fold_scores = []
        y_true_all = []
        y_pred_all = []

        for fold, (train_idx, test_idx) in enumerate(
            logo.split(X, y, groups), start=1
        ):
            X_train = X.iloc[train_idx]
            X_test = X.iloc[test_idx]
            y_train = y.iloc[train_idx]
            y_test = y.iloc[test_idx]
            train_groups = set(groups.iloc[train_idx])
            test_groups = set(groups.iloc[test_idx])

            if train_groups & test_groups:
                raise RuntimeError(
                    "Recording leakage detected between train and test."
                )

            held_out = groups.iloc[test_idx].iloc[0]

            if set(y_train.unique()) != set(y.unique()):
                print(
                    f"Skipping fold {fold}: training set "
                    "does not contain every class."
                )
                continue

            fitted = clone(model)
            fitted.fit(X_train, y_train)
            pred = fitted.predict(X_test)

            accuracy = accuracy_score(y_test, pred)
            balanced = balanced_accuracy_score(y_test, pred)
            macro_f1 = f1_score(
                y_test, pred, average="macro", zero_division=0
            )

            fold_scores.append({
                "model": model_name,
                "fold": fold,
                "held_out_recording": held_out,
                "test_windows": len(test_idx),
                "accuracy": accuracy,
                "balanced_accuracy": balanced,
                "macro_f1": macro_f1,
            })

            y_true_all.extend(y_test.tolist())
            y_pred_all.extend(pred.tolist())

            for actual, predicted in zip(y_test, pred):
                prediction_rows.append({
                    "model": model_name,
                    "source_file": held_out,
                    "actual_label": actual,
                    "predicted_label": predicted,
                })

            print(
                f"Fold {fold:02d} | {held_out} | "
                f"accuracy={accuracy:.3f} | "
                f"balanced_accuracy={balanced:.3f} | "
                f"macro_F1={macro_f1:.3f}"
            )

        if not fold_scores:
            continue

        result_rows.extend(fold_scores)

        summaries[model_name] = {
            "model": model_name,
            "valid_folds": len(fold_scores),
            "mean_accuracy": float(np.mean([
                r["accuracy"] for r in fold_scores
            ])),
            "mean_balanced_accuracy": float(np.mean([
                r["balanced_accuracy"] for r in fold_scores
            ])),
            "mean_macro_f1": float(np.mean([
                r["macro_f1"] for r in fold_scores
            ])),
            "pooled_macro_f1": float(f1_score(
                y_true_all,
                y_pred_all,
                average="macro",
                zero_division=0,
            )),
        }

        print(
            "Mean grouped macro-F1:",
            f"{summaries[model_name]['mean_macro_f1']:.3f}",
        )

    if not summaries:
        raise RuntimeError("No valid cross-validation results.")

    fold_file = OUTPUT_DIR / "model_cv_results.csv"
    pd.DataFrame(result_rows).to_csv(fold_file, index=False)

    prediction_file = OUTPUT_DIR / "model_cv_predictions.csv"
    pd.DataFrame(prediction_rows).to_csv(
        prediction_file, index=False
    )

    summary_df = pd.DataFrame(list(summaries.values()))
    summary_df = summary_df.sort_values(
        ["mean_macro_f1", "mean_balanced_accuracy"],
        ascending=False,
    ).reset_index(drop=True)

    comparison_file = OUTPUT_DIR / "model_comparison.csv"
    summary_df.to_csv(comparison_file, index=False)

    # This selects the top model using the same CV results, so the
    # selected score is exploratory rather than an unbiased final estimate.
    best_name = summary_df.iloc[0]["model"]
    best_model = clone(models[best_name])
    best_model.fit(X, y)

    model_path = MODEL_DIR / "bearing_condition_model.joblib"
    joblib.dump({
        "model": best_model,
        "model_name": best_name,
        "feature_columns": FEATURE_COLUMNS,
        "classes": sorted(y.unique()),
        "training_recordings": sorted(groups.unique()),
        "evaluation_note": (
            "Leave-one-recording-out cross-validation. "
            "Recordings originate from the same CWRU benchmark. "
            "Results do not establish generalization to new machines "
            "or operating conditions."
        ),
    }, model_path)

    summary_json = OUTPUT_DIR / "training_summary.json"
    with summary_json.open("w", encoding="utf-8") as f:
        json.dump({
            "windows": int(len(df)),
            "feature_count": len(FEATURE_COLUMNS),
            "features": FEATURE_COLUMNS,
            "classes": sorted(y.unique()),
            "recordings": sorted(groups.unique()),
            "selected_model": best_name,
            "results": summaries,
            "evaluation": "Leave-one-recording-out cross-validation",
            "limitations": [
                "Only 16 recordings are available.",
                "All recordings come from the CWRU benchmark.",
                "Sampling rates must be correct during feature extraction.",
                "Windows from the same recording are not independent.",
                "The selected model's CV score is not an independent "
                "final test estimate.",
            ],
        }, f, indent=2)

    print("\n" + "=" * 60)
    print("MODEL COMPARISON")
    print("=" * 60)
    print(summary_df.to_string(index=False))
    print("\nSaved:", fold_file)
    print("Saved:", prediction_file)
    print("Saved:", comparison_file)
    print("Saved:", summary_json)
    print("Saved model:", model_path)
    print("\nTraining completed.")


if __name__ == "__main__":
    main()
