
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.base import clone
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    f1_score,
    precision_score,
    recall_score,
)

ROOT = Path(__file__).resolve().parent
INPUT_FILE = ROOT / "outputs" / "bearing_features.csv"
OUTPUT_DIR = ROOT / "outputs"

TARGET = "condition"
GROUP = "source_file"
RANDOM_STATE = 42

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


def main():
    print("=" * 68)
    print("GROUPED BEARING MODEL EVALUATION")
    print("=" * 68)

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Dataset not found: {INPUT_FILE}"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(INPUT_FILE)
    required = {TARGET, GROUP, *FEATURE_COLUMNS}
    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}"
        )

    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna(subset=[TARGET, GROUP]).reset_index(drop=True)

    X = df[FEATURE_COLUMNS].copy()
    y = df[TARGET].astype(str)
    groups = df[GROUP].astype(str)

    class_names = sorted(y.unique())

    if groups.nunique() < 2:
        raise ValueError(
            "At least two separate recordings are required."
        )

    # Match the Random Forest configuration used in train_model.py.
    model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", RandomForestClassifier(
            n_estimators=200,
            max_depth=8,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )),
    ])

    logo = LeaveOneGroupOut()
    all_predictions = []
    fold_results = []

    print("Feature windows:", len(df))
    print("Recordings:", groups.nunique())
    print("Classes:", class_names)
    print("\nRunning leave-one-recording-out evaluation...\n")

    for fold, (train_idx, test_idx) in enumerate(
        logo.split(X, y, groups), start=1
    ):
        X_train = X.iloc[train_idx]
        X_test = X.iloc[test_idx]
        y_train = y.iloc[train_idx]
        y_test = y.iloc[test_idx]

        held_out_recordings = groups.iloc[test_idx].unique()

        if len(held_out_recordings) != 1:
            raise RuntimeError(
                "Expected exactly one held-out recording per fold."
            )

        held_out = held_out_recordings[0]

        if set(groups.iloc[train_idx]) & set(groups.iloc[test_idx]):
            raise RuntimeError("Recording leakage detected.")

        # The original training script skips folds whose training
        # set does not contain all classes.
        if set(y_train.unique()) != set(class_names):
            print(f"Skipping {held_out}: a class is absent from training.")
            continue

        fitted = clone(model)
        fitted.fit(X_train, y_train)
        predicted = fitted.predict(X_test)

        for actual, prediction in zip(y_test, predicted):
            all_predictions.append({
                "source_file": held_out,
                "actual_label": actual,
                "predicted_label": prediction,
            })

        fold_results.append({
            "held_out_recording": held_out,
            "test_windows": len(y_test),
            "accuracy": accuracy_score(y_test, predicted),
            "balanced_accuracy": balanced_accuracy_score(
                y_test, predicted
            ),
            "macro_f1": f1_score(
                y_test, predicted,
                labels=class_names,
                average="macro",
                zero_division=0,
            ),
        })

        print(
            f"{held_out:8} | windows={len(y_test):3} | "
            f"accuracy={accuracy_score(y_test, predicted):.3f} | "
            f"macro-F1={f1_score(y_test, predicted, labels=class_names, average='macro', zero_division=0):.3f}"
        )

    if not all_predictions:
        raise RuntimeError("No valid evaluation folds were completed.")

    predictions_df = pd.DataFrame(all_predictions)
    y_true = predictions_df["actual_label"]
    y_pred = predictions_df["predicted_label"]

    # Save per-window predictions and per-recording scores.
    predictions_path = OUTPUT_DIR / "independent_fold_predictions.csv"
    predictions_df.to_csv(predictions_path, index=False)

    folds_df = pd.DataFrame(fold_results)
    folds_path = OUTPUT_DIR / "recording_evaluation_metrics.csv"
    folds_df.to_csv(folds_path, index=False)

    # Overall metrics use all out-of-fold predictions.
    overall = {
        "evaluation_method": "Leave-One-Recording-Out cross-validation",
        "recordings_evaluated": int(
            predictions_df["source_file"].nunique()
        ),
        "windows_evaluated": int(len(predictions_df)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(
            balanced_accuracy_score(y_true, y_pred)
        ),
        "macro_precision": float(
            precision_score(
                y_true, y_pred, labels=class_names,
                average="macro", zero_division=0
            )
        ),
        "macro_recall": float(
            recall_score(
                y_true, y_pred, labels=class_names,
                average="macro", zero_division=0
            )
        ),
        "macro_f1": float(
            f1_score(
                y_true, y_pred, labels=class_names,
                average="macro", zero_division=0
            )
        ),
    }

    print("\n" + "=" * 68)
    print("OVERALL OUT-OF-FOLD METRICS")
    print("=" * 68)

    for key, value in overall.items():
        if isinstance(value, float):
            print(f"{key}: {value:.4f}")
        else:
            print(f"{key}: {value}")

    print("\nCLASSIFICATION REPORT")
    print(classification_report(
        y_true,
        y_pred,
        labels=class_names,
        zero_division=0,
    ))

    report = classification_report(
        y_true,
        y_pred,
        labels=class_names,
        output_dict=True,
        zero_division=0,
    )

    report_path = OUTPUT_DIR / "classification_report.csv"
    pd.DataFrame(report).transpose().to_csv(report_path)

    # Confusion matrix based on predictions from held-out recordings.
    cm = confusion_matrix(y_true, y_pred, labels=class_names)

    cm_path = OUTPUT_DIR / "recording_cv_confusion_matrix.png"

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=class_names,
    )
    display.plot(values_format="d", xticks_rotation=25)
    plt.title("Leave-One-Recording-Out Confusion Matrix")
    plt.tight_layout()
    plt.savefig(cm_path, dpi=200)
    plt.close()

    print("\nSaved evaluation outputs:")
    print(predictions_path)
    print(folds_path)
    print(report_path)
    print(cm_path)

    print(
        "\nInterpretation: these are out-of-fold predictions for "
        "recordings held out during each fold. They are more "
        "informative than evaluating the final saved model on its "
        "own training data, but all recordings still come from CWRU. "
        "They do not establish performance on other machines or "
        "operating conditions."
    )


if __name__ == "__main__":
    main()
