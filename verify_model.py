from pathlib import Path
import joblib
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parent

DATA_FILE = ROOT / "outputs" / "bearing_features.csv"
MODEL_FILE = ROOT / "models" / "bearing_condition_model.joblib"

print("=" * 70)
print("SAVED MODEL VERIFICATION")
print("=" * 70)

# --------------------------------------------------
# 1. CHECK FILES
# --------------------------------------------------
print("\n[1] FILE CHECK")

for file_path in [DATA_FILE, MODEL_FILE]:
    if not file_path.exists():
        raise FileNotFoundError(f"Required file missing: {file_path}")
    print(f"{file_path.name}: FOUND")

# --------------------------------------------------
# 2. LOAD DATA AND SAVED MODEL
# --------------------------------------------------
print("\n[2] LOAD FILES")

df = pd.read_csv(DATA_FILE)
saved_object = joblib.load(MODEL_FILE)

if not isinstance(saved_object, dict):
    raise TypeError("Expected the saved model to be a dictionary.")

required_keys = ["model", "feature_columns", "classes"]

for key in required_keys:
    if key not in saved_object:
        raise KeyError(f"Missing key in saved model: {key}")

model = saved_object["model"]
feature_columns = saved_object["feature_columns"]
saved_classes = saved_object["classes"]

print("Feature rows:", len(df))
print("Input features:", len(feature_columns))
print("Model type:", type(model).__name__)
print("Saved classes:", saved_classes)

if not hasattr(model, "predict"):
    raise TypeError("The stored model does not support prediction.")

# --------------------------------------------------
# 3. VERIFY INPUT FEATURES
# --------------------------------------------------
print("\n[3] INPUT COMPATIBILITY")

missing_features = [
    column for column in feature_columns
    if column not in df.columns
]

if missing_features:
    raise ValueError(
        f"Missing features from dataset: {missing_features}"
    )

X = df[feature_columns].copy()

if X.isnull().any().any():
    raise ValueError("Feature dataset contains missing values.")

if not np.isfinite(X.to_numpy(dtype=float)).all():
    raise ValueError("Feature dataset contains infinite values.")

expected_count = getattr(model, "n_features_in_", None)

if expected_count is not None and expected_count != len(feature_columns):
    raise ValueError(
        f"Model expects {expected_count} features, "
        f"but metadata lists {len(feature_columns)}."
    )

print("All required features are present.")
print("Feature order matches saved model metadata.")
print("Missing or infinite feature values: NONE")

# --------------------------------------------------
# 4. TEST PREDICTIONS
# --------------------------------------------------
print("\n[4] PREDICTION TEST")

predictions = model.predict(X)

if len(predictions) != len(df):
    raise ValueError("Prediction count does not match input row count.")

if not set(predictions).issubset(set(saved_classes)):
    raise ValueError("Predictions contain unexpected class labels.")

print("Prediction test: PASSED")
print("Total predictions:", len(predictions))

print("\nPredicted condition counts:")
print(pd.Series(predictions).value_counts().sort_index())

# --------------------------------------------------
# 5. TEST PREDICTION PROBABILITIES
# --------------------------------------------------
print("\n[5] PROBABILITY TEST")

if hasattr(model, "predict_proba"):
    probabilities = model.predict_proba(X)

    if probabilities.shape != (len(df), len(saved_classes)):
        raise ValueError(
            "Probability output dimensions do not match "
            "the number of rows and saved classes."
        )

    if not np.isfinite(probabilities).all():
        raise ValueError("Probabilities contain invalid values.")

    if not np.allclose(probabilities.sum(axis=1), 1.0):
        raise ValueError("Prediction probabilities do not sum to 1.")

    print("Probability test: PASSED")
    print("Probability output shape:", probabilities.shape)
else:
    print("Model does not support predict_proba().")

# --------------------------------------------------
# 6. SAVE VERIFICATION RESULTS
# --------------------------------------------------
print("\n[6] SAVE RESULTS")

results = df[
    [
        column for column in
        ["source_file", "condition", "window_start_sample"]
        if column in df.columns
    ]
].copy()

results["predicted_condition"] = predictions
results["prediction_correct"] = (
    results["condition"].astype(str).str.casefold()
    == results["predicted_condition"].astype(str).str.casefold()
)

output_file = ROOT / "outputs" / "model_verification_predictions.csv"
results.to_csv(output_file, index=False)

print("Results saved to:", output_file)
print("Verification accuracy against dataset labels:",
      f"{results['prediction_correct'].mean():.4f}")

print("\n" + "=" * 70)
print("MODEL VERIFICATION COMPLETED")
print("=" * 70)