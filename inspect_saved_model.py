
from pathlib import Path
import joblib

ROOT = Path(__file__).resolve().parent
MODEL_FILE = ROOT / "models" / "bearing_condition_model.joblib"

print("=" * 65)
print("SAVED MODEL STRUCTURE INSPECTION")
print("=" * 65)

if not MODEL_FILE.exists():
    raise FileNotFoundError(f"Model file not found: {MODEL_FILE}")

saved_object = joblib.load(MODEL_FILE)

print("\nTop-level object type:", type(saved_object).__name__)

if isinstance(saved_object, dict):
    print("\nDictionary keys:")

    for key, value in saved_object.items():
        print(f"\nKey: {key!r}")
        print("Value type:", type(value).__name__)

        if hasattr(value, "predict"):
            print("Predict method: AVAILABLE")

        if hasattr(value, "n_features_in_"):
            print("Expected feature count:", value.n_features_in_)

        if hasattr(value, "classes_"):
            print("Classes:", value.classes_)

        if isinstance(value, (list, tuple)):
            print("Number of items:", len(value))
            print("First items:", value[:5])

        if isinstance(value, dict):
            print("Nested keys:", list(value.keys()))

else:
    print("Has predict method:", hasattr(saved_object, "predict"))

print("\nInspection complete.")
