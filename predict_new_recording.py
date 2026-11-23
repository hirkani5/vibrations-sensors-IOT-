
from pathlib import Path
from math import gcd
import argparse

import joblib
import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.signal import resample_poly, welch


# =========================================================
# PROJECT CONFIGURATION
# =========================================================
BASE_DIR = Path(__file__).resolve().parent
MODEL_FILE = BASE_DIR / "models" / "bearing_condition_model.joblib"
OUTPUT_DIR = BASE_DIR / "outputs"

TARGET_FS = 12000
WINDOW_SECONDS = 1.0
WINDOW_SIZE = int(TARGET_FS * WINDOW_SECONDS)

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

EPSILON = 1e-12


# =========================================================
# SIGNAL LOADING
# =========================================================
def load_drive_end_signal(mat_path, signal_key=None):
    mat_data = loadmat(mat_path)

    if signal_key:
        if signal_key not in mat_data:
            available = [
                key for key in mat_data
                if key.endswith("_DE_time")
            ]
            raise KeyError(
                f"Signal '{signal_key}' not found. "
                f"Available drive-end signals: {available}"
            )
        selected_key = signal_key
    else:
        candidates = [
            key for key in mat_data
            if key.endswith("_DE_time")
            and not key.startswith("__")
        ]

        if len(candidates) != 1:
            raise ValueError(
                "Could not uniquely identify the drive-end signal. "
                f"Candidates: {candidates}. "
                "Rerun with --signal-key followed by the exact key."
            )

        selected_key = candidates[0]

    signal = np.asarray(
        mat_data[selected_key],
        dtype=np.float64
    ).ravel()

    if signal.size == 0:
        raise ValueError("The selected vibration signal is empty.")

    if not np.isfinite(signal).all():
        raise ValueError("The vibration signal contains NaN or infinity.")

    print("Selected signal:", selected_key)
    print("Original samples:", len(signal))

    return signal


# =========================================================
# RESAMPLING
# =========================================================
def resample_signal(signal, original_fs):
    if original_fs <= 0:
        raise ValueError("Sampling rate must be positive.")

    if original_fs == TARGET_FS:
        return signal.copy()

    divisor = gcd(original_fs, TARGET_FS)

    up = TARGET_FS // divisor
    down = original_fs // divisor

    return resample_poly(signal, up=up, down=down)


# =========================================================
# FEATURE EXTRACTION
# Matches extract_features.py
# =========================================================
def extract_features(signal, fs):
    x = np.asarray(signal, dtype=np.float64).ravel()

    if x.size == 0 or not np.isfinite(x).all():
        raise ValueError("Invalid signal window.")

    mean_value = np.mean(x)
    centered = x - mean_value

    variance = np.var(x)
    std = np.sqrt(variance)
    rms = np.sqrt(np.mean(x ** 2))

    abs_x = np.abs(x)
    mean_absolute = np.mean(abs_x)
    peak = np.max(abs_x)
    peak_to_peak = np.ptp(x)

    crest_factor = peak / (rms + EPSILON)
    shape_factor = rms / (mean_absolute + EPSILON)
    impulse_factor = peak / (mean_absolute + EPSILON)

    skewness = np.mean(
        (centered / (std + EPSILON)) ** 3
    )
    kurtosis = np.mean(
        (centered / (std + EPSILON)) ** 4
    )

    frequencies, power = welch(
        x,
        fs=fs,
        nperseg=min(4096, len(x)),
        scaling="density",
    )

    total_power = np.sum(power)

    if total_power <= EPSILON:
        dominant_frequency = 0.0
        spectral_centroid = 0.0
        spectral_spread = 0.0
        spectral_entropy = 0.0
    else:
        dominant_frequency = frequencies[np.argmax(power)]

        spectral_centroid = (
            np.sum(frequencies * power) / total_power
        )

        spectral_spread = np.sqrt(
            np.sum(
                ((frequencies - spectral_centroid) ** 2) * power
            ) / total_power
        )

        probability = power / total_power
        probability = probability[probability > 0]

        spectral_entropy = -np.sum(
            probability * np.log2(probability)
        )

    low_mask = frequencies < 1000
    high_mask = frequencies >= 1000

    low_band_power = (
        np.trapezoid(power[low_mask], frequencies[low_mask])
        if np.count_nonzero(low_mask) >= 2
        else 0.0
    )

    high_band_power = (
        np.trapezoid(power[high_mask], frequencies[high_mask])
        if np.count_nonzero(high_mask) >= 2
        else 0.0
    )

    return {
        "mean": mean_value,
        "std": std,
        "variance": variance,
        "rms": rms,
        "peak": peak,
        "peak_to_peak": peak_to_peak,
        "mean_absolute": mean_absolute,
        "crest_factor": crest_factor,
        "shape_factor": shape_factor,
        "impulse_factor": impulse_factor,
        "skewness": skewness,
        "kurtosis": kurtosis,
        "dominant_frequency": dominant_frequency,
        "spectral_centroid": spectral_centroid,
        "spectral_spread": spectral_spread,
        "spectral_entropy": spectral_entropy,
        "low_band_power": low_band_power,
        "high_band_power": high_band_power,
    }


# =========================================================
# PREDICTION
# =========================================================
def main():
    parser = argparse.ArgumentParser(
        description="Predict a bearing condition from a CWRU MAT file."
    )

    parser.add_argument(
        "mat_file",
        help="Path to the vibration .mat file"
    )

    parser.add_argument(
        "--sampling-rate",
        type=int,
        required=True,
        help="Original sampling rate in Hz, e.g. 12000 or 48000"
    )

    parser.add_argument(
        "--signal-key",
        default=None,
        help="Exact MAT variable name, if automatic selection is ambiguous"
    )

    args = parser.parse_args()

    mat_path = Path(args.mat_file).expanduser().resolve()

    if not mat_path.is_file():
        raise FileNotFoundError(f"MAT file not found: {mat_path}")

    if mat_path.suffix.lower() != ".mat":
        raise ValueError("Input file must have a .mat extension.")

    if not MODEL_FILE.is_file():
        raise FileNotFoundError(f"Model not found: {MODEL_FILE}")

    if args.sampling_rate <= 0:
        raise ValueError("Sampling rate must be a positive integer.")

    print("=" * 68)
    print("BEARING CONDITION PREDICTION")
    print("=" * 68)

    saved = joblib.load(MODEL_FILE)

    if not isinstance(saved, dict) or "model" not in saved:
        raise ValueError("Unexpected saved model structure.")

    model = saved["model"]
    feature_columns = saved.get("feature_columns")

    if feature_columns != FEATURE_COLUMNS:
        raise ValueError(
            "Saved model feature list does not match this script. "
            "Do not predict until the feature definitions are reconciled."
        )

    signal = load_drive_end_signal(
        mat_path,
        signal_key=args.signal_key
    )

    print("Original sampling rate:", args.sampling_rate, "Hz")

    signal = resample_signal(signal, args.sampling_rate)

    print("Target sampling rate:", TARGET_FS, "Hz")
    print("Resampled samples:", len(signal))

    number_of_windows = len(signal) // WINDOW_SIZE

    if number_of_windows == 0:
        raise ValueError(
            "The recording is shorter than one complete second "
            "after resampling. No prediction was generated."
        )

    rows = []

    for index in range(number_of_windows):
        start = index * WINDOW_SIZE
        window = signal[start:start + WINDOW_SIZE]

        features = extract_features(window, TARGET_FS)
        rows.append(features)

    X = pd.DataFrame(rows, columns=FEATURE_COLUMNS)

    predictions = model.predict(X)

    if not hasattr(model, "predict_proba"):
        raise TypeError("The saved model does not support predict_proba().")

    probabilities = model.predict_proba(X)
    model_classes = list(model.classes_)

    results = pd.DataFrame({
        "window_number": np.arange(1, number_of_windows + 1),
        "start_time_seconds": np.arange(number_of_windows)
        * WINDOW_SECONDS,
        "predicted_condition": predictions,
        "prediction_confidence": probabilities.max(axis=1),
    })

    for class_index, class_name in enumerate(model_classes):
        results[f"probability_{class_name}"] = probabilities[:, class_index]

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output_file = (
        OUTPUT_DIR / f"{mat_path.stem}_predictions.csv"
    )
    results.to_csv(output_file, index=False)

    overall_prediction = pd.Series(predictions).mode().iloc[0]
    overall_percentage = (
        np.mean(predictions == overall_prediction) * 100
    )

    print("\n" + "=" * 68)
    print("PREDICTION RESULTS")
    print("=" * 68)
    print("Recording:", mat_path.name)
    print("Complete one-second windows:", number_of_windows)
    print("Overall most frequent prediction:", overall_prediction)
    print(
        "Windows assigned to that condition:",
        f"{overall_percentage:.1f}%"
    )

    print("\nPredictions by window:")
    print(
        results[
            [
                "window_number",
                "start_time_seconds",
                "predicted_condition",
                "prediction_confidence",
            ]
        ].to_string(index=False)
    )

    print("\nSaved detailed predictions to:")
    print(output_file)

    print(
        "\nNote: prediction confidence is the model's estimated "
        "class probability, not a guarantee of correctness."
    )


if __name__ == "__main__":
    main()
