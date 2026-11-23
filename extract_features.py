
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.signal import welch, resample_poly


# =========================================================
# PROJECT PATHS
# =========================================================
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "raw" / "cwru"
OUTPUT_DIR = BASE_DIR / "outputs"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# =========================================================
# RECORDING LABELS
# =========================================================
CONDITION_MAP = {
    97: "Normal",
    98: "Normal",
    99: "Normal",
    100: "Normal",

    105: "Inner race fault",
    106: "Inner race fault",
    107: "Inner race fault",
    108: "Inner race fault",

    118: "Ball fault",
    119: "Ball fault",
    120: "Ball fault",
    121: "Ball fault",

    130: "Outer race fault",
    131: "Outer race fault",
    132: "Outer race fault",
    133: "Outer race fault",
}


# Sampling rates of the selected original CWRU recordings.
ORIGINAL_SAMPLING_RATE_MAP = {
    97: 48000,
    98: 48000,
    99: 48000,
    100: 48000,

    105: 12000,
    106: 12000,
    107: 12000,
    108: 12000,

    118: 12000,
    119: 12000,
    120: 12000,
    121: 12000,

    130: 12000,
    131: 12000,
    132: 12000,
    133: 12000,
}

TARGET_SAMPLING_RATE = 12000
WINDOW_SECONDS = 1.0


# =========================================================
# SIGNAL SELECTION
# =========================================================
def find_drive_end_signal(mat_data, file_id):
    """Select the exact drive-end signal associated with a file."""

    key = f"X{file_id:03d}_DE_time"

    if key not in mat_data:
        available = [
            name
            for name in mat_data
            if name.endswith("_DE_time")
        ]

        raise KeyError(
            f"Expected signal {key}; found {available}"
        )

    signal = np.asarray(
        mat_data[key],
        dtype=np.float64
    ).ravel()

    if signal.size == 0:
        raise ValueError(f"{key} is empty.")

    if not np.all(np.isfinite(signal)):
        raise ValueError(
            f"{key} contains NaN or infinite values."
        )

    return signal


# =========================================================
# RESAMPLING
# =========================================================
def resample_signal(signal, original_fs, target_fs):
    """
    Resample a signal to the target sampling rate.

    resample_poly applies polyphase filtering, including
    anti-alias filtering when downsampling.
    """

    if original_fs == target_fs:
        return signal.copy()

    if original_fs % target_fs == 0:
        up = 1
        down = original_fs // target_fs
    elif target_fs % original_fs == 0:
        up = target_fs // original_fs
        down = 1
    else:
        from math import gcd

        divisor = gcd(original_fs, target_fs)
        up = target_fs // divisor
        down = original_fs // divisor

    return resample_poly(signal, up=up, down=down)


# =========================================================
# FEATURE EXTRACTION
# =========================================================
def extract_features(signal, fs):
    """Calculate 18 time-domain and frequency-domain features."""

    x = np.asarray(
        signal,
        dtype=np.float64
    ).ravel()

    if x.size == 0:
        raise ValueError(
            "Cannot extract features from an empty window."
        )

    if not np.all(np.isfinite(x)):
        raise ValueError(
            "Window contains NaN or infinite values."
        )

    # Time-domain statistics
    mean_value = np.mean(x)
    centered = x - mean_value

    variance = np.var(x)
    std = np.sqrt(variance)
    rms = np.sqrt(np.mean(x ** 2))

    abs_x = np.abs(x)
    mean_absolute = np.mean(abs_x)
    peak = np.max(abs_x)
    peak_to_peak = np.ptp(x)

    epsilon = 1e-12

    crest_factor = peak / (rms + epsilon)
    shape_factor = rms / (mean_absolute + epsilon)
    impulse_factor = peak / (mean_absolute + epsilon)

    skewness = np.mean(
        (centered / (std + epsilon)) ** 3
    )

    kurtosis = np.mean(
        (centered / (std + epsilon)) ** 4
    )

    # Frequency-domain analysis
    frequencies, power = welch(
        x,
        fs=fs,
        nperseg=min(4096, len(x)),
        scaling="density",
    )

    total_power = np.sum(power)

    if total_power <= epsilon:
        dominant_frequency = 0.0
        spectral_centroid = 0.0
        spectral_spread = 0.0
        spectral_entropy = 0.0
    else:
        dominant_frequency = frequencies[
            np.argmax(power)
        ]

        spectral_centroid = (
            np.sum(frequencies * power) / total_power
        )

        spectral_spread = np.sqrt(
            np.sum(
                ((frequencies - spectral_centroid) ** 2)
                * power
            ) / total_power
        )

        probability = power / total_power
        nonzero_probability = probability[
            probability > 0
        ]

        spectral_entropy = -np.sum(
            nonzero_probability
            * np.log2(nonzero_probability)
        )

    # Integrate the power spectral density over each band.
    low_mask = frequencies < 1000
    high_mask = frequencies >= 1000

    low_band_power = (
        np.trapezoid(
            power[low_mask],
            frequencies[low_mask]
        )
        if np.count_nonzero(low_mask) >= 2
        else 0.0
    )

    high_band_power = (
        np.trapezoid(
            power[high_mask],
            frequencies[high_mask]
        )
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
# MAIN PIPELINE
# =========================================================
def main():
    if not DATA_DIR.exists():
        raise FileNotFoundError(
            f"Data directory not found: {DATA_DIR}"
        )

    files = sorted(
        DATA_DIR.glob("*.mat"),
        key=lambda path: (
            int(path.stem)
            if path.stem.isdigit()
            else float("inf")
        ),
    )

    if not files:
        raise FileNotFoundError(
            f"No .mat files found in {DATA_DIR}"
        )

    rows = []
    skipped_files = []

    print("=" * 68)
    print("CWRU BEARING FEATURE EXTRACTION")
    print("=" * 68)
    print(f"Data directory: {DATA_DIR}")
    print(f"MAT files discovered: {len(files)}")
    print(f"Original rates: recording-specific")
    print(f"Effective sampling rate: {TARGET_SAMPLING_RATE} Hz")
    print(f"Window duration: {WINDOW_SECONDS} second(s)\n")

    window_size = int(
        TARGET_SAMPLING_RATE * WINDOW_SECONDS
    )

    for file_path in files:
        try:
            if not file_path.stem.isdigit():
                print(
                    f"Skipping non-numeric filename: "
                    f"{file_path.name}"
                )
                continue

            file_id = int(file_path.stem)

            if file_id not in CONDITION_MAP:
                print(
                    f"Skipping unrecognised file: "
                    f"{file_path.name}"
                )
                continue

            if file_id not in ORIGINAL_SAMPLING_RATE_MAP:
                raise ValueError(
                    f"Original sampling rate not configured "
                    f"for {file_path.name}"
                )

            original_fs = ORIGINAL_SAMPLING_RATE_MAP[file_id]
            condition = CONDITION_MAP[file_id]

            mat_data = loadmat(file_path)

            original_signal = find_drive_end_signal(
                mat_data,
                file_id
            )

            original_samples = len(original_signal)
            original_duration = original_samples / original_fs

            # Convert all recordings to the same rate.
            signal = resample_signal(
                original_signal,
                original_fs,
                TARGET_SAMPLING_RATE,
            )

            fs = TARGET_SAMPLING_RATE

            expected_samples = int(
                round(original_duration * fs)
            )

            if abs(len(signal) - expected_samples) > 1:
                raise ValueError(
                    "Unexpected resampled signal length: "
                    f"{len(signal)} samples; expected about "
                    f"{expected_samples}."
                )

            windows_added = 0

            # Extract complete, non-overlapping 1-second windows.
            for start in range(
                0,
                len(signal) - window_size + 1,
                window_size,
            ):
                window = signal[
                    start:start + window_size
                ]

                features = extract_features(window, fs)

                row = {
                    "source_file": file_path.name,
                    "file_id": file_id,
                    "condition": condition,
                    "original_sampling_rate_hz": original_fs,
                    "sampling_rate_hz": fs,
                    "original_sample_count": original_samples,
                    "window_start_sample": start,
                    "window_size_samples": window_size,
                    "window_seconds": len(window) / fs,
                }

                row.update(features)
                rows.append(row)
                windows_added += 1

            print(
                f"{file_path.name:8} | "
                f"{condition:18} | "
                f"{original_fs:5} -> {fs:5} Hz | "
                f"duration={original_duration:6.2f}s | "
                f"windows={windows_added}"
            )

            if windows_added == 0:
                print(
                    f"WARNING: {file_path.name} contains "
                    "less than one full window."
                )

        except Exception as error:
            skipped_files.append(
                (file_path.name, str(error))
            )

            print(
                f"ERROR processing {file_path.name}: "
                f"{error}"
            )

    if not rows:
        raise RuntimeError(
            "No features extracted. Check the MAT files "
            "and signal names."
        )

    features_df = pd.DataFrame(rows)

    feature_file = OUTPUT_DIR / "bearing_features.csv"
    features_df.to_csv(feature_file, index=False)

    summary = (
        features_df.groupby(
            [
                "source_file",
                "condition",
                "original_sampling_rate_hz",
                "sampling_rate_hz",
            ]
        )
        .agg(
            windows_extracted=("condition", "size"),
            window_seconds=("window_seconds", "first"),
        )
        .reset_index()
    )

    summary_file = (
        OUTPUT_DIR / "feature_extraction_summary.csv"
    )

    summary.to_csv(summary_file, index=False)

    feature_names = [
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

    print("\n" + "=" * 68)
    print("FEATURE EXTRACTION SUMMARY")
    print("=" * 68)
    print(f"Files discovered: {len(files)}")
    print(
        "Files processed:",
        features_df["source_file"].nunique()
    )
    print(f"Total windows: {len(features_df)}")
    print(f"Signal features per window: {len(feature_names)}")

    print("\nWindows by condition:")
    print(
        features_df.groupby("condition")
        .size()
        .to_string()
    )

    print("\nWindows by effective sampling rate:")
    print(
        features_df.groupby("sampling_rate_hz")
        .size()
        .to_string()
    )

    print("\nWindows by recording:")
    print(
        features_df.groupby("source_file")
        .size()
        .to_string()
    )

    print(f"\nSaved features: {feature_file}")
    print(f"Saved summary:  {summary_file}")

    if skipped_files:
        print("\nFILES THAT NEED ATTENTION:")

        for filename, error in skipped_files:
            print(f"{filename}: {error}")

        raise RuntimeError(
            f"{len(skipped_files)} file(s) failed. "
            "Resolve the errors before training."
        )

    print("\nFeature extraction completed successfully.")


if __name__ == "__main__":
    main()
