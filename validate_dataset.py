
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "raw" / "cwru"
FEATURES_FILE = ROOT / "outputs" / "bearing_features.csv"

TARGET_RATE = 12000
WINDOW_SIZE = 12000
WINDOW_SECONDS = 1.0

# Original sampling rates for the selected CWRU recordings.
SAMPLING_RATES = {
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

CONDITIONS = {
    97: "Normal",
    98: "Normal",
    99: "Normal",
    100: "Normal",
    105: "Inner Race Fault",
    106: "Inner Race Fault",
    107: "Inner Race Fault",
    108: "Inner Race Fault",
    118: "Ball Fault",
    119: "Ball Fault",
    120: "Ball Fault",
    121: "Ball Fault",
    130: "Outer Race Fault",
    131: "Outer Race Fault",
    132: "Outer Race Fault",
    133: "Outer Race Fault",
}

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

errors = []
warnings = []
source_info = {}


def report_error(message):
    errors.append(message)
    print(f"ERROR: {message}")


def report_warning(message):
    warnings.append(message)
    print(f"WARNING: {message}")


def expected_resampled_length(original_length, original_rate):
    """
    scipy.signal.resample_poly returns ceil(n * up / down)
    samples, where up/down is the reduced sampling-rate ratio.
    """
    divisor = np.gcd(original_rate, TARGET_RATE)
    up = TARGET_RATE // divisor
    down = original_rate // divisor

    return (original_length * up + down - 1) // down


print("=" * 72)
print("CWRU DATASET VALIDATION")
print("=" * 72)

# =========================================================
# 1. Validate the raw MAT recordings
# =========================================================

print("\n[1] RAW RECORDINGS")

if not DATA_DIR.exists():
    raise FileNotFoundError(
        f"Dataset directory not found: {DATA_DIR}"
    )

mat_files = sorted(DATA_DIR.glob("*.mat"))

if not mat_files:
    raise FileNotFoundError(
        f"No MAT files found in: {DATA_DIR}"
    )

found_ids = set()

for path in mat_files:
    try:
        file_id = int(path.stem)
    except ValueError:
        report_error(f"Unexpected filename: {path.name}")
        continue

    if file_id not in SAMPLING_RATES:
        report_error(
            f"No configured sampling rate for {path.name}"
        )
        continue

    found_ids.add(file_id)
    signal_key = f"X{file_id:03d}_DE_time"

    try:
        mat = loadmat(path)
    except Exception as exc:
        report_error(
            f"Could not load {path.name}: {exc}"
        )
        continue

    if signal_key not in mat:
        report_error(
            f"{path.name}: expected signal {signal_key} is missing."
        )
        continue

    signal = np.asarray(mat[signal_key]).ravel()

    if signal.size == 0:
        report_error(f"{path.name}: signal is empty.")
        continue

    if not np.isfinite(signal).all():
        report_error(
            f"{path.name}: signal contains NaN or infinity."
        )
        continue

    original_rate = SAMPLING_RATES[file_id]
    original_samples = len(signal)

    resampled_samples = expected_resampled_length(
        original_samples,
        original_rate,
    )

    expected_windows = resampled_samples // WINDOW_SIZE

    source_info[path.name] = {
        "file_id": file_id,
        "original_samples": original_samples,
        "original_rate": original_rate,
        "condition": CONDITIONS[file_id],
        "resampled_samples": resampled_samples,
        "expected_windows": expected_windows,
    }

    print(
        f"{path.name:8} | "
        f"{CONDITIONS[file_id]:18} | "
        f"raw samples={original_samples:7} | "
        f"original rate={original_rate:5} Hz | "
        f"expected windows={expected_windows:2}"
    )

missing_ids = set(SAMPLING_RATES) - found_ids

if missing_ids:
    report_error(
        f"Expected recordings are missing: {sorted(missing_ids)}"
    )

# =========================================================
# 2. Validate the extracted feature CSV
# =========================================================

print("\n[2] EXTRACTED FEATURES")

features = None

if not FEATURES_FILE.exists():
    report_error(
        f"Feature CSV not found: {FEATURES_FILE}"
    )
else:
    try:
        features = pd.read_csv(FEATURES_FILE)
    except Exception as exc:
        report_error(
            f"Could not read feature CSV: {exc}"
        )

if features is not None:
    required_columns = {
        "source_file",
        "file_id",
        "condition",
        "sampling_rate_hz",
        "original_sampling_rate_hz",
        "original_sample_count",
        "window_start_sample",
        "window_size_samples",
        "window_seconds",
        *FEATURE_COLUMNS,
    }

    missing_columns = required_columns - set(features.columns)

    if missing_columns:
        report_error(
            f"Missing required columns: {sorted(missing_columns)}"
        )
    else:
        print("Feature rows:", len(features))
        print(
            "Unique source recordings:",
            features["source_file"].nunique(),
        )
        print("Expected signal features:", len(FEATURE_COLUMNS))

        if features.empty:
            report_error("Feature CSV contains no rows.")

        if features["source_file"].isna().any():
            report_error(
                "Some feature rows have no source filename."
            )

        # Validate metadata types.
        numeric_metadata = [
            "file_id",
            "sampling_rate_hz",
            "original_sampling_rate_hz",
            "original_sample_count",
            "window_start_sample",
            "window_size_samples",
            "window_seconds",
        ]

        for column in numeric_metadata:
            features[column] = pd.to_numeric(
                features[column],
                errors="coerce",
            )

            if features[column].isna().any():
                report_error(
                    f"Missing or invalid values in {column}."
                )

        # Check signal features are numeric and finite.
        numeric_features = features[FEATURE_COLUMNS].apply(
            pd.to_numeric,
            errors="coerce",
        )

        missing_features = numeric_features.columns[
            numeric_features.isna().any()
        ].tolist()

        if missing_features:
            report_error(
                f"Missing or nonnumeric signal features: "
                f"{missing_features}"
            )

        if not np.isfinite(
            numeric_features.to_numpy(dtype=float)
        ).all():
            report_error(
                "Signal features contain non-finite values."
            )

        # All windows must represent one second at 12 kHz.
        if not (
            features["sampling_rate_hz"] == TARGET_RATE
        ).all():
            report_error(
                f"All windows must use {TARGET_RATE} Hz."
            )

        if not (
            features["window_size_samples"] == WINDOW_SIZE
        ).all():
            report_error(
                f"All windows must contain {WINDOW_SIZE} samples."
            )

        if not np.allclose(
            features["window_seconds"].to_numpy(dtype=float),
            WINDOW_SECONDS,
        ):
            report_error(
                "Some windows do not represent exactly one second."
            )

        # Window starts must be unique within each recording.
        if features.duplicated(
            subset=["source_file", "window_start_sample"]
        ).any():
            report_error(
                "Duplicate window positions found."
            )

        known_files = set(source_info)
        feature_files = set(
            features["source_file"].dropna().astype(str)
        )

        unknown_files = feature_files - known_files
        missing_feature_files = known_files - feature_files

        if unknown_files:
            report_error(
                f"Features reference unknown recordings: "
                f"{sorted(unknown_files)}"
            )

        if missing_feature_files:
            report_error(
                f"Recordings have no feature rows: "
                f"{sorted(missing_feature_files)}"
            )

        # Validate each recording separately.
        for filename, group in features.groupby(
            "source_file",
            dropna=False,
        ):
            filename = str(filename)

            if filename not in source_info:
                continue

            info = source_info[filename]

            if not (
                group["file_id"] == info["file_id"]
            ).all():
                report_error(
                    f"{filename}: incorrect file ID."
                )

            # Case-insensitive comparison fixes capitalization
            # differences such as "Inner race fault" vs
            # "Inner Race Fault".
            actual_conditions = (
                group["condition"]
                .astype(str)
                .str.strip()
                .str.casefold()
            )

            expected_condition = (
                info["condition"].strip().casefold()
            )

            if not (
                actual_conditions == expected_condition
            ).all():
                report_error(
                    f"{filename}: incorrect condition labels. "
                    f"Expected '{info['condition']}', "
                    f"found {sorted(actual_conditions.unique())}."
                )

            if not (
                group["original_sampling_rate_hz"]
                == info["original_rate"]
            ).all():
                report_error(
                    f"{filename}: original sampling-rate mismatch."
                )

            if not (
                group["original_sample_count"]
                == info["original_samples"]
            ).all():
                report_error(
                    f"{filename}: original sample-count mismatch."
                )

            # Check that windows start at 0, 12000, 24000, ...
            # in the resampled signal.
            starts = group["window_start_sample"]

            if starts.isna().any():
                report_error(
                    f"{filename}: missing window start indices."
                )
                continue

            start_values = starts.to_numpy(dtype=float)

            if (
                not np.isfinite(start_values).all()
                or (start_values < 0).any()
                or not np.equal(
                    start_values,
                    np.floor(start_values),
                ).all()
            ):
                report_error(
                    f"{filename}: invalid window start indices."
                )
                continue

            actual_starts = np.sort(
                start_values.astype(np.int64)
            )

            expected_starts = (
                np.arange(
                    info["expected_windows"],
                    dtype=np.int64,
                )
                * WINDOW_SIZE
            )

            if not np.array_equal(
                actual_starts,
                expected_starts,
            ):
                report_error(
                    f"{filename}: window count or positions mismatch. "
                    f"Expected {len(expected_starts)}, "
                    f"found {len(actual_starts)}."
                )

        print("\nWindows per recording:")
        print(
            features.groupby(
                ["source_file", "condition"]
            ).size().to_string()
        )

        print("\nWindows per condition:")
        print(
            features.groupby("condition")
            .size()
            .to_string()
        )

        print("\nStored sampling rates:")
        print(
            features["sampling_rate_hz"]
            .value_counts(dropna=False)
            .to_string()
        )

# =========================================================
# 3. Final report
# =========================================================

print("\n" + "=" * 72)
print("VALIDATION SUMMARY")
print("=" * 72)

print("MAT files found:", len(mat_files))
print("Raw recordings checked:", len(source_info))

if features is not None:
    print("Feature rows:", len(features))
    print(
        "Feature recordings:",
        features["source_file"].nunique(),
    )

print("Warnings:", len(warnings))
print("Errors:", len(errors))

if errors:
    print("\nSTATUS: VALIDATION FAILED")
    print("Resolve the listed errors before claiming validation passed.")
else:
    print("\nSTATUS: VALIDATION PASSED")
    print(
        "The configured source recordings, feature metadata, "
        "feature values, and expected window positions passed "
        "these consistency checks."
    )
    print(
        "This does not independently prove the sampling-rate map, "
        "feature definitions, or real-world model generalization."
    )

print("\nValidation complete.")
