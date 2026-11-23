from pathlib import Path
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "raw" / "cwru"
OUT_DIR = ROOT / "outputs"
SAMPLE_RATE_HZ = 12000

RECORDINGS = {
    "97.mat": "Normal",
    "105.mat": "Inner race fault",
    "118.mat": "Ball fault",
    "130.mat": "Outer race fault",
}


def find_de_signal(mat):
    candidates = [
        key for key in mat
        if not key.startswith("__")
        and "DE_time" in key
        and np.asarray(mat[key]).size > 100
    ]

    if not candidates:
        raise ValueError("Drive-end vibration signal not found.")

    signal = np.asarray(mat[candidates[0]], dtype=np.float64).squeeze()
    signal = signal.reshape(-1)

    if signal.size == 0 or not np.isfinite(signal).any():
        raise ValueError("Invalid vibration signal.")

    return candidates[0], signal


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    rows = []
    loaded = []

    for filename, label in RECORDINGS.items():
        path = DATA_DIR / filename

        if not path.exists():
            continue

        try:
            mat = loadmat(path)
            variable, signal = find_de_signal(mat)
            finite = signal[np.isfinite(signal)]

            if finite.size == 0:
                continue

            rpm_keys = [
                key for key in mat
                if not key.startswith("__") and "RPM" in key.upper()
            ]

            rpm = ""
            if rpm_keys:
                values = np.asarray(mat[rpm_keys[0]]).reshape(-1)
                if values.size:
                    try:
                        rpm = float(values[0])
                    except (ValueError, TypeError):
                        pass

            rows.append({
                "file": filename,
                "label": label,
                "signal_variable": variable,
                "sample_rate_hz": SAMPLE_RATE_HZ,
                "sample_count": signal.size,
                "duration_seconds": round(signal.size / SAMPLE_RATE_HZ, 4),
                "mean": float(np.mean(finite)),
                "standard_deviation": float(np.std(finite)),
                "rms": float(np.sqrt(np.mean(finite ** 2))),
                "minimum": float(np.min(finite)),
                "maximum": float(np.max(finite)),
                "rpm": rpm,
                "file_size_bytes": path.stat().st_size,
            })

            loaded.append((label, filename, signal))

        except (ValueError, OSError, KeyError, TypeError):
            continue

    if rows:
        with (OUT_DIR / "dataset_inventory.csv").open(
            "w", newline="", encoding="utf-8"
        ) as file:
            writer = csv.DictWriter(file, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)

    if not loaded:
        raise RuntimeError("No valid recordings found. Check the data folder.")

    fig, axes = plt.subplots(
        len(loaded), 1,
        figsize=(12, 2.5 * len(loaded)),
        constrained_layout=True
    )
    axes = np.atleast_1d(axes)

    for ax, (label, filename, signal) in zip(axes, loaded):
        n = min(signal.size, int(0.05 * SAMPLE_RATE_HZ))
        time_axis = np.arange(n) / SAMPLE_RATE_HZ

        ax.plot(time_axis, signal[:n], linewidth=0.7)
        ax.set_title("{} - {}".format(label, filename))
        ax.set_xlabel("Time (seconds)")
        ax.set_ylabel("Acceleration (dataset units)")
        ax.grid(True, alpha=0.25)

    fig.savefig(OUT_DIR / "sample_waveforms.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(
        len(loaded), 1,
        figsize=(12, 2.5 * len(loaded)),
        constrained_layout=True
    )
    axes = np.atleast_1d(axes)

    for ax, (label, filename, signal) in zip(axes, loaded):
        n = min(signal.size, SAMPLE_RATE_HZ)
        segment = signal[:n]
        segment = segment - np.mean(segment)

        window = np.hanning(n)
        spectrum = np.abs(np.fft.rfft(segment * window))
        frequencies = np.fft.rfftfreq(n, d=1 / SAMPLE_RATE_HZ)

        ax.plot(frequencies, spectrum, linewidth=0.7)
        ax.set_xlim(0, SAMPLE_RATE_HZ / 2)
        ax.set_title("{} - {}".format(label, filename))
        ax.set_xlabel("Frequency (Hz)")
        ax.set_ylabel("Magnitude (relative)")
        ax.grid(True, alpha=0.25)

    fig.savefig(OUT_DIR / "sample_spectra.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()