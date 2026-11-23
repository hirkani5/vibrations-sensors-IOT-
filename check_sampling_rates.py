
from pathlib import Path
from scipy.io import loadmat
import re

DATA_DIR = Path(__file__).resolve().parent / "data" / "raw" / "cwru"

for path in sorted(DATA_DIR.glob("*.mat")):
    data = loadmat(path)

    de_keys = [k for k in data if k.endswith("_DE_time")]
    rpm_keys = [k for k in data if "RPM" in k.upper()]

    if not de_keys:
        print(f"{path.name}: NO DRIVE-END SIGNAL FOUND")
        continue

    signal = data[de_keys[0]].ravel()
    rpm = data[rpm_keys[0]].ravel()[0] if rpm_keys else "Unknown"

    # CWRU 12 kHz and 48 kHz drive-end files use different
    # filename prefixes. This identifies the stored signal;
    # confirm the actual rate from the dataset documentation.
    match = re.search(r"X(\d+)_DE_time", de_keys[0])
    signal_id = match.group(1) if match else "Unknown"

    print(
        f"{path.name}: variable={de_keys[0]}, "
        f"samples={len(signal)}, RPM={rpm}, "
        f"signal_id={signal_id}"
    )
