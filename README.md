# TinyML Predictive Maintenance — Step 1: Dataset Inspection

This starter module inspects four real CWRU 12 kHz drive-end vibration recordings: one healthy bearing and three seeded fault conditions. It downloads the files from the official CWRU Bearing Data Center if requested, reads the MATLAB `.mat` files, summarizes the `DE_time` signal, and saves waveform and magnitude-spectrum plots.

## 1. Setup (Windows / VS Code)

Open this folder in VS Code. In Terminal → New Terminal, run:

```powershell
python -m pip install -r requirements.txt
python inspect_dataset.py --download
```

If `python` is not recognized, try `py` instead:

```powershell
py -m pip install -r requirements.txt
py inspect_dataset.py --download
```

If automatic downloads fail, download the listed files through the official page and save them in `data/raw/cwru/`:

- `97.mat` — normal bearing, 0 HP load
- `105.mat` — 0.007-inch inner-race fault, 0 HP load
- `118.mat` — 0.007-inch ball fault, 0 HP load
- `130.mat` — 0.007-inch outer-race fault at 6 o'clock, 0 HP load

Official download page: https://engineering.case.edu/bearingdatacenter/download-data-file
Direct file links:
- https://engineering.case.edu/sites/default/files/97.mat
- https://engineering.case.edu/sites/default/files/105.mat
- https://engineering.case.edu/sites/default/files/118.mat
- https://engineering.case.edu/sites/default/files/130.mat

If you download manually, run `python inspect_dataset.py` after saving all four files.

## 2. Outputs

Successful execution creates:

- `outputs/dataset_inventory.csv` — recording class, signal variable, sample count, duration, basic statistics and file size
- `outputs/sample_waveforms.png` — first 50 ms of each signal
- `outputs/sample_spectra.png` — exploratory frequency-domain plots

## 3. Scientific scope

These four files are a smoke-test subset, not a sufficient final training dataset. They are all from one nominal load condition. The next stage should add recordings from multiple loads and keep entire recordings separate across training and testing to reduce data leakage. A diagnosis result on this benchmark does not by itself establish real-world factory performance or remaining-useful-life prediction.

Dataset metadata and files: Case Western Reserve University Bearing Data Center, https://engineering.case.edu/bearingdatacenter/download-data-file

PRESENTATION LINK FOR FINAL PROJECT  
https://drive.google.com/drive/folders/1ArrNpLwxIHPDGwzSWLLzxY51xcu_Ll7F?usp=sharing
