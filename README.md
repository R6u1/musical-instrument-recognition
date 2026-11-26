# Musical Instrument Recognition in Audio (Python + TensorFlow)

The application takes an audio file (wav / mp3 / flac / ogg) and identifies which instruments are playing in it. It extracts log-Mel spectrograms from the audio and classifies them with a convolutional neural network (CNN) trained on the OpenMIC-2018 dataset.

Recognized instruments (the 20 OpenMIC-2018 classes):

| | | | |
|---|---|---|---|
| accordion | cymbals | mandolin | synthesizer |
| banjo | drums | organ | trombone |
| bass | flute | piano | trumpet |
| cello | guitar | saxophone | ukulele |
| clarinet | mallet_percussion | violin | voice |

## 1. How it works

```
audio ──► mono, resampled to 22.05 kHz ──► 3 s windows (1.5 s hop)
      ──► STFT (tf.signal) ──► Mel spectrogram (96 bands) ──► log + per-example standardization
      ──► CNN (4 Conv-BN-ReLU blocks + MaxPool, global avg + max pooling, Dense)
      ──► one probability per instrument per window (sigmoid)
      ──► average per 10 s block ──► per-instrument threshold ──► list of detected instruments
```

Design choices:

- **Features:** log-Mel spectrograms describe timbre (how energy is distributed across frequencies over time), and CNNs work naturally on these image-like inputs. They are computed with `tf.signal`.
- **Multi-label output:** sigmoid outputs, one per instrument. Several instruments can play at the same time, so the classes are not mutually exclusive (unlike softmax).
- **Partial labels:** each OpenMIC clip is annotated for only some of the 20 instruments (about 2 on average); for the others it is unknown whether they play. The loss (`masked_bce` in `model.py`) and the AUC metric only count annotated (clip, instrument) pairs, so unknown labels are never treated as "absent".
- **Clean data splits:** the official OpenMIC test split is never used for training or tuning. From the training split, 15% of the clips are held out for validation (split by clip, so windows of one clip never end up in both sets).
- **Decision thresholds:** each instrument gets its own threshold, chosen on the validation clips to maximize F1, and then applied unchanged to the test clips (`evaluate.py`). The thresholds are saved in `models/decision_rules.json` and used by `predict.py`.
- **Long songs:** the thresholds are tuned on 10 s clips, so `predict.py` splits a song into 10 s blocks, scores each block, and reports an instrument when it is detected in at least 20% of the blocks (`--min_frac`). An instrument that plays only in some sections is therefore not averaged away.

## 2. Project structure

```
instrument_recognizer/
├── config.py               global parameters (audio, Mel, training, prediction)
├── features.py             audio loading, windowing, log-Mel spectrogram (TensorFlow)
├── dataset.py              OpenMIC loading (labels + masks), train/val split, tf.data pipeline
├── model.py                CNN architecture, masked loss and masked AUC
├── train.py                training + validation report
├── evaluate.py             thresholds on validation, scores on the OpenMIC test split
├── predict.py              instrument recognition for any audio file
├── download_openmic.py     downloads and extracts OpenMIC-2018 (resumable, MD5-checked)
├── make_synthetic_data.py  small synthetic dataset for a quick smoke test
├── requirements.txt
├── README.md
├── models/                 trained model and results
│   ├── instrument_cnn.keras    trained model
│   ├── labels.json             instrument names
│   ├── decision_rules.json     per-instrument thresholds used by predict.py
│   ├── split.json              train/validation clip keys
│   ├── report.txt              validation report (AUC per instrument)
│   ├── test_report.txt         OpenMIC test split report
│   └── history.png             training curves (loss / AUC)
├── results/                timeline images saved by predict.py --plot
├── data/                   OpenMIC-2018 dataset (downloaded, not included)
└── test_songs/             your own audio files for testing (not included)
```

`predict.py` only needs `instrument_cnn.keras`, `labels.json` and `decision_rules.json` from `models/`.

## 3. Installation (Windows, PowerShell)

Requirements: 64-bit Python 3.10 or newer. If TensorFlow does not install for your Python version, use Python 3.12.

1. Open PowerShell in the project folder.
2. Create and activate a virtual environment:

   ```powershell
   py -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

   If PowerShell blocks the activation script, run this first and try again:

   ```powershell
   Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
   ```

3. Install the dependencies:

   ```powershell
   pip install -r requirements.txt
   ```

On Linux / macOS, use `python3 -m venv .venv` and `source .venv/bin/activate` instead. Replace `py` with `python` in the commands below.

## 4. Quick start: use the trained model

If the `models/` folder is present, you can recognize instruments right away, without downloading data or training:

```powershell
py predict.py "test_songs\song.mp3" --plot
```

Use quotes when the path contains spaces. The output lists every instrument with its threshold (`Thr`), its highest block score (`Max`) and the share of 10 s blocks in which it was detected (`% blocks`), followed by the detected instruments. `--plot` saves `results\<file name>_timeline.png`, showing each instrument's score over time.

`predict.py` options:

| Option | Default | Meaning |
|---|---|---|
| `--model_dir` | `models` | folder with the trained model |
| `--threshold` | per instrument | one fixed threshold for all instruments instead of the tuned ones |
| `--min_frac` | `0.2` | share of 10 s blocks an instrument must be detected in to be reported |
| `--hop` | `1.5` | step between 3 s analysis windows, in seconds |
| `--plot` | off | save the timeline image |
| `--out_dir` | `results` | folder for the timeline image |

## 5. Full pipeline: from data to model

All commands are run from the project folder, with the virtual environment active.

### Step 1: download OpenMIC-2018

```powershell
py download_openmic.py
```

Downloads the dataset (2.6 GB) from Zenodo into `data/openmic-2018/`. The download resumes if interrupted, the archive is checked with MD5 and deleted after extraction (`--keep_archive` keeps it). About 7 GB of free disk space is needed.

### Step 2: train the model

```powershell
py train.py --epochs 30
```

- 3 windows of 3 s are taken from each 10 s training clip. Feature extraction runs once and is cached in `models/features_cache.npz` (about 1 GB); later runs start training immediately. Use `--no_cache` to recompute.
- Training on a CPU takes several hours (about 8.5 minutes per epoch on a 12-thread CPU, about 4.5 hours for 30 epochs). `EarlyStopping` stops when the validation AUC stops improving, and the best model is kept.
- Outputs in `models/`: `instrument_cnn.keras`, `labels.json`, `split.json`, `history.png`, `report.txt`.

### Step 3: evaluate on the OpenMIC test split

```powershell
py evaluate.py
```

Computes a score per clip (mean over its windows) for the validation and test clips, chooses each instrument's threshold on the validation clips, and reports precision, recall, F1, ROC AUC and average precision on the 5,085 test clips. Saves `models/test_report.txt` and `models/decision_rules.json`. Clip scores are cached (`val_scores.npz`, `test_scores.npz`); use `--recompute` after retraining.

### Step 4: recognize instruments

```powershell
py predict.py "test_songs\song.mp3" --plot
```

## 6. Results

The model was trained for 30 epochs (about 8.5 minutes per epoch on a 12-thread CPU); the best validation AUC was 0.853.

Results on the OpenMIC-2018 test split (5,085 clips never used for training or tuning; full report in `models/test_report.txt`):

| | Precision | Recall | F1 | ROC AUC |
|---|---|---|---|---|
| macro average (per-instrument thresholds) | | | **0.74** | **0.86** |
| micro average (per-instrument thresholds) | 0.69 | 0.88 | **0.77** | |
| micro average (fixed 0.5 threshold) | | | 0.75 | |

F1 per instrument:

| Instrument | F1 | Instrument | F1 | Instrument | F1 | Instrument | F1 |
|---|---|---|---|---|---|---|---|
| synthesizer | 0.95 | violin | 0.90 | trumpet | 0.74 | banjo | 0.63 |
| cymbals | 0.94 | voice | 0.88 | trombone | 0.71 | flute | 0.59 |
| piano | 0.94 | cello | 0.79 | ukulele | 0.68 | organ | 0.55 |
| drums | 0.93 | saxophone | 0.79 | mandolin | 0.65 | clarinet | 0.46 |
| guitar | 0.92 | mallet_percussion | 0.76 | bass | 0.64 | accordion | 0.44 |

The thresholds maximize F1, which favors recall. Choosing them for higher precision instead (F0.5) lowers the test F1 to 0.70, so the F1 thresholds are kept.

## 7. Limitations

- The model knows only the 20 OpenMIC instruments. It does not separate acoustic from electric guitar (OpenMIC has a single "guitar" class).
- OpenMIC labels are crowd-sourced and partial, so some training labels are noisy.
- Thresholds are tuned on 10 s clips. On full songs, the block rule (`--min_frac`) is a heuristic that was not tuned on annotated songs.
- On full songs the model tends to report too many instruments: instruments with a similar timbre (for example trumpet / trombone next to a saxophone, or banjo next to an acoustic guitar) often pass their thresholds. Clarinet, accordion, organ and flute are the weakest classes.

## 8. Quick smoke test (no dataset needed)

To check that the code runs without downloading OpenMIC:

```powershell
py make_synthetic_data.py --out data/synthetic
py train.py --data_dir data/synthetic --out_dir models_demo --epochs 3
py evaluate.py --data_dir data/synthetic --model_dir models_demo
```

The synthetic clips (drums, guitar and piano generated mathematically, in the OpenMIC file layout) only verify that the pipeline works. The results are not meaningful. Delete `data/synthetic` and `models_demo` afterwards.

## 9. Troubleshooting

| Problem | Solution |
|---|---|
| `Program 'python.exe' failed to run` | Use `py` instead of `python`, or disable the `python.exe` App execution aliases in Windows settings. |
| `Error opening '...': System error` | The audio file path is wrong. Check the path and use quotes if it contains spaces. |
| `Folder 'data/openmic-2018' does not exist` | Download the dataset first (Step 1) or pass the correct `--data_dir`. |
| An mp3 file cannot be decoded | Convert it to `.wav` (for example with Audacity) and try again. |
| TensorFlow fails to install | Create the virtual environment with Python 3.12: `py -3.12 -m venv .venv`. |

The `oneDNN` and `cpu_feature_guard` messages printed by TensorFlow at startup are informational and can be ignored.

## 10. Data license and references

OpenMIC-2018 is available on [Zenodo (record 1432913)](https://zenodo.org/records/1432913) under the CC BY 4.0 license. The dataset is not included in this project.

- E. Humphrey, S. Durand, B. McFee, "OpenMIC-2018: An Open Dataset for Multiple Instrument Recognition", ISMIR 2018.
- Y. Han, J. Kim, K. Lee, "Deep Convolutional Neural Networks for Predominant Instrument Recognition in Polyphonic Music", [arXiv:1605.09507](https://arxiv.org/abs/1605.09507), 2016. (CNN architecture on log-Mel spectrograms)
