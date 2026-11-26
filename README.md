# Musical Instrument Recognizer

Identifies which instruments play in an audio file (wav, mp3, flac, ogg). It extracts log-Mel spectrograms with TensorFlow (`tf.signal`) and classifies them with a convolutional neural network (CNN) trained on the [OpenMIC-2018](https://zenodo.org/records/1432913) dataset.

It recognizes 20 instruments: accordion, banjo, bass, cello, clarinet, cymbals, drums, flute, guitar, mallet percussion, mandolin, organ, piano, saxophone, synthesizer, trombone, trumpet, ukulele, violin and voice.

## How it works

1. The audio is converted to mono at 22.05 kHz and cut into 3-second windows.
2. Each window becomes a log-Mel spectrogram (96 frequency bands).
3. The CNN gives each window one probability per instrument. Several instruments can be present at once.
4. The song is scored in 10-second blocks. An instrument is reported when its score passes its own threshold in at least 20% of the blocks.

OpenMIC clips are labeled for only some of the 20 instruments. The training loss ignores the missing labels. The thresholds are chosen on validation clips, and the scores below come from the official test split, which was never used for training or tuning.

## Installation

You need Windows and 64-bit Python 3.10 or newer (use Python 3.12 if TensorFlow does not install). In PowerShell, in the project folder:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

If PowerShell blocks `Activate.ps1`, first run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`.

## Usage

The trained model is included in `models/`, so you can run it right away:

```powershell
py predict.py "C:\Music\song.mp3" --plot
```

The output lists each instrument and the share of 10-second blocks it was detected in, followed by the detected instruments. `--plot` saves a timeline image in `results\`.

| Option | Default | Meaning |
|---|---|---|
| `--plot` | off | save the timeline image |
| `--min_frac` | `0.2` | share of blocks an instrument must be detected in |
| `--threshold` | per instrument | use one fixed threshold for all instruments |

## Training from scratch

```powershell
py download_openmic.py   # downloads OpenMIC-2018 (2.6 GB) into data\
py train.py              # trains the CNN (about 4.5 hours on a 12-thread CPU)
py evaluate.py           # chooses the thresholds and scores the test split
```

The outputs go to `models\`. To check that the code runs without the dataset, use `py make_synthetic_data.py`, then `py train.py --data_dir data\synthetic --out_dir models_demo --epochs 3`.

## Results

On the OpenMIC-2018 test split (5,085 clips), the average across instruments is **F1 0.74** and **ROC AUC 0.86** (pooled across instruments, F1 is 0.77).

| Instrument | F1 | Instrument | F1 | Instrument | F1 | Instrument | F1 |
|---|---|---|---|---|---|---|---|
| synthesizer | 0.95 | violin | 0.90 | trumpet | 0.74 | banjo | 0.63 |
| cymbals | 0.94 | voice | 0.88 | trombone | 0.71 | flute | 0.59 |
| piano | 0.94 | cello | 0.79 | ukulele | 0.68 | organ | 0.55 |
| drums | 0.93 | saxophone | 0.79 | mandolin | 0.65 | clarinet | 0.46 |
| guitar | 0.92 | mallet perc. | 0.76 | bass | 0.64 | accordion | 0.44 |

The full report is in `models\test_report.txt`.

## Limitations

- Only the 20 instruments above are recognized. The model does not tell acoustic from electric guitar.
- On full songs it tends to report extra instruments with a similar timbre, for example a trumpet or trombone next to a saxophone.
- Clarinet, accordion, organ and flute are the least reliable.

## License and references

The OpenMIC-2018 dataset is made available by Spotify AB under the [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/) license ([Zenodo record 1432913](https://zenodo.org/records/1432913), DOI [10.5281/zenodo.1432913](https://doi.org/10.5281/zenodo.1432913)). It is not included in this repository.

- E. J. Humphrey, S. Durand, B. McFee, "OpenMIC-2018: An Open Dataset for Multiple Instrument Recognition", in *Proceedings of the 19th International Society for Music Information Retrieval Conference (ISMIR)*, 2018. [PDF](https://brianmcfee.net/papers/ismir2018_openmic.pdf)
- Y. Han, J. Kim, K. Lee, "Deep Convolutional Neural Networks for Predominant Instrument Recognition in Polyphonic Music", *IEEE/ACM Transactions on Audio, Speech, and Language Processing*, vol. 25, no. 1, pp. 208–221, 2017. DOI [10.1109/TASLP.2016.2632307](https://doi.org/10.1109/TASLP.2016.2632307), [arXiv:1605.09507](https://arxiv.org/abs/1605.09507)
