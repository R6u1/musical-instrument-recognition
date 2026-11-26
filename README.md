# Musical Instrument Recognizer

This program identifies which instruments play in an audio file (wav, mp3, flac, ogg). It combines two TensorFlow models trained on the [OpenMIC-2018](https://zenodo.org/records/1432913) dataset:

- a convolutional neural network (CNN) on log-Mel spectrograms computed with `tf.signal`;
- a small classifier on embeddings from [YAMNet](https://github.com/tensorflow/models/tree/master/research/audioset/yamnet), an audio model pretrained by Google on AudioSet (about 2 million sound clips).

It recognizes 20 instruments: accordion, banjo, bass, cello, clarinet, cymbals, drums, flute, guitar, mallet percussion, mandolin, organ, piano, saxophone, synthesizer, trombone, trumpet, ukulele, violin and voice.

## How it works

1. The song is split into 10-second blocks.
2. The CNN turns each 3-second window into a log-Mel spectrogram (96 frequency bands) and gives it one probability per instrument. These probabilities are averaged per block.
3. For the second model, the audio is resampled to 16 kHz and YAMNet turns every 0.96 s frame into a 1024-value embedding. A classifier scores each frame of the block and, for each instrument, learns attention weights that decide which frames matter, so an instrument heard only in part of the block still counts. Three such classifiers, trained with different random seeds, are averaged.
4. The two scores are averaged. An instrument is reported when its score passes its own threshold in at least 20% of the blocks.

Several instruments can be detected at once. OpenMIC clips are labeled for only some of the 20 instruments, so the training loss ignores the missing labels. The YAMNet classifier learns from the annotators' agreement (0 to 1) instead of yes/no labels.

The thresholds are chosen on validation clips to favor precision (F0.7), so the model reports fewer instruments that are not there. The scores below come from the official test split, which was never used for training or tuning.

## Installation

You need Windows and 64-bit Python 3.10 or newer (use Python 3.12 if TensorFlow does not install). In PowerShell, in the project folder:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

If PowerShell blocks `Activate.ps1`, first run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`.

## Usage

The trained models are included in `models/`, so you can recognize instruments right away:

```powershell
py predict.py "C:\Music\song.mp3" --plot
```

The output lists each instrument and the share of 10-second blocks it was detected in, followed by the detected instruments. `--plot` saves a timeline image in `results\`.

| Option | Default | Meaning |
|---|---|---|
| `--plot` | off | save the timeline image |
| `--min_frac` | `0.2` | share of blocks an instrument must be detected in |
| `--threshold` | per instrument | use one fixed threshold for all instruments |
| `--cnn_only` | off | use only the CNN, without YAMNet |

## Training from scratch

```powershell
py download_openmic.py   # downloads OpenMIC-2018 (2.6 GB) into data\
py train.py              # trains the CNN (about 4.5 hours on a 12-thread CPU), then the YAMNet classifier (about 15 minutes)
py evaluate.py           # chooses the thresholds and scores the test split
```

The outputs go to `models\`. `py train.py --only yamnet` retrains just the YAMNet classifier. YAMNet (18 MB) is downloaded automatically the first time if `models\yamnet\` is missing.

To check that the code runs without the dataset, use `py make_synthetic_data.py`, then `py train.py --data_dir data\synthetic --out_dir models_demo --epochs 3` and `py evaluate.py --data_dir data\synthetic --model_dir models_demo`.

## Results

On the OpenMIC-2018 test split (5,085 clips):

| Model | F1 (average per instrument) | Precision | Recall | F1 (all pairs) | ROC AUC |
|---|---|---|---|---|---|
| CNN only | 0.73 | 0.74 | 0.80 | 0.77 | 0.86 |
| YAMNet classifier only | 0.75 | 0.82 | 0.78 | 0.80 | 0.91 |
| Combined (used by `predict.py`) | 0.76 | 0.81 | 0.81 | 0.81 | 0.91 |

F1 per instrument (combined model):

| Instrument | F1 | Instrument | F1 | Instrument | F1 | Instrument | F1 |
|---|---|---|---|---|---|---|---|
| guitar | 0.97 | violin | 0.92 | trumpet | 0.76 | ukulele | 0.66 |
| synthesizer | 0.96 | saxophone | 0.84 | trombone | 0.76 | banjo | 0.64 |
| piano | 0.95 | cello | 0.81 | bass | 0.69 | flute | 0.61 |
| cymbals | 0.94 | mallet perc. | 0.80 | mandolin | 0.67 | accordion | 0.54 |
| drums | 0.92 | voice | 0.92 | | | clarinet | 0.46 |
| | | | | | | organ | 0.36 |

The full report is in `models\test_report.txt`.

## Limitations

- Only the 20 instruments above are recognized. The model does not tell acoustic from electric guitar.
- Instruments with a similar timbre can still be confused, for example distorted guitar with synthesizer.
- Instruments mixed quietly in the background (often piano or bass) can be missed, because the thresholds favor precision.
- Organ, clarinet and accordion are the least reliable. They are among the instruments with the fewest positive examples in OpenMIC (500 to 610 clips each).

## License and references

The OpenMIC-2018 dataset is made available by Spotify AB under the [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/) license ([Zenodo record 1432913](https://zenodo.org/records/1432913), DOI [10.5281/zenodo.1432913](https://doi.org/10.5281/zenodo.1432913)). It is not included in this repository.

YAMNet is part of the [tensorflow/models](https://github.com/tensorflow/models) repository (Google LLC), licensed under the [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0). A copy of the model is in `models\yamnet\`.

- E. J. Humphrey, S. Durand, B. McFee, "OpenMIC-2018: An Open Dataset for Multiple Instrument Recognition", in *Proceedings of the 19th International Society for Music Information Retrieval Conference (ISMIR)*, 2018. [PDF](https://brianmcfee.net/papers/ismir2018_openmic.pdf)
- J. F. Gemmeke, D. P. W. Ellis, D. Freedman et al., "Audio Set: An Ontology and Human-Labeled Dataset for Audio Events", in *2017 IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP)*, pp. 776-780, 2017. DOI [10.1109/ICASSP.2017.7952261](https://doi.org/10.1109/ICASSP.2017.7952261)
- A. G. Howard, M. Zhu, B. Chen et al., "MobileNets: Efficient Convolutional Neural Networks for Mobile Vision Applications", [arXiv:1704.04861](https://arxiv.org/abs/1704.04861), 2017. (YAMNet's architecture)
- Y. Han, J. Kim, K. Lee, "Deep Convolutional Neural Networks for Predominant Instrument Recognition in Polyphonic Music", *IEEE/ACM Transactions on Audio, Speech, and Language Processing*, vol. 25, no. 1, pp. 208-221, 2017. DOI [10.1109/TASLP.2016.2632307](https://doi.org/10.1109/TASLP.2016.2632307), [arXiv:1605.09507](https://arxiv.org/abs/1605.09507)
