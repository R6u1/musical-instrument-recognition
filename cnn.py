"""Log-Mel CNN: audio windows -> spectrograms (tf.signal) -> convolutional network."""
from concurrent.futures import ThreadPoolExecutor

import keras
import librosa
import numpy as np
import tensorflow as tf
from keras import layers
from tqdm import tqdm

import config as C
from dataset import MaskedAUC, masked_bce

_MEL_FB = None


def load_audio(path, sr=C.SR):
    return librosa.load(path, sr=sr, mono=True)[0]


def segment(y, seg_s=C.SEG_SECONDS, hop_s=C.SEG_SECONDS):
    """Cut a waveform into windows of seg_s seconds; the last window ends at the end of the audio."""
    n, h = int(seg_s * C.SR), int(hop_s * C.SR)
    if len(y) < n:
        y = np.pad(y, (0, n - len(y)))
    starts = list(range(0, len(y) - n + 1, h))
    if starts[-1] + n < len(y):
        starts.append(len(y) - n)
    return np.stack([y[s:s + n] for s in starts]).astype(np.float32), np.array(starts) / C.SR


def _mel_filterbank():
    global _MEL_FB
    if _MEL_FB is None:
        _MEL_FB = tf.signal.linear_to_mel_weight_matrix(
            num_mel_bins=C.N_MELS, num_spectrogram_bins=C.N_FFT // 2 + 1, sample_rate=C.SR,
            lower_edge_hertz=C.FMIN, upper_edge_hertz=C.FMAX)
    return _MEL_FB


def log_mel(waves):
    """Peak-normalized windows (n, samples) -> log-Mel spectrograms (n, frames, N_MELS)."""
    waves = np.asarray(waves, dtype=np.float32)
    waves = waves / (np.max(np.abs(waves), axis=1, keepdims=True) + 1e-9)
    stft = tf.signal.stft(waves, frame_length=C.N_FFT, frame_step=C.HOP_LENGTH, fft_length=C.N_FFT,
                          window_fn=tf.signal.hann_window)
    mel = tf.tensordot(tf.math.square(tf.abs(stft)), _mel_filterbank(), axes=1)
    return tf.math.log(mel + 1e-6).numpy().astype(np.float32)


def normalize(x):
    """Per-example standardization; adds the channel axis expected by the CNN."""
    x = tf.cast(x, tf.float32)
    mean = tf.reduce_mean(x, axis=[-2, -1], keepdims=True)
    std = tf.math.reduce_std(x, axis=[-2, -1], keepdims=True)
    return tf.expand_dims((x - mean) / (std + 1e-6), -1)


def build_arrays(keys, audio, labels, max_per_file=C.MAX_SEGMENTS_PER_FILE):
    """Log-Mel windows (float16, to save memory) with the clip's labels and mask repeated per window."""
    def work(key):
        try:
            segs, _ = segment(load_audio(audio[key]))
            idx = np.unique(np.linspace(0, len(segs) - 1, min(max_per_file, len(segs))).astype(int))
            return key, log_mel(segs[idx]).astype(np.float16)
        except Exception as e:
            print(f"[warning] skipping {audio[key]}: {e}")
            return key, None

    xs, ys, ms = [], [], []
    with ThreadPoolExecutor(8) as ex:
        for key, x in tqdm(ex.map(work, keys), total=len(keys), desc="Log-Mel spectrograms"):
            if x is not None:
                xs.append(x)
                ys.append(np.repeat(labels[key][0][None], len(x), 0))
                ms.append(np.repeat(labels[key][1][None], len(x), 0))
    return np.concatenate(xs), np.concatenate(ys), np.concatenate(ms)


def make_ds(X, Y, M, training, batch_size=C.BATCH_SIZE):
    """tf.data pipeline; targets are [labels | mask], split again by the masked loss."""
    ds = tf.data.Dataset.from_tensor_slices((X, np.concatenate([Y, M], axis=1)))
    if training:
        ds = ds.shuffle(len(X), seed=C.SEED, reshuffle_each_iteration=True)
    return ds.map(lambda x, t: (normalize(x), t), num_parallel_calls=tf.data.AUTOTUNE) \
        .batch(batch_size).prefetch(tf.data.AUTOTUNE)


def _block(x, filters):
    for _ in range(2):
        x = layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.ReLU()(x)
    x = layers.MaxPooling2D(2)(x)
    return layers.Dropout(0.25)(x)


def build_model(input_shape, n_classes):
    """4 Conv-BN-ReLU blocks, global average + max pooling, dense layer, one sigmoid per instrument."""
    inp = keras.Input(shape=input_shape, name="log_mel")
    x = inp
    for f in (32, 64, 128, 256):
        x = _block(x, f)
    x = layers.Concatenate()([layers.GlobalAveragePooling2D()(x), layers.GlobalMaxPooling2D()(x)])
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.4)(x)
    out = layers.Dense(n_classes, activation="sigmoid", name="instruments")(x)
    model = keras.Model(inp, out, name="instrument_cnn")
    model.compile(optimizer=keras.optimizers.Adam(C.LEARNING_RATE), loss=masked_bce,
                  metrics=[MaskedAUC(multi_label=True, num_labels=n_classes, name="auc")])
    return model
