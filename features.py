import librosa
import numpy as np
import tensorflow as tf

import config as C

_MEL_FB = None


def load_audio(path, sr=C.SR):
    y, _ = librosa.load(path, sr=sr, mono=True)
    return y


def segment(y, seg_s=C.SEG_SECONDS, hop_s=C.SEG_SECONDS):
    n = int(seg_s * C.SR)
    h = int(hop_s * C.SR)
    if len(y) < n:
        y = np.pad(y, (0, n - len(y)))
    starts = list(range(0, len(y) - n + 1, h))
    if starts[-1] + n < len(y):
        starts.append(len(y) - n)
    segs = np.stack([y[s:s + n] for s in starts])
    return segs.astype(np.float32), np.array(starts) / C.SR


def _mel_filterbank():
    global _MEL_FB
    if _MEL_FB is None:
        _MEL_FB = tf.signal.linear_to_mel_weight_matrix(
            num_mel_bins=C.N_MELS,
            num_spectrogram_bins=C.N_FFT // 2 + 1,
            sample_rate=C.SR,
            lower_edge_hertz=C.FMIN,
            upper_edge_hertz=C.FMAX,
        )
    return _MEL_FB


def log_mel(waves):
    """Waveform windows (n, samples) -> log-Mel spectrograms (n, frames, N_MELS), computed with tf.signal."""
    waves = np.asarray(waves, dtype=np.float32)
    peak = np.max(np.abs(waves), axis=1, keepdims=True) + 1e-9
    waves = waves / peak
    stft = tf.signal.stft(
        waves,
        frame_length=C.N_FFT,
        frame_step=C.HOP_LENGTH,
        fft_length=C.N_FFT,
        window_fn=tf.signal.hann_window,
    )
    power = tf.math.square(tf.abs(stft))
    mel = tf.tensordot(power, _mel_filterbank(), axes=1)
    return tf.math.log(mel + 1e-6).numpy().astype(np.float32)


def normalize(x):
    """Per-example standardization of log-Mel spectrograms; adds the channel axis for the CNN."""
    x = tf.cast(x, tf.float32)
    mean = tf.reduce_mean(x, axis=[-2, -1], keepdims=True)
    std = tf.math.reduce_std(x, axis=[-2, -1], keepdims=True)
    x = (x - mean) / (std + 1e-6)
    return tf.expand_dims(x, -1)


def file_windows(path, hop_s=C.HOP_SECONDS_PREDICT):
    """Audio file -> (model input, window start times, duration in seconds)."""
    y = load_audio(path)
    segs, starts = segment(y, C.SEG_SECONDS, hop_s)
    return normalize(log_mel(segs)), starts, len(y) / C.SR
