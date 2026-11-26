SR = 22050
SEG_SECONDS = 3.0
HOP_SECONDS_PREDICT = 1.5

N_FFT = 1024
HOP_LENGTH = 512
N_MELS = 96
FMIN = 20.0
FMAX = 11025.0

DATA_DIR = "data/openmic-2018"
LABEL_THRESHOLD = 0.5      # OpenMIC relevance >= 0.5 -> instrument present, < 0.5 -> absent
MAX_SEGMENTS_PER_FILE = 3  # 3 s windows taken from each 10 s training clip

BATCH_SIZE = 32
EPOCHS = 30
LEARNING_RATE = 1e-3
VAL_SPLIT = 0.15
SEED = 42

BLOCK_SECONDS = 10.0       # predict.py scores a song in 10 s blocks, the length of the OpenMIC clips
MIN_BLOCK_FRAC = 0.2       # an instrument is reported when it is detected in at least this share of blocks

# YAMNet: audio model pretrained by Google on AudioSet (TensorFlow SavedModel, Apache 2.0)
YAMNET_DIR = "models/yamnet"
YAMNET_URL = "https://tfhub.dev/google/yamnet/1?tf-hub-format=compressed"
YAMNET_SR = 16000
YAMNET_FRAME_HOP = 0.48    # seconds between YAMNet frames

CNN_WEIGHT = 0.5           # combined score = CNN_WEIGHT * CNN + (1 - CNN_WEIGHT) * YAMNet classifier
THRESHOLD_BETA = 0.7       # thresholds maximize F-beta on validation; beta < 1 favors precision (fewer false detections)

AUDIO_EXTENSIONS = (".wav", ".mp3", ".flac", ".ogg")
