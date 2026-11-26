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

AUDIO_EXTENSIONS = (".wav", ".mp3", ".flac", ".ogg")
