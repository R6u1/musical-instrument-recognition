SR = 22050                 # CNN sample rate
SEG_SECONDS = 3.0          # CNN window length
HOP_SECONDS_PREDICT = 1.5  # step between CNN windows when scoring

N_FFT = 1024
HOP_LENGTH = 512
N_MELS = 96
FMIN = 20.0
FMAX = 11025.0

DATA_DIR = "data/openmic-2018"
LABEL_THRESHOLD = 0.5      # OpenMIC relevance >= 0.5 means the instrument is present
MAX_SEGMENTS_PER_FILE = 3  # CNN windows taken from each 10 s training clip
VAL_SPLIT = 0.15
SEED = 42

BATCH_SIZE = 32
EPOCHS = 30
LEARNING_RATE = 1e-3

YAMNET_DIR = "models/yamnet"
YAMNET_URL = "https://tfhub.dev/google/yamnet/1?tf-hub-format=compressed"
YAMNET_SR = 16000
YAMNET_FRAME_HOP = 0.48

BLOCK_SECONDS = 10.0       # songs are scored in blocks as long as the OpenMIC clips
MIN_BLOCK_FRAC = 0.2       # share of blocks an instrument must be detected in
CNN_WEIGHT = 0.5           # combined score = CNN_WEIGHT * CNN + (1 - CNN_WEIGHT) * YAMNet
THRESHOLD_BETA = 0.7       # thresholds maximize F-beta on validation; < 1 favors precision

AUDIO_EXTENSIONS = (".wav", ".mp3", ".flac", ".ogg")
