"""
Central configuration file.
Change DATA_ROOT to wherever your dataset lives.
"""

# ── Dataset ──────────────────────────────────────────────────────────────────
DATA_ROOT = "/home/mehdiyev/Desktop/deeplearningdataset"

# ── EEG signal properties ─────────────────────────────────────────────────────
NUM_CHANNELS    = 16    # number of EEG electrodes
NUM_TIMEPOINTS  = 500   # time steps per recording
NUM_CLASSES_MULTI  = 14  # tasks 1-7 + task-8 subtasks 1-7
NUM_CLASSES_BINARY = 2   # Imagined (0) vs Motor/Real (1)

# ── Training ──────────────────────────────────────────────────────────────────
BATCH_SIZE  = 32
NUM_EPOCHS  = 40
LEARNING_RATE = 1e-3
WEIGHT_DECAY  = 1e-4
VAL_SPLIT   = 0.15   # 15% validation
TEST_SPLIT  = 0.15   # 15% test
RANDOM_SEED = 42

# ── Model hyperparameters ─────────────────────────────────────────────────────
CNN1D_DROPOUT  = 0.5
EEGNET_F1      = 8     # number of temporal filters
EEGNET_D       = 2     # depth multiplier for depthwise conv
EEGNET_F2      = 16    # number of pointwise filters
EEGNET_DROPOUT = 0.5

# ── Paths ─────────────────────────────────────────────────────────────────────
CHECKPOINT_DIR = "checkpoints"
RESULTS_DIR    = "results"
