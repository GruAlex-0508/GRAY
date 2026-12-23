from pathlib import Path

# Project paths
ROOT_DIR = Path(__file__).resolve().parent

TRAIN_BLACK_DIR = ROOT_DIR / "data" / "train_black"
TRAIN_COLOR_DIR = ROOT_DIR / "data" / "train_color"

TEST_BLACK_DIR = ROOT_DIR / "data" / "test_black"
TEST_COLOR_DIR = ROOT_DIR / "data" / "test_color"

CHECKPOINT_DIR = ROOT_DIR / "checkpoints"
OUTPUT_DIR = ROOT_DIR / "outputs"

SAMPLES_DIR = OUTPUT_DIR / "samples"
TRAIN_RESULTS_DIR = OUTPUT_DIR / "training_results"
TEST_RESULTS_DIR = OUTPUT_DIR / "test_results"

# Image settings
IMAGE_SIZE = 256

# Training settings
BATCH_SIZE = 8
EPOCHS = 315
NUM_WORKERS = 4

LEARNING_RATE = 0.0002
CONTINUATION_LEARNING_RATE = 0.00005
LR_DECAY_STEP_EPOCHS = 25
LR_DECAY_GAMMA = 0.5
VALIDATION_FRACTION = 0.10
BETA1 = 0.5
BETA2 = 0.999

# Pix2Pix loss weighting
LAMBDA_L1 = 100.0

# Model settings
BASE_CHANNELS = 64

# CUDA mixed precision
USE_AMP = True

# Checkpoint
CHECKPOINT_PATH = CHECKPOINT_DIR / "last_checkpoint.pth"
BEST_CHECKPOINT_PATH = CHECKPOINT_DIR / "best_checkpoint.pth"

# Reproducibility
SEED = 42