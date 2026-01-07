# config.py

# ===== Reproducibility =====
SEED = 42

# ===== Training =====
EP = 10
BATCH_SIZE = 128
LR = 0.05
PATIENCE = 3

# ===== Model =====
NUM_CLASSES = 10
BASE_WIDTH = 16
EPOCHS = 50

# ===== Data =====
VAL_RATIO = 0.2

# ===== System =====
NUM_WORKERS = 2
PIN_MEMORY = True
DEVICE = "cpu"  # or "cuda"

