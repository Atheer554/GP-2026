from pathlib import Path

# Project root
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Data paths
DATA_DIR = PROJECT_ROOT / "data"
SOURCE_DIR = DATA_DIR / "source" / "Dataset_BUSI_with_GT"
SPLITS_DIR = DATA_DIR / "splits"

# Model output
CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"

# Class mappings
STAGE1_LABELS = {
    "normal": 0,
    "tumor": 1
}

STAGE2_LABELS = {
    "benign": 0,
    "malignant": 1
}

# File rule
MASK_KEYWORD = "_mask"
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg"}

