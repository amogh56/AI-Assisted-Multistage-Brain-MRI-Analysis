"""
Configuration module for Brain Tumor MRI Segmentation & Classification.
Contains file paths, default hyperparameters, image resolutions, and device setup.
"""

from pathlib import Path
import torch

# Base project directory
BASE_DIR = Path(__file__).resolve().parent

# Dataset paths
DATASET_DIR = BASE_DIR / "DATASET"
SEGMENTATION_DIR = DATASET_DIR / "Segmentation"
CLASSIFICATION_DIR = DATASET_DIR / "classification"
CLASSIFICATION_TRAIN_DIR = CLASSIFICATION_DIR / "Training"
CLASSIFICATION_TEST_DIR = CLASSIFICATION_DIR / "Testing"

# Output and visual demo directories
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Checkpoint directory
CHECKPOINT_DIR = BASE_DIR / "checkpoints"
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
BEST_TRIAGE_MODEL_PATH = CHECKPOINT_DIR / "best_triage_model.pth"
BEST_SEGMENTATION_MODEL_PATH = CHECKPOINT_DIR / "best_model.pth"
BEST_MULTICLASS_MODEL_PATH = CHECKPOINT_DIR / "best_multiclass_model.pth"

# Preprocessing parameters
DEFAULT_IMAGE_SIZE = (256, 256)  # Height, Width
DEFAULT_NORM_TYPE = "z_score"     # "z_score", "foreground_z_score", or "min_max"
SKULL_STRIP_DEFAULT = True

# Segmentation classes (subdirectories in DATASET/Segmentation)
SEGMENTATION_CLASSES = ["Glioma", "Meningioma", "Pituitary tumor"]

# Classification classes
CLASSIFICATION_CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]

# Stage 1 Triage Configuration
TRIAGE_BACKBONE = "resnet18"       # "resnet18" or "mobilenet_v2"
TRIAGE_BATCH_SIZE = 32
TRIAGE_LR = 1e-4
TRIAGE_EPOCHS = 5

# Stage 2 Segmentation Configuration
SEG_MODEL_NAME = "unet"            # "unet" (custom modular PyTorch U-Net) or "monai_unet"
SEG_BATCH_SIZE = 16
SEG_LR = 1e-4
SEG_EPOCHS = 10

# DataLoader configuration
BATCH_SIZE = 16
NUM_WORKERS = 2
PIN_MEMORY = True if torch.cuda.is_available() else False

# Device configuration (prioritizes Apple Silicon MPS, CUDA, then CPU)
def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    elif torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")

DEVICE = get_device()

