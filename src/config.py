import os
import random
import numpy as np

# Reproducibility Seed
SEED = 42

def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass

# Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
EXPERIMENTS_DIR = os.path.join(BASE_DIR, "experiments")
REPORTS_DIR = os.path.join(BASE_DIR, "reports")
NOTEBOOKS_DIR = os.path.join(BASE_DIR, "notebooks")
HF_REPO_ID = "BonBon1407/distilroberta-jigsaw-dataset-lr-5e05"

# Label Definitions (6 Dimensions)
LABEL_COLS = [
    "toxic",
    "severe_toxic",
    "obscene",
    "threat",
    "insult",
    "identity_hate"
]
NUM_LABELS = len(LABEL_COLS)

# Modeling Defaults (as recommended in Plan)
MODEL_NAME = "roberta-base"
LIGHT_MODEL_NAME = "distilroberta-base"
MAX_LEN = 224
BATCH_SIZE = 16
LEARNING_RATE = [1e-5, 3e-5, 5e-5]
EPOCHS = 3
WEIGHT_DECAY = 0.01

# Split Settings
VAL_SPLIT_RATIO = 0.10
