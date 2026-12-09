"""Edit this file before preparing data or running the VAE experiments."""
from pathlib import Path

# Raw VCC training data and STRING v12. Use training data, not test responses.
TRAIN = Path('/path/to/adata_Training.h5ad')
STRING_INFO = Path('/path/to/9606.protein.info.v12.0.txt.gz')
STRING_LINKS = Path('/path/to/9606.protein.links.v12.0.txt.gz')

# These paths are relative to this file, regardless of where Python is launched.
FOLDER = Path(__file__).resolve().parent
PREPARED_DATA = FOLDER / 'results' / 'prepared_data'
SINGLE_RUN_OUTPUT = FOLDER / 'results' / 'single_run'
SEARCH_OUTPUT = FOLDER / 'results' / 'search'

# Preparation: a small, whole-target-held-out split of the training data.
SPLIT_SEED = 2026
HELDOUT_TARGETS = 20
CELLS_PER_TARGET = 30
CHECK_CELLS = 5             # reserved for reconstruction; not used to fit VAE
CONTROLS_PER_GROUP = 100    # separate fitting and prediction control groups
GENES = 1000                # picked from fitting targets only

# One run: choose 'standard' (ELBO) or 'scgen' (weighted scGen loss).
OBJECTIVE = 'standard'
LATENT_DIM = 16
OBSERVATION_VARIANCE = 1.0  # used only by standard ELBO
KL_WEIGHT = 0.00005         # used only by scGen-style loss
TRAINING_SEED = 2026
EPOCHS = 20

# Optional search: every combination is run and saved. A starting grid only.
LATENT_DIMS = [16, 32]
OBSERVATION_VARIANCES = [0.03125, 1.0]
KL_WEIGHTS = [0.00005, 0.0625]
TRAINING_SEEDS = [2026]
