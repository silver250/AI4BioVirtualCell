"""Edit these paths once. Inputs are the VCC-format raw-count H5AD and STRING v12 files."""
from pathlib import Path

TRAIN = Path('/path/to/train.h5ad')
VALIDATION = Path('/path/to/validation.h5ad')  # Never use test responses during model selection.
STRING_INFO = Path('/path/to/9606.protein.info.v12.0.txt.gz')
STRING_LINKS = Path('/path/to/9606.protein.links.v12.0.txt.gz')
STRING_DETAILED = Path('/path/to/9606.protein.links.detailed.v12.0.txt.gz')
OUTPUT = Path('results')
CONTROL = 'non-targeting'
PREDICTED_CELLS = 500
SEED = 420
