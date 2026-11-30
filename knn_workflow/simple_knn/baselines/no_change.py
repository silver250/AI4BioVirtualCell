"""No-change baseline: predict zero response for every held-out target.

Generated cells are therefore sampled training controls. This reference can
score well on expression MAE when most genes change very little, but it does
not distinguish different knockdowns. It uses no network information.
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd
import config
from common import training_effects, validation_targets, save_predictions


def predict(train, targets):
    """Return a zero effect for each held-out target and measured gene."""
    return pd.DataFrame(0.0, index=targets, columns=train.columns)


def run():
    # Training data supplies the gene order; held-out responses are never used.
    train = training_effects(config.TRAIN)
    targets = validation_targets(train)
    effects = predict(train, targets)
    # This baseline has no neighbors. Save an empty table with clear columns.
    neighbors = pd.DataFrame(columns=['target', 'neighbor', 'weight'])
    save_predictions(effects, neighbors, 'no_change')


if __name__ == '__main__':
    run()
