"""Mean-effect baseline: predict the average training response for every target.

Every training target receives equal weight, regardless of its cell count. The
prediction does not depend on a network or distinguish held-out targets. It
also supplies the fallback used when a KNN model has no eligible neighbor.
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import config
from common import training_effects, validation_targets, save_predictions


def predict(train, targets):
    """Average training effects gene by gene and repeat for each held-out target."""
    mean = train.mean(axis=0).to_numpy()
    return pd.DataFrame(np.tile(mean, (len(targets), 1)), index=targets, columns=train.columns)


def run():
    train = training_effects(config.TRAIN)
    targets = validation_targets(train)
    effects = predict(train, targets)
    # All training targets contribute equally; there are no selected neighbors.
    neighbors = pd.DataFrame(columns=['target', 'neighbor', 'weight'])
    save_predictions(effects, neighbors, 'mean_effect')


if __name__ == '__main__':
    run()
