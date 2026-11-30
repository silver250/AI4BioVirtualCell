"""DSD KNN: predict from training targets with similar network neighborhoods.

A six-step random walk on the full STRING network gives each gene a visit profile.
Distance is the sum of absolute differences between profiles. Up to five closest
eligible training effects are averaged equally; no eligible neighbor uses the
mean training effect. This compares network context, not direct connections alone.
"""
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from common import training_effects, validation_targets, string_network, save_predictions
import config


def predict(train, targets, graph, nodes, k=5, steps=6):
    """Predict each held-out target from training targets with similar walks.

    train: rows are training targets; columns are measured genes. Values are
        mean log-normalized expression differences from the control group.
    targets: held-out target names; their observed responses are not used.
    graph: STRING confidence scores across the *full* protein network, so
        walks may pass through proteins that are not experimental targets.
    nodes: maps each training or held-out target to its row/column in graph.

    Returns predicted response vectors and the chosen neighbors, distances,
    equal weights, and fallback status. A small distance means similar network
    neighborhoods; it does not establish that the biological effects are alike.
    """
    if k < 1 or steps < 0:
        raise ValueError('k must be positive and steps nonnegative')
    # 1. Convert edge confidence scores to one-step walk probabilities: divide
    # each protein's outgoing scores by their sum. An isolated protein stays
    # in place, so its probabilities also sum to one.
    degree = np.asarray(graph.sum(axis=1)).ravel()
    graph = graph + sparse.diags((degree == 0).astype(float))
    degree[degree == 0] = 1
    transition = sparse.diags(1 / degree) @ graph
    # Components let us exclude pairs with no possible path between them.
    _, components = connected_components(graph, directed=False)
    # 2. Start one walk at each training and held-out target. Each column of
    # state describes one walk's probability of being at each network protein.
    names = list(train.index) + list(targets)
    indexes = np.array([nodes[name] for name in names])
    state = np.zeros((graph.shape[0], len(names)))
    state[indexes, np.arange(len(names))] = 1
    # Sum the probability distributions at step 0 and after every walk step.
    # Each resulting profile describes the proteins a target's walk can visit.
    visits = state.copy()
    for _ in range(steps):
        state = transition.T @ state
        visits += state
    profiles = visits.T
    n_train = len(train)
    predictions, neighbors = [], []
    for i, target in enumerate(targets):
        # 3. Compare this target's visit profile with every training profile.
        # DSD is the sum of absolute differences across network proteins.
        distances = np.abs(profiles[:n_train] - profiles[n_train + i]).sum(axis=1)
        # Keep profiles in the same connected component that actually overlap
        # within these steps. Disjoint profiles have the maximum possible
        # distance, 2 * (steps + 1); the small tolerance handles rounding.
        eligible = (components[indexes[:n_train]] == components[indexes[n_train + i]]) & (distances < 2 * (steps + 1) - 1e-10)
        # Choose up to k smallest distances; gene names break exact ties.
        selected = sorted((float(distances[j]), names[j]) for j in np.flatnonzero(eligible))[:k]
        if not selected:
            # Without an eligible training neighbor, use the mean training effect.
            predictions.append(train.mean(axis=0))
            neighbors.append({'target': target, 'neighbor': None, 'distance': None, 'weight': None, 'fallback': True})
            continue
        # 4. Average the selected training response vectors equally, gene by
        # gene. This predicts a mean effect; save_predictions later makes cells.
        predictions.append(train.loc[[name for _, name in selected]].mean(axis=0))
        # Record each selected neighbor and distance for interpretation.
        neighbors.extend({'target': target, 'neighbor': name, 'distance': distance, 'weight': 1 / len(selected), 'fallback': False}
                         for distance, name in selected)
    return pd.DataFrame(predictions, index=targets), pd.DataFrame(neighbors)


def run(name='dsd_equal', k=5):
    train = training_effects(config.TRAIN)
    targets = validation_targets(train)
    graph, nodes = string_network(set(train.index) | set(targets))
    effects, neighbors = predict(train, targets, graph, nodes, k=k, steps=6)
    save_predictions(effects, neighbors, name)


if __name__ == '__main__':
    run()
