"""Direct KNN: predict a held-out target from directly connected training targets.

Default: up to 5 STRING neighbors, combined confidence >= 0.4, equal weights.
The network describes functional associations; confidence is not effect size.
If a target has no eligible neighbor, predict the mean training effect.
"""
import numpy as np
import pandas as pd
from common import training_effects, validation_targets, string_network, save_predictions
import config


def predict(train, targets, graph, nodes, k=5, weighting='equal'):
    """Predict each held-out target from its strongest direct neighbors.

    train: rows are training targets; columns are measured genes. Each value
        is that target's mean log-normalized expression minus the control mean.
    targets: held-out target names, whose responses are unknown to the model.
    graph: STRING confidence scores between proteins; 0 means no retained edge.
    nodes: maps each target name to its row/column in graph.

    Returns one predicted response vector per target and a table showing the
    chosen training neighbors, their STRING scores, weights, and fallback status.
    """
    if k < 1 or weighting not in ('equal', 'score'):
        raise ValueError('Use a positive k and equal or score weighting')
    predictions, neighbors = [], []
    for target in targets:
        # 1. Find direct STRING links from this held-out target to *training*
        # targets. Only those training targets have response vectors to combine.
        candidates = [(float(graph[nodes[target], nodes[name]]), name) for name in train.index]
        # 2. Keep confidence >= 0.4 and select up to k strongest connections.
        # Negating the score makes Python's ascending sort put strongest first;
        # gene names break ties, making the selection reproducible.
        selected = sorted(((-score, name) for score, name in candidates if score >= 0.4))[:k]
        if not selected:
            # No eligible neighbor: use the same mean training effect for this
            # target, instead of inventing a network-based prediction.
            predictions.append(train.mean(axis=0))
            neighbors.append({'target': target, 'neighbor': None, 'score': None, 'weight': None, 'fallback': True})
            continue
        # 3. Restore the positive confidence scores and choose how much each
        # neighbor contributes. Equal weighting gives each neighbor 1 / n;
        # score weighting divides each confidence by the sum of confidences.
        # The latter assumes association confidence is useful as a weight.
        scores = np.array([-score for score, _ in selected])
        weights = scores.copy() if weighting == 'score' else np.ones(len(scores))
        weights /= weights.sum()
        names = [name for _, name in selected]
        # 4. For every measured gene, take the weighted average of the chosen
        # training response values. The result is one predicted effect vector,
        # not a predicted population of cells; save_predictions creates cells.
        predictions.append(pd.Series(weights @ train.loc[names].to_numpy(), index=train.columns))
        # Keep the actual neighbors and weights so the prediction is inspectable.
        neighbors.extend({'target': target, 'neighbor': name, 'score': score, 'weight': weight, 'fallback': False}
                         for name, score, weight in zip(names, scores, weights))
    return pd.DataFrame(predictions, index=targets), pd.DataFrame(neighbors)


def run(name='direct_equal', weighting='equal', evidence=False):
    # Evidence filtering requires experimental or curated-database support > 0;
    # ranking still uses STRING combined confidence, including other channels.
    train = training_effects(config.TRAIN)
    targets = validation_targets(train)
    graph, nodes = string_network(set(train.index) | set(targets), detailed=evidence)
    effects, neighbors = predict(train, targets, graph, nodes, k=5, weighting=weighting)
    save_predictions(effects, neighbors, name)


if __name__ == '__main__':
    run()
