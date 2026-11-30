"""Shared data handling. Models and evaluation remain independent of a notebook UI."""
from pathlib import Path
import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
import config


def normalized_counts(matrix):
    """Per cell: divide raw counts by their total, multiply by 10,000, then log1p."""
    x = sparse.csr_matrix(matrix, dtype=np.float64)
    if not np.isfinite(x.data).all() or (x.data < 0).any() or not np.equal(x.data, np.floor(x.data)).all():
        raise ValueError('X must contain finite nonnegative integer raw counts')
    totals = np.asarray(x.sum(axis=1)).ravel()
    if (totals <= 0).any():
        raise ValueError('Every cell must have a positive count total')
    x = sparse.diags(10000 / totals) @ x
    x.data = np.log1p(x.data)
    return x


def training_effects(path):
    """Mean log-normalized expression per training target minus the control mean.

    Cells are read in chunks; controls and perturbation cells are not paired.
    """
    data = ad.read_h5ad(path, backed='r')
    try:
        if not data.var_names.is_unique:
            raise ValueError('Gene names must be unique')
        labels = data.obs['target_gene'].astype(str).to_numpy()
        targets, codes = np.unique(labels, return_inverse=True)
        if config.CONTROL not in targets:
            raise ValueError('Training data must include non-targeting controls')
        sums = np.zeros((len(targets), data.n_vars))
        counts = np.bincount(codes)
        for start in range(0, data.n_obs, 512):
            end = min(start + 512, data.n_obs)
            x = normalized_counts(data.X[start:end])
            for code in np.unique(codes[start:end]):
                sums[code] += np.asarray(x[codes[start:end] == code].sum(axis=0)).ravel()
        means = pd.DataFrame(sums / counts[:, None], index=targets, columns=data.var_names)
        return means.subtract(means.loc[config.CONTROL], axis='columns').drop(config.CONTROL)
    finally:
        data.file.close()


def validation_targets(train):
    """Use only validation labels for prediction; never read validation responses here."""
    if Path(config.TRAIN).resolve() == Path(config.VALIDATION).resolve():
        raise ValueError('Training and validation files must differ')
    data = ad.read_h5ad(config.VALIDATION, backed='r')
    try:
        labels = set(data.obs['target_gene'].astype(str))
        targets = sorted(labels - {config.CONTROL})
        if config.CONTROL not in labels or len(targets) < 2 or set(targets) & set(train.index):
            raise ValueError('Validation needs controls and at least two targets absent from training')
        if list(data.var_names) != list(train.columns):
            raise ValueError('Training and validation genes must have identical names and order')
        return targets
    finally:
        data.file.close()


def string_network(names, detailed=False):
    """Map exact gene symbols and load the full STRING graph above confidence 0.4.

    Full graph nodes are retained for DSD. For direct KNN they are also useful
    as a single, consistent mapping; STRING scores measure association confidence.
    """
    info = pd.read_csv(config.STRING_INFO, sep='\t')
    if info['#string_protein_id'].duplicated().any():
        raise ValueError('STRING protein IDs must be unique')
    selected = info[info.preferred_name.isin(names)]
    if len(selected) != len(names) or set(selected.preferred_name) != set(names):
        raise ValueError('Each target needs exactly one STRING preferred-name match')
    ids = info['#string_protein_id'].tolist()
    index = {name: i for i, name in enumerate(ids)}
    mapping = dict(zip(selected.preferred_name, selected['#string_protein_id'].map(index)))
    source = config.STRING_DETAILED if detailed else config.STRING_LINKS
    pieces = []
    for chunk in pd.read_csv(source, sep=r'\s+', chunksize=500000):
        keep = chunk.combined_score >= 400
        if detailed:
            keep &= (chunk.experimental > 0) | (chunk.database > 0)
        pieces.append(chunk.loc[keep, ['protein1', 'protein2', 'combined_score']])
    edges = pd.concat(pieces, ignore_index=True)
    a, b = edges.protein1.map(index), edges.protein2.map(index)
    if a.isna().any() or b.isna().any():
        raise ValueError('STRING link refers to a protein missing from the info file')
    # Maximum (rather than sum) prevents duplicated/reversed edges changing weights.
    pairs = pd.DataFrame({'a': a, 'b': b, 'score': edges.combined_score / 1000})
    pairs = pairs.groupby(['a', 'b'], as_index=False).score.max()
    graph = sparse.csr_matrix((pairs.score, (pairs.a, pairs.b)), shape=(len(ids), len(ids)))
    graph = graph.maximum(graph.T).tocsr()
    graph.setdiag(0)
    graph.eliminate_zeros()
    return graph, mapping


def save_predictions(effects, neighbors, name):
    """Create cells by adding each predicted effect to the same sampled controls.

    This assumes control-like cell variation; clipping negatives changes zeros and
    affects DE. These are log-normalized values, not raw counts.
    """
    data = ad.read_h5ad(config.TRAIN, backed='r')
    try:
        labels = data.obs['target_gene'].astype(str).to_numpy()
        choices = np.flatnonzero(labels == config.CONTROL)
        if len(choices) < config.PREDICTED_CELLS:
            raise ValueError('Not enough training controls for PREDICTED_CELLS')
        chosen = np.sort(np.random.default_rng(config.SEED).choice(choices, config.PREDICTED_CELLS, replace=False))
        controls = normalized_counts(data.X[chosen]).toarray().astype(np.float32)
    finally:
        data.file.close()
    # Match the original full-validation run's float32 arithmetic.
    matrices = [controls] + [np.maximum(controls + row.to_numpy(dtype=np.float32), 0) for _, row in effects.iterrows()]
    labels = [config.CONTROL] * len(controls) + [t for t in effects.index for _ in range(len(controls))]
    obs = pd.DataFrame({'target_gene': labels}, index=[str(i) for i in range(len(labels))])
    predicted = ad.AnnData(np.vstack(matrices), obs=obs, var=pd.DataFrame(index=effects.columns))
    output = Path(config.OUTPUT) / name
    output.mkdir(parents=True, exist_ok=False)
    predicted.write_h5ad(output / 'predictions.h5ad')
    effects.to_csv(output / 'effects.csv')
    neighbors.to_csv(output / 'neighbors.csv', index=False)
    print(f'Saved predictions and neighbors to {output}')
