"""Prepare a small, target-held-out VAE pilot from VCC training data only.

Edit settings.py, then run `python prepare.py`.

This makes an INTERNAL validation split of the training targets. Never pass an
official test file. Only fitting targets select genes and contribute neighbors.
Output includes held-out responses for later evaluation: keep it private and
never use it as the final test set. The data are sampled for a small CPU pilot.
"""
import json
from pathlib import Path
import sys

import anndata as ad
import numpy as np
import pandas as pd

# Reuse the established simple-kNN normalization and STRING implementation.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'simple_knn'))
import config
import settings
from common import normalized_counts, string_network
from direct_knn import predict


def main():
    if settings.PREPARED_DATA.exists():
        raise ValueError('Prepared-data folder already exists; choose a new one in settings.py')
    if min(settings.HELDOUT_TARGETS, settings.CELLS_PER_TARGET, settings.CHECK_CELLS,
           settings.CONTROLS_PER_GROUP, settings.GENES) < 1 or settings.CHECK_CELLS >= settings.CELLS_PER_TARGET:
        raise ValueError('Counts must be positive and check cells must be fewer than cells per target')

    rng = np.random.default_rng(settings.SPLIT_SEED)
    data = ad.read_h5ad(settings.TRAIN, backed='r')
    try:
        if not data.var_names.is_unique:
            raise ValueError('Training gene names must be unique')
        if settings.GENES > data.n_vars:
            raise ValueError('Requested gene panel is larger than input')
        labels = data.obs['target_gene'].astype(str).to_numpy()
        targets = sorted(set(labels) - {config.CONTROL})
        if settings.HELDOUT_TARGETS >= len(targets):
            raise ValueError('Must leave at least one training target')
        heldout = sorted(rng.choice(targets, settings.HELDOUT_TARGETS, replace=False).tolist())
        training = sorted(set(targets) - set(heldout))

        def sample_cells(label, count):
            # Read only sampled cells. Library-size normalization uses ALL genes
            # before selecting the panel; controls and perturbations are unpaired.
            available = np.flatnonzero(labels == label)
            if len(available) < count:
                raise ValueError(f'{label} has {len(available)} cells, needs {count}')
            chosen = np.sort(rng.choice(available, count, replace=False))
            return normalized_counts(data.X[chosen]).toarray().astype(np.float32)

        controls = sample_cells(config.CONTROL, 2 * settings.CONTROLS_PER_GROUP)
        # Sample training targets first; no held-out response contributes to the
        # panel. This pilot loads sampled dense cells, not the complete matrix.
        fit_count = settings.CELLS_PER_TARGET - settings.CHECK_CELLS
        samples = {target: sample_cells(target, settings.CELLS_PER_TARGET) for target in training}
        control_mean = controls[:settings.CONTROLS_PER_GROUP].mean(axis=0)
        response_strength = np.mean([np.abs(samples[t][:fit_count].mean(axis=0) - control_mean) for t in training], axis=0)
        names = np.asarray(data.var_names.astype(str))
        # Alphabetical tie-breaking makes panel selection reproducible.
        columns = np.lexsort((names, -response_strength))[:settings.GENES]
        genes = names[columns].tolist()
        fit = np.stack([samples[t][:fit_count, columns] for t in training])
        reconstruction = np.stack([samples[t][fit_count:, columns] for t in training])
        del samples
        truth = np.stack([sample_cells(t, settings.CELLS_PER_TARGET)[:, columns] for t in heldout])
        controls = controls[:, columns]
    finally:
        data.file.close()

    # Load direct STRING connections with the same rule as simple_knn. The
    # graph uses gene identities only; held-out response values are not used.
    config.STRING_INFO, config.STRING_LINKS = settings.STRING_INFO, settings.STRING_LINKS
    graph, nodes = string_network(set(training) | set(heldout))
    dummy_effects = pd.DataFrame({'unused': np.zeros(len(training))}, index=training)
    _, neighbors = predict(dummy_effects, heldout, graph, nodes, k=5, weighting='score')
    settings.PREPARED_DATA.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(settings.PREPARED_DATA / 'data.npz', fit=fit, reconstruction=reconstruction,
                        heldout=truth, fit_controls=controls[:settings.CONTROLS_PER_GROUP],
                        prediction_controls=controls[settings.CONTROLS_PER_GROUP:])
    neighbors.to_csv(settings.PREPARED_DATA / 'neighbors.csv', index=False)
    split = {'seed': settings.SPLIT_SEED, 'training_targets': training, 'heldout_targets': heldout,
             'selected_genes': genes, 'cells_per_target': settings.CELLS_PER_TARGET,
             'check_cells': settings.CHECK_CELLS, 'controls_per_group': settings.CONTROLS_PER_GROUP,
             'panel_rule': 'top absolute mean training-target effects from sampled fitting cells only',
             'note': 'Internal validation split of training data; not final test data.'}
    (settings.PREPARED_DATA / 'split.json').write_text(json.dumps(split, indent=2) + '\n')
    print(f'Saved private internal pilot data to {settings.PREPARED_DATA}')


if __name__ == '__main__':
    main()
