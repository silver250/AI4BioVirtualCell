"""Prepare a small, target-held-out VAE pilot from VCC training data only.

Example: python vae_prepare.py --train /path/train.h5ad --string-info /path/info.txt.gz
         --string-links /path/links.txt.gz --output /path/new_pilot

This makes an INTERNAL validation split of the training targets. Never pass an
official test file. Only fitting targets select genes and contribute neighbors.
Output includes held-out responses for later evaluation: keep it private and
never use it as the final test set. The data are sampled for a small CPU pilot.
"""
import argparse
import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

import config
from common import normalized_counts, string_network
from direct_knn import predict


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--train', type=Path, required=True)
    parser.add_argument('--string-info', type=Path, required=True)
    parser.add_argument('--string-links', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True, help='New directory; must not already exist')
    parser.add_argument('--seed', type=int, default=2026)
    parser.add_argument('--heldout-targets', type=int, default=20)
    parser.add_argument('--cells-per-target', type=int, default=30)
    parser.add_argument('--check-cells', type=int, default=5)
    parser.add_argument('--controls-per-group', type=int, default=100)
    parser.add_argument('--genes', type=int, default=1000)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('output already exists; choose a new directory')
    if min(args.heldout_targets, args.cells_per_target, args.check_cells, args.controls_per_group, args.genes) < 1 or args.check_cells >= args.cells_per_target:
        parser.error('counts must be positive and check-cells must be less than cells-per-target')

    rng = np.random.default_rng(args.seed)
    data = ad.read_h5ad(args.train, backed='r')
    try:
        if not data.var_names.is_unique:
            raise ValueError('Training gene names must be unique')
        if args.genes > data.n_vars:
            raise ValueError('Requested gene panel is larger than input')
        labels = data.obs['target_gene'].astype(str).to_numpy()
        targets = sorted(set(labels) - {config.CONTROL})
        if args.heldout_targets >= len(targets):
            raise ValueError('Must leave at least one training target')
        heldout = sorted(rng.choice(targets, args.heldout_targets, replace=False).tolist())
        training = sorted(set(targets) - set(heldout))

        def sample_cells(label, count):
            # Read only sampled cells. Library-size normalization uses ALL genes
            # before selecting the panel; controls and perturbations are unpaired.
            available = np.flatnonzero(labels == label)
            if len(available) < count:
                raise ValueError(f'{label} has {len(available)} cells, needs {count}')
            chosen = np.sort(rng.choice(available, count, replace=False))
            return normalized_counts(data.X[chosen]).toarray().astype(np.float32)

        controls = sample_cells(config.CONTROL, 2 * args.controls_per_group)
        # Sample training targets first; no held-out response contributes to the
        # panel. This pilot loads sampled dense cells, not the complete matrix.
        fit_count = args.cells_per_target - args.check_cells
        samples = {target: sample_cells(target, args.cells_per_target) for target in training}
        control_mean = controls[:args.controls_per_group].mean(axis=0)
        response_strength = np.mean([np.abs(samples[t][:fit_count].mean(axis=0) - control_mean) for t in training], axis=0)
        names = np.asarray(data.var_names.astype(str))
        # Alphabetical tie-breaking makes panel selection reproducible.
        columns = np.lexsort((names, -response_strength))[:args.genes]
        genes = names[columns].tolist()
        fit = np.stack([samples[t][:fit_count, columns] for t in training])
        reconstruction = np.stack([samples[t][fit_count:, columns] for t in training])
        del samples
        truth = np.stack([sample_cells(t, args.cells_per_target)[:, columns] for t in heldout])
        controls = controls[:, columns]
    finally:
        data.file.close()

    # Load direct STRING connections with the same rule as simple_knn. The
    # graph uses gene identities only; held-out response values are not used.
    config.STRING_INFO, config.STRING_LINKS = args.string_info, args.string_links
    graph, nodes = string_network(set(training) | set(heldout))
    dummy_effects = pd.DataFrame({'unused': np.zeros(len(training))}, index=training)
    _, neighbors = predict(dummy_effects, heldout, graph, nodes, k=5, weighting='score')
    args.output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(args.output / 'data.npz', fit=fit, reconstruction=reconstruction,
                        heldout=truth, fit_controls=controls[:args.controls_per_group],
                        prediction_controls=controls[args.controls_per_group:])
    neighbors.to_csv(args.output / 'neighbors.csv', index=False)
    split = {'seed': args.seed, 'training_targets': training, 'heldout_targets': heldout,
             'selected_genes': genes, 'cells_per_target': args.cells_per_target,
             'check_cells': args.check_cells, 'controls_per_group': args.controls_per_group,
             'panel_rule': 'top absolute mean training-target effects from sampled fitting cells only',
             'note': 'Internal validation split of training data; not final test data.'}
    (args.output / 'split.json').write_text(json.dumps(split, indent=2) + '\n')
    print(f'Saved private internal pilot data to {args.output}')


if __name__ == '__main__':
    main()
