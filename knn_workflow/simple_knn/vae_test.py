"""Small VAE with direct STRING kNN and two selectable training objectives.

Run on the existing internal pilot (requires NumPy and CPU PyTorch):
    python vae_test.py --input /path/to/vae_internal_pilot_v1 --output /path/to/new_results

The input folder is the output of knn/vae_pilot/prepare.py: data.npz,
split.json, and neighbors.csv. Gene selection, cell sampling, and STRING edge
preparation happen there. This script trains once, then compares no shift with
STRING kNN shifts using that same VAE, controls, and held-out targets. It also
reports no-change and expression-space kNN baselines. It is an internal pilot,
not a full-data or cell-eval2 pipeline; it does not read official test data.

All expression values are log1p library-size-normalized values, not counts.
Predictions use posterior means and deterministic decoder means. They should
not be presented as samples from a validated biological cell distribution.
"""
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


class VAE(nn.Module):
    """Encode a cell as a Gaussian; decode a latent state to expression."""
    def __init__(self, genes, hidden=128, latent=16):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(genes, hidden), nn.ReLU())
        self.mean = nn.Linear(hidden, latent)
        self.log_variance = nn.Linear(hidden, latent)
        self.decoder = nn.Sequential(nn.Linear(latent, hidden), nn.ReLU(),
                                     nn.Linear(hidden, genes), nn.Softplus())

    def encode(self, x):
        hidden = self.encoder(x)
        return self.mean(hidden), self.log_variance(hidden).clamp(-10, 10)

    def forward(self, x):
        mean, log_variance = self.encode(x)
        z = mean + torch.exp(0.5 * log_variance) * torch.randn_like(mean)
        return self.decoder(z), mean, log_variance


def vae_loss(x, reconstruction, mean, log_variance, objective, observation_variance, kl_weight):
    """Return loss, reconstruction term, and KL (all averaged over cells).

    Standard: negative ELBO with fixed-variance Gaussian observations. scgen:
    match the current scGen code's 0.5*SSE + 0.5*kl_weight*KL. The latter is
    a weighted objective, not the standard ELBO when kl_weight is not 2.
    Both sum over genes or latent dimensions before averaging across cells.
    """
    kl = (-0.5 * (1 + log_variance - mean.square() - log_variance.exp())).sum(dim=1).mean()
    sse = (x - reconstruction).square().sum(dim=1).mean()
    if objective == 'standard':
        reconstruction_term = sse / (2 * observation_variance) + x.shape[1] * 0.5 * math.log(2 * math.pi * observation_variance)
        return reconstruction_term + kl, reconstruction_term, kl
    if objective == 'scgen':
        reconstruction_term = 0.5 * sse
        return reconstruction_term + 0.5 * kl_weight * kl, reconstruction_term, kl
    raise ValueError('Unknown VAE objective')


def neighbor_weights(path, training, heldout):
    """Top 5 direct STRING links >= 0.4, weighted by their confidence.

    Input contains prepared STRING edges. Only training targets can contribute.
    If no edge qualifies, use the equal-weight mean of all training effects.
    Confidence expresses association, not the size or direction of an effect.
    """
    with path.open(newline='') as file:
        edges = list(csv.DictReader(file))
    weights = np.zeros((len(heldout), len(training)), dtype=np.float32)
    used = []
    for row, target in enumerate(heldout):
        candidates = [(float(e['score']), e['neighbor']) for e in edges
                      if e['target'] == target and e['neighbor'] in training and float(e['score']) >= 0.4]
        if len({name for _, name in candidates}) != len(candidates):
            raise ValueError(f'Duplicate STRING neighbor for {target}')
        selected = sorted(candidates, key=lambda item: (-item[0], item[1]))[:5]
        if not selected:
            weights[row] = 1 / len(training)
            used.append({'target': target, 'neighbor': '', 'score': '', 'weight': '', 'fallback': True})
            continue
        total = sum(score for score, _ in selected)
        for score, name in selected:
            weight = score / total
            weights[row, training.index(name)] = weight
            used.append({'target': target, 'neighbor': name, 'score': score, 'weight': weight, 'fallback': False})
    return weights, used


def write_rows(path, rows):
    with path.open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--input', type=Path, required=True, help='Prepared internal pilot directory')
    parser.add_argument('--output', type=Path, required=True, help='New output directory; must not exist')
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--seed', type=int, default=2026)
    parser.add_argument('--objective', choices=('standard', 'scgen'), default='standard',
                        help='Standard negative ELBO or current scGen implementation loss')
    parser.add_argument('--latent-dim', type=int, default=16)
    parser.add_argument('--observation-variance', type=float, default=1.0,
                        help='Standard objective only: fixed Gaussian variance')
    parser.add_argument('--kl-weight', type=float, default=0.00005,
                        help='scGen objective only: current scGen code default')
    args = parser.parse_args()
    if args.epochs < 1 or args.latent_dim < 1 or not np.isfinite(args.observation_variance) or args.observation_variance <= 0 or not np.isfinite(args.kl_weight) or args.kl_weight < 0:
        parser.error('epochs, latent size and variance must be positive; KL weight must be nonnegative')
    if args.output.exists():
        parser.error('output already exists; choose a new directory')

    split = json.loads((args.input / 'split.json').read_text())
    training, heldout = split['training_targets'], split['heldout_targets']
    if not training or not heldout or len(set(training)) != len(training) or len(set(heldout)) != len(heldout) or set(training) & set(heldout):
        raise ValueError('Training and held-out target names must be unique and disjoint')
    with np.load(args.input / 'data.npz', allow_pickle=False) as archive:
        data = {key: archive[key].astype(np.float32) for key in
                ('fit', 'reconstruction', 'heldout', 'fit_controls', 'prediction_controls')}
    fit, check, truth = data['fit'], data['reconstruction'], data['heldout']
    controls, prediction_controls = data['fit_controls'], data['prediction_controls']
    if fit.ndim != 3 or check.ndim != 3 or truth.ndim != 3 or controls.ndim != 2 or prediction_controls.ndim != 2:
        raise ValueError('Expected target-by-cell-by-gene arrays and cell-by-gene control arrays')
    if len(fit) != len(training) or len(check) != len(training) or len(truth) != len(heldout):
        raise ValueError('Array target dimensions must match split.json')
    genes = fit.shape[-1]
    if any(a.shape[-1] != genes or not np.isfinite(a).all() or not a.size for a in data.values()):
        raise ValueError('All arrays must be nonempty, finite, and share the gene panel')
    weights, neighbors = neighbor_weights(args.input / 'neighbors.csv', training, heldout)

    # 1. Fit one VAE on training-target cells and training controls only.
    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    x_train = np.concatenate([fit.reshape(-1, genes), controls])
    loader = DataLoader(TensorDataset(torch.from_numpy(x_train)), batch_size=128, shuffle=True,
                        generator=torch.Generator().manual_seed(args.seed))
    model = VAE(genes, latent=args.latent_dim)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    history = []
    for epoch in range(args.epochs):
        model.train()
        totals = np.zeros(3)
        for (batch,) in loader:
            decoded, mean, log_variance = model(batch)
            loss, reconstruction, kl = vae_loss(batch, decoded, mean, log_variance, args.objective,
                                                args.observation_variance, args.kl_weight)
            if not torch.isfinite(loss):
                raise ValueError('Non-finite loss; training stopped')
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            totals += np.array([loss.item(), reconstruction.item(), kl.item()]) * len(batch)
        model.eval()
        with torch.no_grad():
            x_check = torch.from_numpy(check.reshape(-1, genes))
            check_mse = (model.decoder(model.encode(x_check)[0]) - x_check).square().mean().item()
        loss_mean, recon_mean, kl_mean = totals / len(x_train)
        history.append({'epoch': epoch + 1, 'loss': loss_mean,
                        'reconstruction_term': recon_mean, 'unweighted_kl': kl_mean,
                        'heldout_training_cell_reconstruction_mse': check_mse})
        print(f'Epoch {epoch + 1}: loss={loss_mean:.3f}, reconstruction={recon_mean:.3f}, KL={kl_mean:.3f}', flush=True)

    # 2. Estimate one group-level latent shift per training target. These are
    # differences between unrelated groups of cells, not paired trajectories.
    with torch.no_grad():
        def encode(x):
            return model.encode(torch.from_numpy(x))[0].numpy()

        def decode(z):
            return model.decoder(torch.from_numpy(z.astype(np.float32))).numpy()

        latent_controls = encode(controls).mean(axis=0)
        latent_targets = encode(fit.reshape(-1, genes)).reshape(len(training), fit.shape[1], -1).mean(axis=1)
        shifts = latent_targets - latent_controls
        encoded_controls = encode(prediction_controls)
        expression_shifts = fit.mean(axis=1) - controls.mean(axis=0)
        # Same VAE and prediction controls for both VAE variants.
        no_shift = decode(encoded_controls).mean(axis=0)
        predictions = {
            'no_change': np.tile(prediction_controls.mean(axis=0), (len(heldout), 1)),
            'expression_knn': np.stack([np.maximum(prediction_controls + shift, 0).mean(axis=0) for shift in weights @ expression_shifts]),
            'vae_no_shift': np.tile(no_shift, (len(heldout), 1)),
            'vae_mean_shift': np.tile(decode(encoded_controls + shifts.mean(axis=0)).mean(axis=0), (len(heldout), 1)),
            'vae_string_knn': np.stack([decode(encoded_controls + shift).mean(axis=0) for shift in weights @ shifts]),
        }
    # Held-out expression is used for scoring only, after all predictions exist.
    observed = truth.mean(axis=1)
    results = []
    for name, prediction in predictions.items():
        if not np.isfinite(prediction).all():
            raise ValueError(f'Non-finite predictions for {name}')
        for target, error in zip(heldout, np.abs(prediction - observed).mean(axis=1)):
            results.append({'model': name, 'target': target, 'mean_expression_mae': float(error)})

    args.output.mkdir(parents=True, exist_ok=False)
    write_rows(args.output / 'history.csv', history)
    write_rows(args.output / 'neighbors.csv', neighbors)
    write_rows(args.output / 'per_target.csv', results)
    np.savez_compressed(args.output / 'predicted_means.npz', **predictions)
    torch.save(model.state_dict(), args.output / 'vae_weights.pt')
    summary = {'seed': args.seed, 'epochs': args.epochs, 'objective': args.objective, 'latent_dim': args.latent_dim,
               'observation_variance': args.observation_variance if args.objective == 'standard' else None,
               'scgen_kl_weight': args.kl_weight if args.objective == 'scgen' else None,
               'loss': ('Gaussian reconstruction NLL plus KL' if args.objective == 'standard'
                        else '0.5 * summed squared error + 0.5 * kl_weight * KL'),
               'genes': genes, 'training_targets': len(training), 'heldout_targets': len(heldout),
               'mean_expression_mae': {name: float(np.abs(prediction - observed).mean()) for name, prediction in predictions.items()},
               'limitations': 'Internal target split; deterministic decoded means; no PDS, DE, or calibrated cell-distribution evaluation.'}
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    (args.output / 'split.json').write_text(json.dumps(split, indent=2) + '\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
