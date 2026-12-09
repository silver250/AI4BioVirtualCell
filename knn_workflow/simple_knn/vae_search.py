"""Optional small search on an INTERNAL validation split, not the test set.

Runs the same small VAE architecture with two objectives and saves every run.
The values are a starting grid, not an assertion that they are optimal.
"""
import argparse
import csv
import itertools
import json
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True, help='New output directory')
    parser.add_argument('--latent-dims', type=int, nargs='+', default=[16, 32])
    parser.add_argument('--variances', type=float, nargs='+', default=[0.03125, 1.0])
    parser.add_argument('--kl-weights', type=float, nargs='+', default=[0.00005, 0.0625])
    parser.add_argument('--seeds', type=int, nargs='+', default=[2026])
    parser.add_argument('--epochs', type=int, default=20)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('output already exists; choose a new directory')
    args.output.mkdir(parents=True, exist_ok=False)
    script = Path(__file__).with_name('vae_test.py')
    rows = []
    choices = [('standard', v) for v in args.variances] + [('scgen', w) for w in args.kl_weights]
    for number, ((objective, value), latent, seed) in enumerate(itertools.product(choices, args.latent_dims, args.seeds), 1):
        folder = args.output / f'run_{number:03d}'
        option = '--observation-variance' if objective == 'standard' else '--kl-weight'
        command = [sys.executable, str(script), '--input', str(args.input), '--output', str(folder),
                   '--objective', objective, option, str(value), '--latent-dim', str(latent),
                   '--seed', str(seed), '--epochs', str(args.epochs)]
        print(f'Running {folder}: {objective}, parameter={value}, latent={latent}, seed={seed}', flush=True)
        subprocess.run(command, check=True)
        summary = json.loads((folder / 'summary.json').read_text())
        rows.append({'run': folder.name, 'objective': objective, 'parameter': value, 'latent_dim': latent,
                     'seed': seed, **summary['mean_expression_mae']})
        # Save incrementally so successful runs remain visible after a failure.
        with (args.output / 'comparison.csv').open('w', newline='') as file:
            writer = csv.DictWriter(file, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
    print(f'Saved {len(rows)} runs to {args.output}. Results are exploratory; do not select on test data.')


if __name__ == '__main__':
    main()
