"""Run the small search listed in settings.py on internal validation targets."""
import csv
import itertools
import json

import settings
from model import run


def main():
    if settings.SEARCH_OUTPUT.exists():
        raise ValueError('Search output exists; choose a new folder in settings.py')
    settings.SEARCH_OUTPUT.mkdir(parents=True)

    # The standard VAE changes observation variance; the scGen-style VAE
    # changes KL weight. Both use the same architecture and target split.
    choices = [('standard', value) for value in settings.OBSERVATION_VARIANCES]
    choices += [('scgen', value) for value in settings.KL_WEIGHTS]
    combinations = itertools.product(choices, settings.LATENT_DIMS, settings.TRAINING_SEEDS)
    rows = []
    for number, ((objective, value), latent_dim, seed) in enumerate(combinations, 1):
        folder = settings.SEARCH_OUTPUT / f'run_{number:03d}'
        variance = value if objective == 'standard' else settings.OBSERVATION_VARIANCE
        kl_weight = value if objective == 'scgen' else settings.KL_WEIGHT
        print(f'Running {folder.name}: {objective}, value={value}, latent={latent_dim}, seed={seed}', flush=True)
        run(settings.PREPARED_DATA, folder, objective, latent_dim, variance, kl_weight, seed, settings.EPOCHS)

        summary = json.loads((folder / 'summary.json').read_text())
        rows.append({'run': folder.name, 'objective': objective, 'parameter': value,
                     'latent_dim': latent_dim, 'seed': seed, **summary['mean_expression_mae']})
        # Keep the successful results if a later run fails.
        with (settings.SEARCH_OUTPUT / 'comparison.csv').open('w', newline='') as file:
            writer = csv.DictWriter(file, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
    print(f'Saved {len(rows)} exploratory runs to {settings.SEARCH_OUTPUT}')


if __name__ == '__main__':
    main()
