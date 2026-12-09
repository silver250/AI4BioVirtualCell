# Small VAE + STRING kNN pilot

This is an **internal validation pilot**, not an official test run. It predicts
targets held out from the VCC training data. All models use the same sampled
controls, target split, training-selected gene panel, and top-five one-hop
STRING neighbors (combined confidence at least 0.4, confidence-weighted).
Targets with no eligible neighbor use the mean training effect.

Each fit makes both predictions with the **same trained VAE**: decoded controls
with no shift, and decoded controls after adding a STRING kNN latent shift. It
also reports no-change, expression-space kNN, and mean-latent-shift baselines.

## Two objectives

- `standard`: Gaussian negative ELBO, `reconstruction NLL + KL`, with fixed
  observation variance (default 1.0). Changing variance changes the assumed
  observation noise, while the KL coefficient remains 1.
- `scgen`: `0.5 * sum(squared error) + 0.5 * kl_weight * KL`, per cell,
  averaged over cells. Default `kl_weight=0.00005` copies the loss formula and
  default from the current [scGen implementation](https://github.com/theislab/scgen/blob/master/scgen/_scgenvae.py).
  The [paper](https://www.nature.com/articles/s41592-019-0494-8) describes a
  weighted KL objective. This is **not a full scGen reproduction**: both
  options use our small one-hidden-layer VAE and our unseen-target STRING
  extension, with shared preprocessing and network selection. Weighted loss is
  not the standard ELBO. Each objective requires its own trained VAE.

Both use posterior means and deterministic decoder outputs for prediction.
They do not establish realistic cell variability, differential expression,
or calibrated uncertainty. The Gaussian is a simple approximation for
log-normalized expression, not a raw-count model.

## Prepare and run

Use a Python environment with NumPy, pandas, SciPy, AnnData, and PyTorch.
The existing locked simple-kNN environment does not include PyTorch; install it
separately in your chosen environment. Keep inputs and results out of Git.

1. Open `settings.py` and set the three input paths. The preparation sizes,
   single-run settings, and search lists are in the same file.
2. From this folder, run `python prepare.py` once.
3. Run `python model.py` for one VAE, or `python search.py` for the lists of
   variants in `settings.py`. To run both objectives once, list one value for
   each objective and one latent size in the search settings.

`prepare.py` reuses normalization and direct STRING kNN from the neighboring
`simple_knn` folder. The VAE files are separate; the KNN folder must remain
present in the checkout.

Every output directory must be new. Preparation defaults to 20 held-out
targets, 30 sampled cells per target, 100 controls per group, and 1,000 genes.
It normalizes by each cell's library size **before** selecting genes. The panel
uses mean absolute effects from training-target fitting cells only, not the
held-out targets. The sampled dense training cells and STRING graph still use
memory; these defaults are not a guarantee for an arbitrary large dataset.
Change the sizes in `settings.py`. Input must contain raw integer counts and
`obs.target_gene`, including `non-targeting` controls. STRING names must match
all target names exactly; otherwise preparation stops and reports the problem.

Prepared `data.npz` contains sampled held-out expression and must remain
private. Never pass an official test file to preparation or a search. Sampled
cells may be insufficient to estimate subtle effects reliably.

## Optional small search

The search lists in `settings.py` default to latent sizes `[16, 32]`, standard
variances `[0.03125, 1.0]`, scGen KL weights `[0.00005, 0.0625]`, and one
training seed. `python search.py` runs eight combinations and saves every result, including individual
target scores and a comparison CSV. The ranges are starting values. The value
0.0625 in the scGen convention and variance 0.03125 in the standard-ELBO
convention have the same relative reconstruction/KL balance, although the
total loss scale differs. Loss values themselves should not be compared across
objectives or variance settings as model-selection scores.

Choose settings using internal target-held-out validation, including comparisons
to no shift and the simple baselines. Repeatedly selecting on one small split
can overfit it: repeat target splits and seeds if feasible, and freeze the
procedure before any final held-out test. This pilot reports mean expression
MAE only; PDS, full-gene evaluation, and differential expression are not yet
implemented. Time and memory on a larger dataset must be measured.
