# KNN validation: simple Python draft

Predict responses for held-out knockdown targets using training responses and a
STRING network. Edit `config.py`, run one model, and evaluate it:

```bash
# From knn_workflow, install the pinned Python 3.12 environment once:
uv sync --locked
cd simple_knn
uv run python best_ablations/direct_score.py
uv run python evaluate.py direct_score
```

Run the two reference baselines in the same way:

```bash
uv run python baselines/no_change.py
uv run python evaluate.py no_change
uv run python baselines/mean_effect.py
uv run python evaluate.py mean_effect
```

No change predicts zero response; mean effect predicts the same equal-weight
average of all training-target responses for every held-out target.

Run the small model checks from `knn_workflow` with:

```bash
uv run python -m unittest discover -s simple_knn/tests
```

Use `direct_knn.py` or `dsd_knn.py` for the two architectures, or a script in
`best_ablations/` for one of the strongest previously observed variants. Use
that script's output folder name as the argument to `evaluate.py`. Each run
writes predicted cells, predicted effects, selected neighbors, and evaluation
scores under `results/<model>/`. Output folders must not already exist: move or
rename an earlier result before rerunning. Paths in `config.py` are resolved from
this directory. Keep local data and outputs private and outside version control.

## Interactive marimo walkthroughs

After editing `config.py`, from the `simple_knn` directory run either:

```bash
uv run marimo edit notebooks/direct_knn_marimo.py
uv run marimo edit notebooks/dsd_knn_marimo.py
```

Each notebook explains its architecture, displays the actual Python prediction
function, and lets you choose a variant. Run the model and evaluation with the
separate buttons; opening a notebook does not start those calculations. The
notebooks call the same model and evaluation functions as the scripts. Restart
the notebook kernel after changing `config.py` or a Python model file. The same
output-directory and full-cell evaluation memory limitations apply.

The three best-ablation scripts lead on different metrics, so none is claimed to
be the overall winner. Their comments give the existing exploratory results;
those numbers used all real validation cells and a separate memory-bounded DE
calculation, and are not a guarantee for new data or this implementation.

## Data and assumptions

- Training and validation are separate H5AD files with raw nonnegative integer
  counts in `X`, matching unique gene names in the same order, and `obs.target_gene`.
  Both need `non-targeting` controls, and validation targets must be absent from
  training. This is designed for the VCC data format, not arbitrary H5AD files.
- STRING human v12.0 protein info, combined links, and (for the evidence model)
  detailed links are needed. All target names must match unique preferred names.
- Training cells are normalized to 10,000 counts and log1p-transformed before
  taking target minus control means. Models use only training responses and
  validation target names. If no network neighbor is eligible they use the
  mean training effect. Test responses stay held out during model selection.
- A model adds each predicted mean effect to the same 500 sampled training
  controls and clips negatives to zero. This assumes control-like variation and
  affects DE; it is not a simulation of real single-cell variation.
- `evaluate.py` uses cell-eval2's VCC profile, Scanpy DE backend and all real
  validation cells, including controls. It loads validation into memory; full
  DE can require substantial RAM and runtime. Full-data feasibility and parity
  with the previous memory-bounded DE calculation remain to be verified.

The separate `common.py` contains shared I/O and normalization, not another run
step. The earlier implementation remains available on the `knn-validation-review`
branch for comparison.
