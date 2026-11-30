"""Interactive walkthrough of the direct STRING KNN models."""

import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell
def _():
    import inspect
    import sys
    from pathlib import Path
    import marimo as mo

    # Import the same Python functions used by the command-line workflow.
    sys.path.insert(0, str(mo.notebook_dir().parent))
    import config
    import direct_knn
    import evaluate

    return Path, config, direct_knn, evaluate, inspect, mo


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Direct KNN: predict a held-out knockdown

    For each unseen target, find up to five directly connected training targets
    in STRING, then combine their observed training responses gene by gene.
    Only training responses are used for prediction; validation responses are
    read later for evaluation. A target with no eligible neighbor receives the
    mean training effect.

    **Assumption:** STRING confidence describes a functional association. It
    is not a measured knockdown effect and does not prove a physical interaction.
    """)
    return


@app.cell(hide_code=True)
def _(Path, config, mo):
    mo.md(f'''
    ## 1. Check the data paths

    Edit `config.py` in the parent `simple_knn` folder, then restart the kernel to apply
    changes. Run marimo from `simple_knn` so relative paths resolve as shown.

    - Training: `{config.TRAIN}`
    - Validation: `{config.VALIDATION}`
    - STRING protein info: `{config.STRING_INFO}`
    - STRING combined links: `{config.STRING_LINKS}`
    - STRING detailed links (evidence model only): `{config.STRING_DETAILED}`
    - Output directory: `{Path(config.OUTPUT).resolve()}`

    Inputs must meet the VCC-format requirements described in `README.md`.
    Keep official test responses held out while selecting a model.
    ''')
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Understand the prediction

    1. Normalize training cells and subtract the non-targeting control mean to
       obtain one response vector per training target.
    2. Keep direct STRING edges with combined confidence at least 0.4. Select
       up to five training neighbors, breaking tied scores by gene name.
    3. Average their response vectors, either equally or using normalized
       STRING scores. The evidence variant requires nonzero experimental or
       curated-database support before selecting neighbors.
    4. Save the mean effects and selected neighbors. To make predicted cells,
       add each effect to the same sampled training controls and clip negatives
       to zero. This assumes control-like variation and affects DE evaluation.

    The prediction function below is the actual Python implementation, shown
    from `direct_knn.py`; edit that file to change the model logic.
    """)
    return


@app.cell
def _(direct_knn, inspect, mo):
    mo.md('```python\n' + inspect.getsource(direct_knn.predict) + '\n```')
    return


@app.cell
def _(mo):
    variant = mo.ui.dropdown(
        options={
            'Equal weights': 'direct_equal',
            'Score weights (best saved KNN PDS)': 'direct_score',
            'Evidence-filtered equal weights (best saved DE overlap)': 'evidence_equal',
        },
        value='Equal weights',
        label='Model variant',
    )
    variant
    return (variant,)


@app.cell
def _(mo):
    predict_button = mo.ui.run_button(label='Run model and save predictions')
    predict_button
    return (predict_button,)


@app.cell
def _(direct_knn, mo, predict_button, variant):
    mo.stop(not predict_button.value, mo.md('Click the button to calculate predictions.'))
    # The button prevents expensive work from running when the notebook opens.
    direct_knn.run(
        name=variant.value,
        weighting='score' if variant.value == 'direct_score' else 'equal',
        evidence=variant.value == 'evidence_equal',
    )
    mo.md(f'Saved predictions, effects, and neighbor details for `{variant.value}`.')
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Evaluate with cell-eval2

    The button below evaluates the selected model's *saved* predictions against
    all validation cells using expression MAE, PDS, and DE overlap. Full-cell
    DE can require substantial memory and runtime; feasibility and parity on
    the full dataset remain unverified. Output folders cannot already exist
    when running a model; rename or move an old folder before rerunning it.
    """)
    return


@app.cell
def _(mo):
    evaluate_button = mo.ui.run_button(label='Evaluate saved predictions')
    evaluate_button
    return (evaluate_button,)


@app.cell
def _(evaluate, evaluate_button, mo, variant):
    mo.stop(not evaluate_button.value, mo.md('Click the button to evaluate the selected model.'))
    _, summary = evaluate.evaluate(variant.value)
    summary
    return


if __name__ == "__main__":
    app.run()
