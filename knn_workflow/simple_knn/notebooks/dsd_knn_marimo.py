"""Interactive walkthrough of diffusion-state-distance KNN."""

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
    import dsd_knn
    import evaluate

    return Path, config, dsd_knn, evaluate, inspect, mo


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # DSD KNN: predict from network neighborhoods

    A direct edge is not required. Instead, compare how random walks spread
    through the full STRING network from a held-out target and from each
    training target. Average the responses of the closest training targets.
    Validation responses are used for evaluation, not for prediction.

    **Assumption:** Similar network neighborhoods may have similar knockdown
    responses. A small diffusion distance does not establish that they do.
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
    - Output directory: `{Path(config.OUTPUT).resolve()}`

    Inputs must meet the VCC-format requirements in `README.md`. Keep official
    test responses held out while selecting a model.
    ''')
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Understand the prediction

    1. Normalize training cells and subtract the non-targeting control mean to
       obtain a response vector for each training target.
    2. Build the full STRING graph with confidence at least 0.4. Start a walk
       at each training and held-out target; at each of six steps, follow edges
       in proportion to their scores. Sum the probabilities of visiting each
       network protein across the start and all six steps.
    3. Compare visit profiles using the sum of absolute differences. Select the
       closest eligible training targets and average their effects equally. If
       no target qualifies, use the mean training effect.
    4. Save the mean effects and chosen neighbors. Predicted cells are sampled
       training controls plus the effect, clipped at zero. This assumes
       control-like variation and affects DE evaluation.

    The function below is shown directly from `dsd_knn.py`; edit that file to
    change the model logic.
    """)
    return


@app.cell
def _(dsd_knn, inspect, mo):
    mo.md('```python\n' + inspect.getsource(dsd_knn.predict) + '\n```')
    return


@app.cell
def _(mo):
    variant = mo.ui.dropdown(
        options={
            'Five neighbors': 'dsd_equal',
            'Ten neighbors (best saved KNN expression MAE)': 'dsd_equal_k10',
        },
        value='Five neighbors',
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
def _(dsd_knn, mo, predict_button, variant):
    mo.stop(not predict_button.value, mo.md('Click the button to calculate predictions.'))
    # The button prevents expensive work from running when the notebook opens.
    dsd_knn.run(name=variant.value, k=10 if variant.value == 'dsd_equal_k10' else 5)
    mo.md(f'Saved predictions, effects, and neighbor details for `{variant.value}`.')
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Evaluate with cell-eval2

    Evaluate the selected model's saved predictions against all validation
    cells using expression MAE, PDS, and DE overlap. Full-cell DE can require
    substantial memory and runtime; feasibility and parity on the full dataset
    remain unverified. Output folders cannot already exist when running a model;
    rename or move an old folder before rerunning it.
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
