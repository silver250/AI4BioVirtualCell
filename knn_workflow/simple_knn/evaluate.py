"""Evaluate saved predicted cells against held-out validation using cell-eval2.

MAE uses mean expression (lower is better); PDS tests target discrimination
(higher is better); DE overlap compares differentially expressed genes (higher
is better). DE depends on the model's predicted-cell distribution assumption.
"""
import argparse
from pathlib import Path
import anndata as ad
from cell_eval2 import EvalConfig, aggregate_metrics, compute_metrics
from cell_eval2.config import DEParams
from common import normalized_counts
import config


def evaluate(model):
    output = Path(config.OUTPUT) / model
    predicted = ad.read_h5ad(output / 'predictions.h5ad')
    # Full validation data is loaded into memory. Use validation, never test,
    # while choosing models. Both datasets must have the same gene order.
    observed = ad.read_h5ad(config.VALIDATION)
    if not predicted.var_names.equals(observed.var_names):
        raise ValueError('Predicted and validation gene names/order must match')
    observed.X = normalized_counts(observed.X)
    settings = EvalConfig(metrics='vcc', pert_col='target_gene', control=config.CONTROL,
                          input_type='lognorm', target_sum=10000, autodetect_input_type=False,
                          control_source='real', device='cpu', num_threads=1,
                          de=DEParams(backend='scanpy'))
    scores = compute_metrics(predicted, observed, config=settings)
    summary = aggregate_metrics(scores)
    scores.write_csv(output / 'scores_per_target.csv')
    summary.write_csv(output / 'scores_summary.csv')
    print(summary)
    return scores, summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', help='output folder name, e.g. direct_score')
    evaluate(parser.parse_args().model)
