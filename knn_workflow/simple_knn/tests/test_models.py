"""Small examples for the scientific behavior that must survive refactoring."""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from baselines.mean_effect import predict as mean_effect
from baselines.no_change import predict as no_change
from common import normalized_counts
from direct_knn import predict as direct
from dsd_knn import predict as dsd


class ModelChecks(unittest.TestCase):
    def setUp(self):
        self.train = pd.DataFrame([[2., 0.], [0., 4.]], index=['A', 'B'], columns=['g1', 'g2'])
        self.nodes = {'A': 0, 'B': 1, 'Q': 2, 'isolated': 3}
        self.graph = sparse.csr_matrix([[0, 0, .8, 0], [0, 0, .4, 0], [.8, .4, 0, 0], [0, 0, 0, 0]])

    def test_normalize_each_cell_before_log(self):
        x = normalized_counts([[1, 3], [2, 2]]).toarray()
        np.testing.assert_allclose(x, np.log1p([[2500, 7500], [5000, 5000]]))

    def test_baselines(self):
        np.testing.assert_array_equal(no_change(self.train, ['Q']), [[0, 0]])
        np.testing.assert_array_equal(mean_effect(self.train, ['Q']), [[1, 2]])

    def test_direct_weights_scores_and_fallback(self):
        effects, neighbors = direct(self.train, ['Q', 'isolated'], self.graph, self.nodes, weighting='score')
        np.testing.assert_allclose(effects.loc['Q'], [4 / 3, 4 / 3])
        np.testing.assert_allclose(effects.loc['isolated'], [1, 2])
        np.testing.assert_allclose(neighbors.loc[neighbors.target == 'Q', 'score'], [.8, .4])
        np.testing.assert_allclose(neighbors.loc[neighbors.target == 'Q', 'weight'], [2 / 3, 1 / 3])
        self.assertTrue(neighbors.loc[neighbors.target == 'isolated', 'fallback'].item())

    def test_dsd_selects_training_neighbors_and_falls_back(self):
        effects, neighbors = dsd(self.train, ['Q', 'isolated'], self.graph, self.nodes, k=2)
        np.testing.assert_allclose(effects.loc['Q'], [1, 2])
        np.testing.assert_allclose(effects.loc['isolated'], [1, 2])
        self.assertEqual(set(neighbors.loc[neighbors.target == 'Q', 'neighbor']), {'A', 'B'})
        self.assertTrue(neighbors.loc[neighbors.target == 'isolated', 'fallback'].item())


if __name__ == '__main__':
    unittest.main()
