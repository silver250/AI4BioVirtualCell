"""Best KNN expression MAE in saved exploratory validation: 0.01467.

Average up to 10 nearest training targets by six-step diffusion distance.
PDS 0.5465 and DE overlap 0.1639 trail the leading direct KNN variants. The
no-change baseline has a lower MAE (0.01322) than every KNN in this comparison.
"""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dsd_knn import run

if __name__ == '__main__':
    run(name='dsd_equal_k10', k=10)
