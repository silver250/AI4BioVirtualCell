"""Best KNN PDS in the saved exploratory validation comparison: 0.5943.

Direct STRING neighbors (confidence >= 0.4), top 5, weighted by confidence.
MAE 0.01549; DE overlap 0.1738. Score weighting assumes association confidence
is useful as a response weight. Other variants lead on MAE or DE overlap.
"""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from direct_knn import run

if __name__ == '__main__':
    run(name='direct_score', weighting='score')
