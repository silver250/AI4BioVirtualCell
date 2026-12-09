"""Best DE overlap among saved models: 0.1787 in exploratory validation.

Direct top-5 STRING neighbors are equally weighted, with combined confidence
>= 0.4 and nonzero experimental or curated-database support. MAE 0.01583;
PDS 0.5873. The support rule is permissive and does not prove direct binding.
"""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from direct_knn import run

if __name__ == '__main__':
    run(name='evidence_equal', evidence=True)
