from pathlib import Path
import numpy as np
from random import seed

TESTS_DATA_DIR = Path("./tests/data")

def test_gf():
    # load test data:
    A = np.load(TESTS_DATA_DIR / "barbell_adj.npy")
    true_emb = np.load(TESTS_DATA_DIR / "barbell_gf_emb.npy").astype("float32")
    X = np.load(TESTS_DATA_DIR / "starting_emb.npy")
    from gem.embedding.fast_gf import GraphFactorization
    gf = GraphFactorization(
        d=2,
        X=X, 
        max_iter=5000,
        eta=1e-4,
        regu=1.0,
        eps=-np.inf
    )
    gf.learn_embedding(A)

    assert (1 - (gf.get_embedding() == true_emb)).sum()

def test_gf_early_termination():
    # load test data:
    A = np.load(TESTS_DATA_DIR / "barbell_adj.npy")
    true_n_iter = np.load(TESTS_DATA_DIR / "true_num_iter.npy")
    X = np.load(TESTS_DATA_DIR / "starting_emb.npy")
    from gem.embedding.fast_gf import GraphFactorization
    gf = GraphFactorization(
        X=X, 
        max_iter=5000,
        eta=1e-4,
        regu=1.0,
        eps=1e-8
    )
    gf.learn_embedding(A)
    n_iter = 0
    losses = gf.get_losses()
    if losses is not None:
        n_iter = len(losses) 
    assert n_iter == true_n_iter
