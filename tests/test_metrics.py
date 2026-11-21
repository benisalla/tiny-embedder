import numpy as np

from tiny_embedder.bm25 import BM25
from tiny_embedder.metrics import chance_metrics, ranking_metrics, retrieval_metrics
from tiny_embedder.training import cross_modal_metrics


def test_ranking_metrics_by_hand():
    ranked = np.array([[3, 1, 2, 0], [0, 1, 2, 3]])
    rel = [{1: 1}, {2: 1, 3: 1}]
    m = ranking_metrics(ranked, rel, ks=(1, 2, 4))
    assert m["R@1"] == 0 and m["R@2"] == 0.5 * (1 + 0) and m["R@4"] == 1.0
    assert abs(m["MRR@10"] - 0.5 * (1 / 2 + 1 / 3)) < 1e-9
    hit = ranking_metrics(ranked, rel, ks=(3,), hit=True)
    assert hit["R@3"] == 1.0
    perfect = ranking_metrics(np.array([[0, 1]]), [{0: 2, 1: 1}], ks=(1,))
    assert abs(perfect["nDCG@10"] - 1.0) < 1e-9


def test_retrieval_with_vectors():
    X = np.eye(5, dtype=np.float32)
    m = retrieval_metrics(X, X, [{i: 1} for i in range(5)], ks=(1,))
    assert m["R@1"] == 1.0 and m["MRR@10"] == 1.0


def test_cross_modal_and_chance():
    X = np.eye(3, dtype=np.float32)
    T = np.repeat(X, 2, axis=0)  # two captions per item
    m = cross_modal_metrics(T, X, [0, 0, 1, 1, 2, 2], ks=(1,))
    assert m["text->R@1"] == 1.0 and m["->text R@1"] == 1.0
    c = chance_metrics(100, [{0: 1}] * 10, ks=(1, 10))
    assert abs(c["R@1"] - 0.01) < 1e-9 and abs(c["R@10"] - 0.10) < 1e-9


def test_bm25_ranks_word_overlap_first():
    docs = ["the cat sat on the mat", "dogs bark at night", "a cat and a dog are friends", "stock markets fell"]
    bm = BM25(docs)
    top = bm.top_k(["cat mat", "dog bark", "markets"], k=2)
    assert top[0][0] == 0 and top[1][0] == 1 and top[2][0] == 3
    try:  # same order as the rank_bm25 package, when it is installed
        from rank_bm25 import BM25Okapi
        from tiny_embedder.bm25 import words
        ref = BM25Okapi([words(d) for d in docs], k1=0.9, b=0.4)
        assert np.argmax(ref.get_scores(words("cat mat"))) == 0
    except ImportError:
        pass
