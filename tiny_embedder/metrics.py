"""Retrieval metrics: Recall@k, MRR@10, nDCG@10 from a score matrix or from query / document vectors."""
import math

import numpy as np
import torch


def top_k(Q, D, k=100, chunk=1024, device="cpu"):
    """
        The k best documents for every query by dot product (cosine for L2-normalised vectors).

        Tensor          Type            Shape
        ===========================================================================
        Q               float           (nq, d)
        D               float           (nd, d)
        ---------------------------------------------------------------------------
        output          long            (nq, k)       document indices, best first
        ===========================================================================
    """
    Q, D = torch.as_tensor(Q, device=device).float(), torch.as_tensor(D, device=device).float()
    k = min(k, D.size(0))
    out = [torch.topk(Q[i:i + chunk] @ D.T, k, dim=1).indices.cpu() for i in range(0, Q.size(0), chunk)]
    return torch.cat(out).numpy()


def ranking_metrics(ranked, relevant, ks=(1, 5, 10, 100), hit=False):
    """
    ranked:   (nq, k) document indices, best first
    relevant: list (one per query) of {doc index: relevance > 0}
    hit=False: Recall@k = share of the relevant documents found in the top k (BEIR).
    hit=True:  Recall@k = 1 if at least one relevant document is in the top k (CLIP / CLAP papers).
    Also MRR@10 (1 / rank of the first relevant document) and nDCG@10 (graded, log2 discount).
    """
    out = {f"R@{k}": 0.0 for k in ks}
    mrr = ndcg = 0.0
    for row, rel in zip(ranked, relevant):
        row = list(row)
        for k in ks:
            found = sum(1 for d in row[:k] if d in rel)
            out[f"R@{k}"] += (found > 0) if hit else found / len(rel)
        first = next((r for r, d in enumerate(row[:10]) if d in rel), None)
        mrr += 1.0 / (first + 1) if first is not None else 0.0
        dcg = sum((2 ** rel[d] - 1) / math.log2(r + 2) for r, d in enumerate(row[:10]) if d in rel)
        ideal = sum((2 ** g - 1) / math.log2(r + 2) for r, g in enumerate(sorted(rel.values(), reverse=True)[:10]))
        ndcg += dcg / ideal if ideal else 0.0
    n = max(1, len(relevant))
    out = {k: v / n for k, v in out.items()}
    out["MRR@10"], out["nDCG@10"] = mrr / n, ndcg / n
    return out


def retrieval_metrics(Q, D, relevant, ks=(1, 5, 10, 100), hit=False, device="cpu"):
    return ranking_metrics(top_k(Q, D, max(ks), device=device), relevant, ks, hit)


def chance_metrics(n_docs, relevant, ks=(1, 5, 10)):
    """Expected Recall@k (hit) of a random ranking: 1 - C(n - r, k) / C(n, k) for r relevant documents."""
    out = {}
    for k in ks:
        vals = []
        for rel in relevant:
            r = len(rel)
            p_none = np.prod([(n_docs - r - i) / (n_docs - i) for i in range(min(k, n_docs))]) if n_docs - r >= k else 0
            vals.append(1 - p_none)
        out[f"R@{k}"] = float(np.mean(vals))
    return out
