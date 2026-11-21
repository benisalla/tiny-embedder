import torch
from torch.nn import functional as F


def info_nce(A, B, scale, negatives=None, groups=None, symmetric=True):
    """
        Contrastive loss with in-batch negatives (InfoNCE, as in DPR / CLIP).
        Row i of A must find row i of B among all the rows of B (+ the hard negatives): every other row is a
        negative for free. Pairs of the same group (two questions about the same paragraph, two captions of the
        same image) are not negatives of each other: they are masked out.

            logits[i, j] = scale * A_i . B_j          scale = 1 / temperature
            loss_A = cross_entropy(logits, i)         A -> B   (query -> passage, caption -> image, ...)
            loss_B = cross_entropy(logits^T, i)       B -> A   (symmetric, without the hard negatives)

        Tensor          Type            Shape
        ===========================================================================
        A, B            float           (b, d)          L2-normalised, row i of A goes with row i of B
        negatives       float           (m, d)          optional hard negatives for A (one per query: m = b)
        groups          long            (b,)            optional: same value = same positive
        scale           float           ()              1 / temperature
        ---------------------------------------------------------------------------
        logits          float           (b, b + m)
        loss            float           ()
        ===========================================================================
    """
    b = A.size(0)
    A, B = A.float(), B.float()
    cands = B if negatives is None else torch.cat([B, negatives.float()], dim=0)
    logits = scale * A @ cands.T  # (b, b + m)
    labels = torch.arange(b, device=A.device)
    if groups is not None:  # the same positive twice in the batch is not a negative
        same = (groups[:, None] == groups[None, :]) & ~torch.eye(b, dtype=torch.bool, device=A.device)
        pad = torch.zeros(b, logits.size(1) - b, dtype=torch.bool, device=A.device)
        logits = logits.masked_fill(torch.cat([same, pad], dim=1), float("-inf"))
    loss = F.cross_entropy(logits, labels)
    if symmetric:
        logits_b = logits[:, :b].T  # (b, b): row i of B looks for row i of A
        loss = 0.5 * (loss + F.cross_entropy(logits_b, labels))
    return logits, loss
