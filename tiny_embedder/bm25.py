"""BM25 (Okapi), the classic word-matching baseline: no training, no vectors."""
import math
import re
from collections import Counter

import numpy as np

WORD = re.compile(r"\w+")
STOP = set("a an and are as at be by for from has have in is it its of on or that the this to was were will with".split())


def words(text):
    return [w for w in WORD.findall(text.lower()) if w not in STOP]


class BM25:
    """
        score(q, d) = sum over the words w of q:  idf(w) * tf(w, d) * (k1 + 1) / (tf(w, d) + k1 * (1 - b + b * |d| / avg|d|))
        idf(w) = log(1 + (N - df(w) + 0.5) / (df(w) + 0.5))
    """

    def __init__(self, corpus, k1=0.9, b=0.4):
        self.k1, self.b = k1, b
        docs = [Counter(words(t)) for t in corpus]
        self.n = len(docs)
        self.len = np.array([sum(c.values()) for c in docs], dtype=np.float32)
        self.avg = float(self.len.mean()) if self.n else 0.0
        self.postings = {}  # word -> (doc indices, term frequencies)
        for i, c in enumerate(docs):
            for w, tf in c.items():
                self.postings.setdefault(w, ([], []))
                self.postings[w][0].append(i), self.postings[w][1].append(tf)
        self.postings = {w: (np.array(d), np.array(t, dtype=np.float32)) for w, (d, t) in self.postings.items()}

    def scores(self, query):
        out = np.zeros(self.n, dtype=np.float32)
        norm = self.k1 * (1 - self.b + self.b * self.len / max(self.avg, 1e-9))
        for w in set(words(query)):
            if w not in self.postings:
                continue
            d, tf = self.postings[w]
            idf = math.log(1 + (self.n - len(d) + 0.5) / (len(d) + 0.5))
            out[d] += idf * tf * (self.k1 + 1) / (tf + norm[d])
        return out

    def top_k(self, queries, k=100):
        """(nq, k) document indices, best first."""
        k = min(k, self.n)
        out = []
        for q in queries:
            s = self.scores(q)
            top = np.argpartition(-s, k - 1)[:k]
            out.append(top[np.argsort(-s[top], kind="stable")])
        return np.stack(out)
