"""Smoothed, interpolated class-conditional word, character and abstract LMs.

Training examples receive only out-of-fold LM features. A fold never observes
its own held-out headlines when estimating either class distribution.
"""
from collections import Counter, defaultdict
import math

from stylometric_features import tokens, abstract_tokens


class NgramLM:
    def __init__(self, order=3, min_count=2, alpha=0.2):
        self.order, self.min_count, self.alpha = order, min_count, alpha

    def fit(self, sequences):
        counts = Counter(w for seq in sequences for w in seq)
        self.vocab = {w for w, c in counts.items() if c >= self.min_count}
        self.vocab.add("<UNK>")
        self.ngrams = [defaultdict(Counter) for _ in range(self.order)]
        self.totals = [Counter() for _ in range(self.order)]
        for sequence in sequences:
            words = [w if w in self.vocab else "<UNK>" for w in sequence] + ["<EOS>"]
            padded = ["<BOS>"] * (self.order - 1) + words
            for i in range(self.order - 1, len(padded)):
                for size in range(1, self.order + 1):
                    context = tuple(padded[i-size+1:i]) if size > 1 else ()
                    self.ngrams[size-1][context][padded[i]] += 1
                    self.totals[size-1][context] += 1
        return self

    def log_likelihood(self, sequence):
        words = [w if w in self.vocab else "<UNK>" for w in sequence] + ["<EOS>"]
        padded = ["<BOS>"] * (self.order - 1) + words
        total = 0.0
        vocabulary_size = len(self.vocab) + 1
        for i in range(self.order - 1, len(padded)):
            probability = 1 / vocabulary_size
            for size in range(1, self.order + 1):
                context = tuple(padded[i-size+1:i]) if size > 1 else ()
                count = self.ngrams[size-1][context][padded[i]]
                denominator = self.totals[size-1][context]
                probability = (count + self.alpha * probability) / (denominator + self.alpha)
            total += math.log(max(probability, 1e-300))
        return total


def representations(text):
    words = tokens(text)
    return {
        "word": words,
        "char": list(" ".join(words)),
        "abstract": abstract_tokens(words),
    }


class ConditionalLM:
    def __init__(self, min_count=2):
        self.min_count = min_count

    def fit(self, texts, labels):
        rows = [(representations(t), int(y)) for t, y in zip(texts, labels)]
        self.models = {}
        for name, order in (("word", 3), ("char", 4), ("abstract", 3)):
            for label in (0, 1):
                self.models[name, label] = NgramLM(order, self.min_count if name != "abstract" else 1).fit(
                    [r[name] for r, y in rows if y == label])
        return self

    def transform_one(self, text):
        rep = representations(text)
        output = {}
        for name, sequence in rep.items():
            fox = self.models[name, 0].log_likelihood(sequence)
            nbc = self.models[name, 1].log_likelihood(sequence)
            length = len(sequence) + 1
            output[name + "_fox_logp"] = fox
            output[name + "_nbc_logp"] = nbc
            output[name + "_fox_mean_logp"] = fox / length
            output[name + "_nbc_mean_logp"] = nbc / length
            output[name + "_log_ratio"] = (nbc - fox) / length
            output[name + "_perplexity_ratio"] = math.exp(max(-30, min(30, (fox - nbc) / length)))
        return output

    def transform(self, texts):
        import numpy as np
        return np.asarray([[features[k] for k in LM_FEATURE_NAMES]
                           for features in (self.transform_one(t) for t in texts)], dtype=np.float32)


LM_FEATURE_NAMES = tuple(
    name + "_" + suffix
    for name in ("word", "char", "abstract")
    for suffix in ("fox_logp", "nbc_logp", "fox_mean_logp", "nbc_mean_logp", "log_ratio", "perplexity_ratio")
)


def crossfit(texts, labels, folds=5, seed=5190):
    import numpy as np
    from sklearn.model_selection import StratifiedKFold
    texts = list(texts)
    labels = np.asarray(labels)
    out = np.zeros((len(texts), len(LM_FEATURE_NAMES)), dtype=np.float32)
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    for train, held in splitter.split(np.zeros(len(labels)), labels):
        lm = ConditionalLM().fit([texts[i] for i in train], labels[train])
        out[held] = lm.transform([texts[i] for i in held])
    return out
