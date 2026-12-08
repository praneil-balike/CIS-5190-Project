"""Pure Python tree and LM inference used by exported submission code.

This module intentionally has no XGBoost or training-library imports. The
exporter and submitted model use identical functions for equivalence checks.
"""
import math
import pickle
import zlib
import numpy as np


def portable_logit(p):
    p = min(1 - 1e-6, max(1e-6, float(p)))
    return math.log(p) - math.log1p(-p)


def portable_sigmoid(z):
    return 1 / (1 + math.exp(-max(-50, min(50, z))))


def tree_margin(features, trees, base_margin=0.0):
    score = float(base_margin)
    for tree in trees:
        node = 0
        while tree["left"][node] != -1:
            value = features[tree["feature"][node]]
            if math.isnan(value):
                go_left = bool(tree["default_left"][node])
            else:
                # XGBoost evaluates float32 features against float32 thresholds.
                go_left = value < float(np.float32(tree["condition"][node]))
            node = tree["left"][node] if go_left else tree["right"][node]
        score += tree["condition"][node]
    return score


def lm_log_likelihood(model, sequence):
    vocab = model["vocab"]
    order = model["order"]
    alpha = model["alpha"]
    words = [w if w in vocab else "<UNK>" for w in sequence] + ["<EOS>"]
    padded = ["<BOS>"] * (order - 1) + words
    total = 0.0
    for i in range(order - 1, len(padded)):
        probability = 1 / (len(vocab) + 1)
        for size in range(1, order + 1):
            context = tuple(padded[i-size+1:i]) if size > 1 else ()
            counts = model["ngrams"][size-1].get(context, {})
            denominator = model["totals"][size-1].get(context, 0)
            probability = (counts.get(padded[i], 0) + alpha * probability) / (denominator + alpha)
        total += math.log(max(probability, 1e-300))
    return total


def lm_features(text, models, token_fn, abstract_fn):
    words = token_fn(text)
    reps = {"word": words, "char": list(" ".join(words)), "abstract": abstract_fn(words)}
    out = {}
    for name, seq in reps.items():
        fox = lm_log_likelihood(models[name, 0], seq)
        nbc = lm_log_likelihood(models[name, 1], seq)
        length = len(seq) + 1
        out[name + "_fox_logp"] = fox
        out[name + "_nbc_logp"] = nbc
        out[name + "_fox_mean_logp"] = fox / length
        out[name + "_nbc_mean_logp"] = nbc / length
        out[name + "_log_ratio"] = (nbc - fox) / length
        out[name + "_perplexity_ratio"] = math.exp(max(-30, min(30, (fox - nbc) / length)))
    return out


def portable_predict_one(text, p_minilm, p_tfidf, payload, extract_fn, token_fn, abstract_fn):
    import numpy as np
    style = extract_fn(text)
    lm = lm_features(text, payload["lms"], token_fn, abstract_fn)
    style_features = {**style, **lm}
    style_vector = [float(np.float32(style_features[n])) for n in payload["style_features"]]
    style_margin = tree_margin(style_vector, payload["style_trees"],
                               portable_logit(payload["style_base_score"]))
    p_style = portable_sigmoid(style_margin)
    p = [float(p_minilm), float(p_tfidf), p_style]
    mean = sum(p) / 3
    std = math.sqrt(sum((v - mean)**2 for v in p) / 3)
    meta = {"logit_minilm": portable_logit(p[0]), "logit_tfidf": portable_logit(p[1]),
            "logit_stylometric": portable_logit(p[2]), "mean_p": mean, "std_p": std,
            "diff_minilm_tfidf": p[0] - p[1], "diff_minilm_stylometric": p[0] - p[2],
            "diff_tfidf_stylometric": p[1] - p[2], **style,
            "word_log_ratio": lm["word_log_ratio"], "char_log_ratio": lm["char_log_ratio"],
            "abstract_log_ratio": lm["abstract_log_ratio"]}
    meta_vector = [float(np.float32(meta[n])) for n in payload["meta_features"]]
    p0 = 0.5 * (p[0] + p[1])
    residual_margin = tree_margin(meta_vector, payload["residual_trees"], portable_logit(p0))
    return portable_sigmoid(residual_margin), p_style
