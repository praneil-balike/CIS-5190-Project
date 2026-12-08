"""Deterministic features over lowercase, space-separated headline words only.

The grammar categories are lexical heuristics; URL slugs lack the punctuation and
case needed by a reliable full sentence parser. Each feature is a count, ratio,
position, length, or category indicator with the meaning given by its name.
"""
from collections import Counter


LEXICONS = {
    "article": "a an the",
    "pronoun": "i me my we us our you your he him his she her it its they them their who whom whose",
    "preposition": "of in on at by for from with about over under after before between through across into near amid among against during without",
    "conjunction": "and or but if while as because although yet nor so",
    "auxiliary": "is are was were be been being am have has had do does did can could may might must should would will shall",
    "modal": "can could may might must should would will shall",
    "reporting": "says said tells told claims claimed reports reported warns warned reveals revealed admits admitted announces announced asks asked",
    "attribution": "according sources source official officials police court investigators experts",
    "evaluative": "shocking stunning major massive historic unprecedented controversial brutal bizarre explosive dramatic remarkable",
    "temporal": "today yesterday tomorrow now latest new recent former early late first last",
    "question": "who what when where why how which",
    "negation": "no not never none nobody nothing without denies denied",
    "numberword": "one two three four five six seven eight nine ten hundred thousand million billion",
    "political": "president congress senate governor election republican democrat government federal",
}
LEXICONS = {k: frozenset(v.split()) for k, v in LEXICONS.items()}
FUNCTION = frozenset().union(*(LEXICONS[k] for k in
    ("article", "pronoun", "preposition", "conjunction", "auxiliary", "modal", "question", "negation")))
SUFFIXES = ("ing", "ed", "ly", "tion", "ment", "ness", "able", "ous", "ive", "est", "er", "s")
PREFIXES = ("un", "re", "pre", "anti", "pro", "non", "over", "under")


def tokens(text):
    # Input is already reduced by the official preprocessing contract.
    return [w for w in str(text).lower().split() if w.isalpha()]


def abstract_tokens(words):
    """Retain function words; map content to coarse, deployment-safe shapes."""
    out = []
    for w in words:
        if w in FUNCTION:
            out.append(w)
        elif w in LEXICONS["reporting"]:
            out.append("REPORT")
        elif w.endswith("ly"):
            out.append("ADV")
        elif w.endswith("ing") or w.endswith("ed"):
            out.append("VERBISH")
        elif w.endswith(("ous", "ive", "able", "al")):
            out.append("ADJISH")
        else:
            out.append("CONTENT")
    return out


def extract(text):
    words = tokens(text)
    n = len(words)
    lengths = [len(w) for w in words]
    counts = Counter(words)
    denom = max(n, 1)
    mean = sum(lengths) / denom
    x = {
        "word_count": float(n), "char_count": float(sum(lengths)),
        "mean_word_length": mean,
        "word_length_variance": sum((v - mean) ** 2 for v in lengths) / denom,
        "max_word_length": float(max(lengths, default=0)),
        "min_word_length": float(min(lengths, default=0)),
        "unique_ratio": len(counts) / denom,
        "repeat_count": float(sum(c - 1 for c in counts.values())),
        "short_ratio": sum(v <= 3 for v in lengths) / denom,
        "long_ratio": sum(v >= 8 for v in lengths) / denom,
        "very_long_ratio": sum(v >= 12 for v in lengths) / denom,
        "function_ratio": sum(w in FUNCTION for w in words) / denom,
        "initial_length": float(lengths[0] if n else 0),
        "final_length": float(lengths[-1] if n else 0),
        "initial_function": float(bool(n and words[0] in FUNCTION)),
        "final_function": float(bool(n and words[-1] in FUNCTION)),
        "adjacent_repeat": float(sum(a == b for a, b in zip(words, words[1:]))),
    }
    for group, vocab in LEXICONS.items():
        indices = [i for i, w in enumerate(words) if w in vocab]
        x[group + "_count"] = float(len(indices))
        x[group + "_ratio"] = len(indices) / denom
        x[group + "_first"] = float(bool(n and words[0] in vocab))
        x[group + "_last"] = float(bool(n and words[-1] in vocab))
        x[group + "_first_half"] = sum(i < n / 2 for i in indices) / denom
        x[group + "_mean_position"] = sum(indices) / (len(indices) * denom) if indices else 0.0
    for suffix in SUFFIXES:
        x["suffix_" + suffix] = sum(w.endswith(suffix) for w in words) / denom
    for prefix in PREFIXES:
        x["prefix_" + prefix] = sum(w.startswith(prefix) for w in words) / denom
    abstract = abstract_tokens(words)
    x["content_ratio"] = abstract.count("CONTENT") / denom
    x["verbish_ratio"] = abstract.count("VERBISH") / denom
    x["adverbish_ratio"] = abstract.count("ADV") / denom
    x["function_bigrams"] = sum(a in FUNCTION and b in FUNCTION
                                for a, b in zip(words, words[1:])) / max(n-1, 1)
    x["content_run_max"] = float(max((len(s) for s in "".join(
        "C" if w == "CONTENT" else "_" for w in abstract).split("_")), default=0))
    return x


FEATURE_NAMES = tuple(extract("").keys())


def matrix(texts, names=FEATURE_NAMES):
    import numpy as np
    return np.asarray([[features[name] for name in names]
                       for features in (extract(t) for t in texts)], dtype=np.float32)
