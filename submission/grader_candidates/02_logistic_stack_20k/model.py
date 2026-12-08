# BERT encoder + WordPiece tokenizer in plain PyTorch, plus a TF-IDF branch.
# Bert* classes follow Hugging Face transformers' modeling_bert.py;
# WordPiece follows Google BERT's tokenization.py.
import math
import re
import unicodedata

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.preprocessing import normalize

LABELS = ["FoxNews", "NBC"]

# all-MiniLM-L12-v2 configuration
VOCAB_SIZE = 30522
HIDDEN = 384
LAYERS = 12
HEADS = 12
INTERMEDIATE = 1536
MAX_POSITIONS = 512
LN_EPS = 1e-12
DROPOUT = 0.1
MAX_LEN = 48
VOCAB_BYTES = 2 ** 18

# TF-IDF branch
N_FEATURES = 2 ** 19
HV_WORD = HashingVectorizer(n_features=N_FEATURES, ngram_range=(1, 2), alternate_sign=False, norm=None)
HV_CHAR = HashingVectorizer(n_features=N_FEATURES, analyzer="char_wb", ngram_range=(2, 5),
                            alternate_sign=False, norm=None)


def tfidf_features(texts, idf):
    """Sublinear TF x IDF, L2-normalized per block, word and char blocks stacked."""
    blocks = []
    for i, hv in enumerate((HV_WORD, HV_CHAR)):
        X = hv.transform(texts).astype(np.float64)                     # hashed n-gram counts
        X.data = 1.0 + np.log(X.data)                                  # sublinear TF
        X = X @ sp.diags(idf[i * N_FEATURES:(i + 1) * N_FEATURES])     # x IDF
        blocks.append(normalize(X))                                    # L2 norm per block
    return sp.hstack(blocks).tocsr()


class WordPiece:
    """BERT uncased tokenizer: lowercase, split punctuation, greedy longest-match subwords."""

    def __init__(self, vocab_text):
        self.vocab = {w: i for i, w in enumerate(vocab_text.splitlines())}
        self.cls, self.sep = self.vocab["[CLS]"], self.vocab["[SEP]"]
        self.unk, self.pad = self.vocab["[UNK]"], self.vocab["[PAD]"]

    def basic(self, text):
        """Lowercase, strip accents, split into words and punctuation."""
        text = unicodedata.normalize("NFD", str(text).lower())
        text = "".join(c for c in text if unicodedata.category(c) != "Mn")
        return re.findall(r"\w+|[^\w\s]", text)

    def word_pieces(self, word):
        """Split one word into vocab subwords, longest match first."""
        if len(word) > 100:
            return [self.unk]
        pieces, start = [], 0
        while start < len(word):
            end, cur = len(word), None
            while start < end:
                sub = word[start:end] if start == 0 else "##" + word[start:end]
                if sub in self.vocab:
                    cur = self.vocab[sub]
                    break
                end -= 1
            if cur is None:
                return [self.unk]
            pieces.append(cur)
            start = end
        return pieces

    def encode(self, texts, max_len=MAX_LEN):
        """Texts -> (ids, mask), padded to the longest text in the batch."""
        rows = []
        for t in texts:
            # [CLS] subword ids [SEP], truncated to max_len
            ids = [p for w in self.basic(t) for p in self.word_pieces(w)][: max_len - 2]
            rows.append([self.cls] + ids + [self.sep])
        width = max(len(r) for r in rows)
        ids = torch.full((len(rows), width), self.pad, dtype=torch.long)
        mask = torch.zeros((len(rows), width), dtype=torch.long)
        for i, r in enumerate(rows):
            ids[i, : len(r)] = torch.tensor(r)
            mask[i, : len(r)] = 1
        return ids, mask


class BertEmbeddings(nn.Module):
    """Token + position + segment embeddings, then layer norm."""

    def __init__(self):
        super().__init__()
        self.word_embeddings = nn.Embedding(VOCAB_SIZE, HIDDEN)
        self.position_embeddings = nn.Embedding(MAX_POSITIONS, HIDDEN)
        self.token_type_embeddings = nn.Embedding(2, HIDDEN)
        self.LayerNorm = nn.LayerNorm(HIDDEN, eps=LN_EPS)
        self.dropout = nn.Dropout(DROPOUT)

    def forward(self, ids):
        # token + position + segment embeddings
        pos = torch.arange(ids.shape[1], device=ids.device)
        x = self.word_embeddings(ids) + self.position_embeddings(pos)[None] \
            + self.token_type_embeddings(torch.zeros_like(ids))
        return self.dropout(self.LayerNorm(x))


class BertSelfAttention(nn.Module):
    """Multi-head scaled dot-product self-attention."""

    def __init__(self):
        super().__init__()
        self.query = nn.Linear(HIDDEN, HIDDEN)
        self.key = nn.Linear(HIDDEN, HIDDEN)
        self.value = nn.Linear(HIDDEN, HIDDEN)
        self.dropout = nn.Dropout(DROPOUT)

    def forward(self, x, mask):
        B, T, _ = x.shape
        d = HIDDEN // HEADS
        split = lambda t: t.view(B, T, HEADS, d).transpose(1, 2)        # (B, heads, T, d)
        q, k, v = split(self.query(x)), split(self.key(x)), split(self.value(x))
        scores = q @ k.transpose(-1, -2) / math.sqrt(d)                  # (B, heads, T, T)
        scores = scores.masked_fill(mask[:, None, None, :] == 0, torch.finfo(scores.dtype).min)  # ignore padding
        attn = self.dropout(scores.softmax(dim=-1))
        return (attn @ v).transpose(1, 2).reshape(B, T, HIDDEN)


class BertSelfOutput(nn.Module):
    """Projects attention output, adds the residual, layer norm."""

    def __init__(self):
        super().__init__()
        self.dense = nn.Linear(HIDDEN, HIDDEN)
        self.LayerNorm = nn.LayerNorm(HIDDEN, eps=LN_EPS)
        self.dropout = nn.Dropout(DROPOUT)

    def forward(self, h, x):
        return self.LayerNorm(self.dropout(self.dense(h)) + x)    # residual + layer norm


class BertAttention(nn.Module):
    """Self-attention followed by its output projection."""

    def __init__(self):
        super().__init__()
        self.self = BertSelfAttention()
        self.output = BertSelfOutput()

    def forward(self, x, mask):
        return self.output(self.self(x, mask), x)


class BertIntermediate(nn.Module):
    """First feed-forward layer with GELU."""

    def __init__(self):
        super().__init__()
        self.dense = nn.Linear(HIDDEN, INTERMEDIATE)
        self.act = nn.GELU()

    def forward(self, x):
        return self.act(self.dense(x))


class BertOutput(nn.Module):
    """Second feed-forward layer, residual, layer norm."""

    def __init__(self):
        super().__init__()
        self.dense = nn.Linear(INTERMEDIATE, HIDDEN)
        self.LayerNorm = nn.LayerNorm(HIDDEN, eps=LN_EPS)
        self.dropout = nn.Dropout(DROPOUT)

    def forward(self, h, x):
        return self.LayerNorm(self.dropout(self.dense(h)) + x)


class BertLayer(nn.Module):
    """One Transformer encoder block: attention then feed-forward."""

    def __init__(self):
        super().__init__()
        self.attention = BertAttention()
        self.intermediate = BertIntermediate()
        self.output = BertOutput()

    def forward(self, x, mask):
        a = self.attention(x, mask)                       # multi-head self-attention block
        return self.output(self.intermediate(a), a)       # token-wise feed-forward block


class BertEncoder(nn.Module):
    """Stack of LAYERS encoder blocks."""

    def __init__(self):
        super().__init__()
        self.layer = nn.ModuleList([BertLayer() for _ in range(LAYERS)])

    def forward(self, x, mask):
        for layer in self.layer:
            x = layer(x, mask)
        return x


class BertModel(nn.Module):
    """BERT encoder: embeddings then the encoder stack; returns one vector per token."""

    def __init__(self):
        super().__init__()
        self.embeddings = BertEmbeddings()
        self.encoder = BertEncoder()

    def forward(self, ids, mask):
        return self.encoder(self.embeddings(ids), mask)


def masked_mean(v, mask):
    """Average token vectors over real (non-padding) tokens."""
    m = mask.unsqueeze(-1).to(v.dtype)
    return (v * m).sum(1) / m.sum(1).clamp(min=1)


class Model(nn.Module):
    """Submission model: MiniLM classifier + TF-IDF logistic regression, ensembled."""

    def __init__(self):
        super().__init__()
        self.bert = BertModel()
        self.dropout = nn.Dropout(DROPOUT)
        self.classifier = nn.Linear(HIDDEN, len(LABELS))
        # buffers are saved in model.pt: tokenizer vocab, TF-IDF weights, ensemble weight
        self.register_buffer("vocab_bytes", torch.zeros(VOCAB_BYTES, dtype=torch.uint8))
        self.register_buffer("tfidf_idf", torch.zeros(2 * N_FEATURES))
        self.register_buffer("tfidf_coef", torch.zeros(2 * N_FEATURES))
        self.register_buffer("tfidf_bias", torch.zeros(1))
        self.register_buffer("ens_weight", torch.zeros(1))
        self._tok = None

    def set_vocab(self, vocab_text):
        """Store vocab.txt in the vocab_bytes buffer."""
        data = vocab_text.encode("utf-8")
        assert len(data) <= VOCAB_BYTES, "vocab too large for buffer"
        buf = torch.zeros(VOCAB_BYTES, dtype=torch.uint8)
        buf[: len(data)] = torch.tensor(list(data), dtype=torch.uint8)
        self.vocab_bytes.copy_(buf)
        self._tok = None

    def tokenizer(self):
        """Build the tokenizer from vocab_bytes on first use."""
        if self._tok is None:
            raw = bytes(self.vocab_bytes.cpu().numpy().tolist()).rstrip(b"\0")
            self._tok = WordPiece(raw.decode("utf-8"))
        return self._tok

    def encode(self, texts):
        """Texts -> (ids, mask) tensors."""
        return self.tokenizer().encode(texts)

    def forward(self, ids, mask):
        """Encoder -> mean-pool tokens -> linear layer -> 2 logits."""
        h = self.bert(ids, mask)
        return self.classifier(self.dropout(masked_mean(h, mask)))

    @torch.no_grad()
    def bert_proba(self, texts, batch_size=256):
        """P(NBC) from the transformer."""
        self.eval()
        dev = self.classifier.weight.device
        out = []
        for s in range(0, len(texts), batch_size):
            ids, mask = self.encode(texts[s:s + batch_size])
            out.append(self.forward(ids.to(dev), mask.to(dev)).softmax(-1)[:, 1].float().cpu())
        return torch.cat(out).numpy()

    def tfidf_proba(self, texts):
        """P(NBC) from the TF-IDF logistic regression."""
        idf = self.tfidf_idf.detach().cpu().float().numpy()
        coef = self.tfidf_coef.detach().cpu().float().numpy()
        z = tfidf_features(texts, idf) @ coef + float(self.tfidf_bias)
        return 1.0 / (1.0 + np.exp(-z))

    def predict_proba(self, texts):
        """Weighted average of the two branches' P(NBC)."""
        texts = [str(t) for t in texts]
        w = float(self.ens_weight)
        p = self.bert_proba(texts) if w < 1 else 0.0
        if w > 0:
            p = w * self.tfidf_proba(texts) + (1 - w) * p
        return np.asarray(p)

    def predict(self, texts):
        """Texts -> labels; called by the leaderboard."""
        return [LABELS[int(p >= 0.5)] for p in self.predict_proba(list(texts))]


def get_model():
    """Entry point used by the leaderboard."""
    return Model()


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

PAYLOAD_SIZE = 2809350


# Portable residual wrapper. The base class above is the team's original model.
_BaseModel = Model

class Model(_BaseModel):
    def __init__(self):
        super().__init__()
        self.register_buffer("portable_payload", torch.zeros(PAYLOAD_SIZE, dtype=torch.uint8))
        self._portable_cache = None

    def _payload(self):
        if self._portable_cache is None:
            blob = self.portable_payload.cpu().numpy().tobytes()
            self._portable_cache = pickle.loads(zlib.decompress(blob))
        return self._portable_cache

    def predict_proba(self, texts):
        texts = [str(text) for text in texts]
        if not texts:
            return np.empty(0, dtype=float)
        mini = self.bert_proba(texts)
        tfidf = self.tfidf_proba(texts)
        payload = self._payload()
        return np.asarray([portable_predict_one(text, p_mini, p_tfidf, payload,
                           extract, tokens, abstract_tokens)[0]
                           for text, p_mini, p_tfidf in zip(texts, mini, tfidf)])

    def predict(self, texts):
        return [LABELS[int(p >= 0.5)] for p in self.predict_proba(texts)]


def get_model():
    return Model()

LOGISTIC_COEF = [0.33645474416888627, 0.26916474793330936, 0.595138008081635]
LOGISTIC_INTERCEPT = 0.006029914372885448


# Candidate: L2 logistic stack of MiniLM, TF-IDF and independent stylometry.
_CandidateBase = Model
class Model(_CandidateBase):
    def predict_proba(self, texts):
        texts = [str(t) for t in texts]
        if not texts:
            return np.empty(0, dtype=float)
        mini = self.bert_proba(texts)
        tfidf = self.tfidf_proba(texts)
        payload = self._payload()
        style = [portable_predict_one(t, a, b, payload, extract, tokens, abstract_tokens)[1]
                 for t, a, b in zip(texts, mini, tfidf)]
        return np.asarray([portable_sigmoid(LOGISTIC_INTERCEPT + sum(
            c * portable_logit(p) for c, p in zip(LOGISTIC_COEF, (a, b, s))))
            for a, b, s in zip(mini, tfidf, style)])

    def predict(self, texts):
        return [LABELS[int(p >= 0.5)] for p in self.predict_proba(texts)]

def get_model():
    return Model()
