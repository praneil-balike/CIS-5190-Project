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
