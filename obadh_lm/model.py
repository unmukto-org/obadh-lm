"""The model: a deep, thin decoder-only transformer over whole words.

Words, not subwords: a keyboard asks "how likely is this word here?" and "which words come next?",
and both are one lookup in a word-level distribution. The vocabulary is large (200k words), so
the input embedding and output softmax are one adaptive, tied table (Baevski and Auli, 2019) whose
rare-word bands are narrow. That frees parameters for depth (MobileLLM, Liu et al., 2024).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

BOS, UNK = "<s>", "<unk>"


class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.w, self.eps = nn.Parameter(torch.ones(d)), eps

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.w


def rotate(x, cos, sin):
    """Rotary positions, half-split layout; x is (batch, heads, time, head_dim)."""
    x1, x2 = x.chunk(2, -1)
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], -1)


class Block(nn.Module):
    """Pre-norm block: RMSNorm, grouped-query attention with RoPE, SwiGLU feed-forward, no biases."""

    def __init__(self, d, heads, kv, ff, drop):
        super().__init__()
        self.h, self.kv, self.dh, self.drop = heads, kv, d // heads, drop
        self.n1, self.n2 = RMSNorm(d), RMSNorm(d)
        self.qkv = nn.Linear(d, (heads + 2 * kv) * self.dh, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        self.up = nn.Linear(d, 2 * ff, bias=False)
        self.down = nn.Linear(ff, d, bias=False)

    def forward(self, x, cos, sin):
        b, t, d = x.shape
        q, k, v = self.qkv(self.n1(x)).split([self.h * self.dh, self.kv * self.dh, self.kv * self.dh], -1)
        q = rotate(q.view(b, t, self.h, self.dh).transpose(1, 2), cos, sin)
        k = rotate(k.view(b, t, self.kv, self.dh).transpose(1, 2), cos, sin)
        v = v.view(b, t, self.kv, self.dh).transpose(1, 2)
        if self.kv != self.h:
            k, v = k.repeat_interleave(self.h // self.kv, 1), v.repeat_interleave(self.h // self.kv, 1)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=self.drop if self.training else 0.0)
        x = x + self.o(a.transpose(1, 2).reshape(b, t, d))
        g, u = self.up(self.n2(x)).chunk(2, -1)
        return x + F.dropout(self.down(F.silu(g) * u), self.drop, self.training)


class AdaptiveTied(nn.Module):
    """Adaptive input and adaptive softmax sharing one set of weights.

    The vocabulary is sorted by frequency and cut into bands; band i has width d / div**i, so rare
    words cost few parameters. The head scores band 0 directly plus one logit per tail band; a tail
    word's log-probability is its band's head logit plus its log-probability inside the band.
    """

    def __init__(self, vocab, d, cutoffs, div):
        super().__init__()
        self.d, self.edges = d, [0] + list(cutoffs) + [vocab]
        self.emb, self.proj = nn.ParameterList(), nn.ParameterList()
        for i in range(len(self.edges) - 1):
            di = max(8, d // div ** i)
            self.emb.append(nn.Parameter(torch.randn(self.edges[i + 1] - self.edges[i], di) * di ** -0.5))
            self.proj.append(nn.Parameter(torch.randn(di, d) * d ** -0.5))
        self.cluster = nn.Linear(d, len(self.edges) - 2, bias=False)

    def embed(self, ids):
        table = torch.cat([e @ p for e, p in zip(self.emb, self.proj)], 0)
        return F.embedding(ids, table) * self.d ** 0.5

    def logits(self, h, i):
        return (h @ self.proj[i].t()) @ self.emb[i].t()

    def head(self, h):
        return torch.cat([self.logits(h, 0), self.cluster(h)], -1).float().log_softmax(-1)

    def loss(self, h, y):
        lh, n0 = self.head(h), self.edges[1]
        lp = torch.zeros(len(y), device=h.device)
        m = y < n0
        lp[m] = lh[m].gather(1, y[m, None]).squeeze(1)
        for i in range(1, len(self.edges) - 1):
            lo, hi = self.edges[i], self.edges[i + 1]
            m = (y >= lo) & (y < hi)
            if m.any():
                lt = self.logits(h[m], i).float().log_softmax(-1)
                lp[m] = lh[m, n0 + i - 1] + lt.gather(1, (y[m] - lo)[:, None]).squeeze(1)
        return -lp.mean()

    def log_prob(self, h):
        lh, n0 = self.head(h), self.edges[1]
        parts = [lh[:, :n0]]
        for i in range(1, len(self.edges) - 1):
            parts.append(lh[:, n0 + i - 1:n0 + i] + self.logits(h, i).float().log_softmax(-1))
        return torch.cat(parts, -1)


class WordLM(nn.Module):
    def __init__(self, vocab, d=320, layers=12, heads=5, kv=1, ff=864, ctx=64, drop=0.0,
                 cutoffs=(8000, 32000), div=4):
        super().__init__()
        self.cfg = dict(arch="v2", vocab=vocab, d=d, layers=layers, heads=heads, kv=kv, ff=ff, ctx=ctx,
                        drop=drop, cutoffs=list(cutoffs), div=div)
        self.ad = AdaptiveTied(vocab, d, cutoffs, div)
        self.blocks = nn.ModuleList(Block(d, heads, kv, ff, drop) for _ in range(layers))
        self.norm = RMSNorm(d)
        dh = d // heads
        f = torch.outer(torch.arange(ctx).float(), 1.0 / 10000 ** (torch.arange(0, dh, 2).float() / dh))
        self.register_buffer("cos", f.cos(), persistent=False)
        self.register_buffer("sin", f.sin(), persistent=False)

    def hidden(self, ids):
        t = ids.shape[1]
        x = self.ad.embed(ids)
        for blk in self.blocks:
            x = blk(x, self.cos[:t], self.sin[:t])
        return self.norm(x)

    def loss(self, h, y):
        return self.ad.loss(h, y)

    def log_probs(self, ids):
        """Log-probabilities of every vocabulary word after the last position of each row."""
        return self.ad.log_prob(self.hidden(ids)[:, -1].float())


def build(cfg):
    cfg = dict(cfg)
    arch = cfg.pop("arch", "v2")
    if arch != "v2":
        raise ValueError(f"unsupported architecture {arch!r}")
    return WordLM(**cfg)


def device():
    if torch.cuda.is_available():  # NVIDIA, or AMD through ROCm
        return torch.device("cuda")
    return torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")


def read_vocab(path):
    words = [line.rstrip("\n").split("\t")[0] for line in open(path, encoding="utf-8")]
    return words, {w: i for i, w in enumerate(words)}


def save(model, vocab_path, out):
    import os
    torch.save({"cfg": model.cfg, "state": {k: v.cpu() for k, v in model.state_dict().items()},
                "vocab": os.path.basename(vocab_path)}, out)


def load(path, vocab=None):
    """Load a checkpoint; the vocabulary is looked up beside it unless given."""
    import os
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = build(ck["cfg"])
    model.load_state_dict(ck["state"])
    model.eval()
    if vocab is None:
        vocab = os.path.join(os.path.dirname(os.path.abspath(path)), os.path.basename(ck["vocab"]))
    words, idx = read_vocab(vocab)
    return model, words, idx
