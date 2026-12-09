#!/usr/bin/env python3
"""Export a checkpoint to the engine's on-device format, and run it from that file.

  python -m obadh_lm export  MODEL.pt OUT.obnlm            # device file
  python -m obadh_lm check   MODEL.pt OUT.obnlm TEST.tsv   # device file vs float model
  python -m obadh_lm vectors OUT.obnlm VECTORS.json         # reference outputs for runtime parity tests

File layout (little-endian, every section 16-byte aligned):
  magic[16] "OBNEURALLM_V1"   u32 version = 1
  u32 vocab, d, layers, heads, kv_heads, ff, ctx, n_bands
  u32 edges[5]   (band edges, edges[0] = 0, edges[n_bands] = vocab, unused = 0)
  u32 dims[4]    (band widths)
  f32 rope_base  u32 tensor_count  u32 vocab_bytes  u32 reserved
  tensor table: tensor_count x 56 bytes { name[32], u32 kind (0 = f32, 1 = int8 rows, 2 = f16), u32 rows,
                                 u32 cols, u32 reserved, u64 offset }  offsets from the file start
  vocabulary: u32 offsets[vocab + 1], then UTF-8 bytes, then (16-aligned) u32 sorted[vocab]:
              word ids in byte order of the words, so lookups binary-search the file in place
  tensors: f32 -> rows*cols f32;  int8 rows -> rows f32 scales, then rows*cols i8
Weights are rows of the matrix a row-vector multiplies against: Linear(in, out) is stored [out, in].
"""
import json, os, struct, sys
import numpy as np

MAGIC = b"OBNEURALLM_V1\0\0\0"
F32, I8, F16 = 0, 1, 2


def align(n, a=16):
    return (n + a - 1) // a * a


def quant_rows(w):
    w = np.asarray(w, dtype=np.float32)
    scale = np.abs(w).max(1) / 127.0
    scale[scale == 0] = 1.0
    q = np.clip(np.rint(w / scale[:, None]), -127, 127).astype(np.int8)
    return scale.astype(np.float32), q


def tensors_of(ck):
    """Model weights in the order the runtime reads them, as (name, kind, array)."""
    cfg, st = ck["cfg"], {k: v.float().numpy() for k, v in ck["state"].items()}
    nb = len(cfg["cutoffs"]) + 1
    out = []
    for i in range(nb):
        # The rarest-word table is half float: one column dominates its rows, so one int8 scale per
        # row rounds the rest too coarsely (8.6% of contexts had a top-50 log-prob off by > 1).
        out.append((f"emb.{i}", F16 if i == nb - 1 and nb > 1 else I8, st[f"ad.emb.{i}"]))
        # Projections stay f32: tiny (134k values at d320), but int8 rounding here flips near-tied
        # words (top-1 agreement 96.3% with only these rounded, on the final prod-18m).
        out.append((f"proj.{i}", F32, st[f"ad.proj.{i}"]))        # [d_i, d]
    out.append(("cluster", F32, st["ad.cluster.weight"]))         # [n_bands - 1, d]
    for l in range(cfg["layers"]):
        p = f"blocks.{l}."
        out.append((p + "n1", F32, st[p + "n1.w"][None, :]))
        out.append((p + "qkv", I8, st[p + "qkv.weight"]))         # [(h + 2kv) * dh, d]
        out.append((p + "o", I8, st[p + "o.weight"]))             # [d, d]
        out.append((p + "n2", F32, st[p + "n2.w"][None, :]))
        out.append((p + "up", I8, st[p + "up.weight"]))           # [2 ff, d]: gate rows, then up rows
        out.append((p + "down", I8, st[p + "down.weight"]))       # [d, ff]
    out.append(("norm", F32, st["norm.w"][None, :]))
    return out


def export(model_path, out_path):
    import torch
    ck = torch.load(model_path, map_location="cpu", weights_only=False)
    cfg = ck["cfg"]
    assert cfg.get("arch") == "v2", "only the v2 design is exported"
    vocab_path = ck["vocab"]
    if not os.path.exists(vocab_path):
        vocab_path = os.path.join(os.path.dirname(os.path.abspath(model_path)), os.path.basename(vocab_path))
    words = [l.rstrip("\n").split("\t")[0] for l in open(vocab_path, encoding="utf-8")]
    assert len(words) == cfg["vocab"]
    edges = [0] + list(cfg["cutoffs"]) + [cfg["vocab"]]
    nb = len(edges) - 1
    assert nb <= 4
    dims = [max(8, cfg["d"] // cfg["div"] ** i) for i in range(nb)]
    tens = tensors_of(ck)

    vb = [w.encode("utf-8") for w in words]
    offs = np.zeros(len(vb) + 1, dtype=np.uint32)
    offs[1:] = np.cumsum([len(b) for b in vb])
    head = MAGIC + struct.pack("<I", 1)
    head += struct.pack("<8I", cfg["vocab"], cfg["d"], cfg["layers"], cfg["heads"], cfg["kv"], cfg["ff"],
                        cfg["ctx"], nb)
    head += struct.pack("<5I", *(edges + [0] * (5 - len(edges))))
    head += struct.pack("<4I", *(dims + [0] * (4 - len(dims))))
    head += struct.pack("<fIII", 10000.0, len(tens), int(offs[-1]), 0)
    table_at = align(len(head))
    vocab_at = align(table_at + len(tens) * 56)
    sorted_at = align(vocab_at + offs.nbytes + int(offs[-1]))
    order = np.array(sorted(range(len(vb)), key=lambda i: vb[i]), dtype=np.uint32)
    pos = align(sorted_at + order.nbytes)
    entries, blobs = [], []
    for name, kind, arr in tens:
        rows, cols = arr.shape
        if kind == I8:
            scale, q = quant_rows(arr)
            blob = scale.tobytes() + q.tobytes()
        elif kind == F16:
            blob = np.asarray(arr, dtype=np.float16).tobytes()
        else:
            blob = np.asarray(arr, dtype=np.float32).tobytes()
        entries.append(name.encode().ljust(32, b"\0") + struct.pack("<IIIIQ", kind, rows, cols, 0, pos))
        blobs.append((pos, blob))
        pos = align(pos + len(blob))
    with open(out_path, "wb") as f:
        f.write(head); f.write(b"\0" * (table_at - len(head)))
        f.write(b"".join(entries)); f.write(b"\0" * (vocab_at - table_at - len(entries) * 56))
        f.write(offs.tobytes()); f.write(b"".join(vb))
        f.write(b"\0" * (sorted_at - f.tell())); f.write(order.tobytes())
        for at, blob in blobs:
            f.write(b"\0" * (at - f.tell())); f.write(blob)
    print(f"{out_path}: {os.path.getsize(out_path) / 1e6:.1f} MB, {len(tens)} tensors, vocab {cfg['vocab']}")


class Runtime:
    """Reference forward pass from the exported file, in NumPy: what the engine must reproduce."""

    def __init__(self, path):
        b = open(path, "rb").read()
        assert b[:16] == MAGIC and struct.unpack_from("<I", b, 16)[0] == 1
        (self.vocab, self.d, self.layers, self.heads, self.kv, self.ff, self.ctx,
         nb) = struct.unpack_from("<8I", b, 20)
        self.edges = list(struct.unpack_from("<5I", b, 52))[:nb + 1]
        self.dims = list(struct.unpack_from("<4I", b, 72))[:nb]
        self.rope_base, ntens, vbytes, _ = struct.unpack_from("<fIII", b, 88)
        table_at = align(104)
        self.t = {}
        for k in range(ntens):
            e = table_at + k * 56
            name = b[e:e + 32].rstrip(b"\0").decode()
            kind, rows, cols, _, off = struct.unpack_from("<IIIIQ", b, e + 32)
            if kind == I8:
                scale = np.frombuffer(b, np.float32, rows, off)
                q = np.frombuffer(b, np.int8, rows * cols, off + 4 * rows).reshape(rows, cols)
                self.t[name] = q.astype(np.float32) * scale[:, None]
            elif kind == F16:
                self.t[name] = np.frombuffer(b, np.float16, rows * cols, off).reshape(rows, cols).astype(np.float32)
            else:
                self.t[name] = np.frombuffer(b, np.float32, rows * cols, off).reshape(rows, cols)
        vocab_at = align(table_at + ntens * 56)
        offs = np.frombuffer(b, np.uint32, self.vocab + 1, vocab_at)
        base = vocab_at + offs.nbytes
        self.words = [b[base + offs[i]:base + offs[i + 1]].decode() for i in range(self.vocab)]
        self.index = {w: i for i, w in enumerate(self.words)}
        self.table = np.concatenate([self.t[f"emb.{i}"] @ self.t[f"proj.{i}"] for i in range(nb)]) * self.d ** 0.5
        dh = self.d // self.heads
        f = np.outer(np.arange(self.ctx), 1.0 / self.rope_base ** (np.arange(0, dh, 2) / dh))
        self.cos, self.sin = np.cos(f).astype(np.float32), np.sin(f).astype(np.float32)

    @staticmethod
    def rms(x, w):
        return x / np.sqrt((x * x).mean(-1, keepdims=True) + 1e-6) * w[0]

    def rot(self, x):  # x: (t, h, dh)
        t = x.shape[0]
        x1, x2 = np.split(x, 2, -1)
        c, s = self.cos[:t, None, :], self.sin[:t, None, :]
        return np.concatenate([x1 * c - x2 * s, x1 * s + x2 * c], -1)

    def hidden(self, ids):
        x = self.table[ids]
        t, dh, h, kv = len(ids), self.d // self.heads, self.heads, self.kv
        mask = np.triu(np.full((t, t), -np.inf, np.float32), 1)
        for l in range(self.layers):
            p = f"blocks.{l}."
            qkv = self.rms(x, self.t[p + "n1"]) @ self.t[p + "qkv"].T
            q, k, v = np.split(qkv, [h * dh, (h + kv) * dh], -1)
            q, k = self.rot(q.reshape(t, h, dh)), self.rot(k.reshape(t, kv, dh))
            v = v.reshape(t, kv, dh)
            k, v = np.repeat(k, h // kv, 1), np.repeat(v, h // kv, 1)
            att = np.einsum("thd,shd->hts", q, k) / np.sqrt(dh) + mask
            att = np.exp(att - att.max(-1, keepdims=True)); att /= att.sum(-1, keepdims=True)
            x = x + np.einsum("hts,shd->thd", att, v).reshape(t, self.d) @ self.t[p + "o"].T
            gu = self.rms(x, self.t[p + "n2"]) @ self.t[p + "up"].T
            g, u = np.split(gu, 2, -1)
            x = x + (g / (1 + np.exp(-g)) * u) @ self.t[p + "down"].T
        return self.rms(x, self.t["norm"])

    def log_probs(self, ids):
        hv = self.hidden(np.asarray(ids))[-1]
        nb = len(self.edges) - 1

        def lsm(z):
            z = z - z.max()
            return z - np.log(np.exp(z).sum())
        logits = lambda i: (self.t[f"proj.{i}"] @ hv) @ self.t[f"emb.{i}"].T
        head = lsm(np.concatenate([logits(0), self.t["cluster"] @ hv]))
        n0 = self.edges[1]
        parts = [head[:n0]] + [head[n0 + i - 1] + lsm(logits(i)) for i in range(1, nb)]
        return np.concatenate(parts)


def check(model_path, bin_path, test_path, n=3000):
    """Top-1 agreement and accuracy of the int8 file vs the float model on next-word test rows."""
    import torch
    from . import model as nlm
    model, words, idx = nlm.load(model_path)
    rt = Runtime(bin_path)
    bos, unk = idx["<s>"], idx["<unk>"]
    rows = [l.rstrip("\n").split("\t") for l in open(test_path, encoding="utf-8")][:n]
    agree = hit_f = hit_q = 0
    maxdiff = 0.0
    for r in rows:
        ids = ([bos] + [idx.get(w, unk) for w in r[1].split()])[-model.cfg["ctx"]:]
        with torch.no_grad():
            lf = model.log_probs(torch.tensor([ids]))[0].numpy()
        lq = rt.log_probs(ids)
        for l in (lf, lq):
            l[[bos, unk]] = -1e9
        tf, tq = int(lf.argmax()), int(lq.argmax())
        agree += tf == tq
        hit_f += words[tf] == r[2]; hit_q += words[tq] == r[2]
        top = np.argsort(-lf)[:50]
        maxdiff = max(maxdiff, float(np.abs(lf[top] - lq[top]).max()))
    print(f"{len(rows)} rows: top-1 agreement {100 * agree / len(rows):.2f}%, accuracy float {100 * hit_f / len(rows):.2f}% "
          f"int8 {100 * hit_q / len(rows):.2f}%, max |logprob diff| on the float top-50 {maxdiff:.3f}")


def vectors(bin_path, out_json):
    """Fixed inputs and the reference outputs the Rust parity test compares against."""
    rt = Runtime(bin_path)
    rng = np.random.default_rng(3)
    cases = []
    for t in sorted({min(x, rt.ctx) for x in (1, 2, 7, 23, rt.ctx)}):
        ids = [0] + rng.integers(2, min(rt.vocab, 30000), t - 1).tolist()
        lp = rt.log_probs(ids)
        top = np.argsort(-lp)[:10]
        probe = rng.integers(0, rt.vocab, 10)
        cases.append({"ids": ids, "top_ids": top.tolist(), "top_lp": lp[top].tolist(),
                      "probe_ids": probe.tolist(), "probe_lp": lp[probe].tolist()})
    json.dump({"file": os.path.basename(bin_path), "cases": cases}, open(out_json, "w"))
    print(f"{out_json}: {len(cases)} cases")


def tiny(out_dir):
    """A small random model (no training data) for the engine's parity tests."""
    import tempfile, torch
    from . import model as nlm
    torch.manual_seed(5)
    m = nlm.WordLM(300, d=32, layers=2, heads=4, kv=2, ff=48, ctx=16, cutoffs=(100, 200), div=2)
    with torch.no_grad():  # random weights with some spread, so rankings are not ties
        for p_ in m.parameters():
            p_.add_(torch.randn_like(p_) * 0.05)
    tmp = tempfile.mkdtemp()
    vocab = os.path.join(tmp, "vocab.tsv")
    with open(vocab, "w", encoding="utf-8") as f:
        # Bangla words (শব্দ + the index in Bangla digits), so they survive the engine's word rule.
        bn = str.maketrans("0123456789", "০১২৩৪৫৬৭৮৯")
        f.write("<s>\t0\n<unk>\t0\n" + "".join(f"শব্দ{str(i).translate(bn)}\t1\n" for i in range(298)))
    torch.save({"cfg": m.cfg, "state": m.state_dict(), "vocab": vocab}, os.path.join(tmp, "tiny.pt"))
    os.makedirs(out_dir, exist_ok=True)
    export(os.path.join(tmp, "tiny.pt"), os.path.join(out_dir, "tiny.obnlm"))
    vectors(os.path.join(out_dir, "tiny.obnlm"), os.path.join(out_dir, "tiny-vectors.json"))


