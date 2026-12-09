"""Export the transformer trunk to Core ML (stateful key/value cache, iOS 18 / macOS 15) and benchmark it.

The engine keeps the word tables: it embeds the word, passes the 320-value embedding plus the
position's rotary angles, one-hot slot and attention mask, and gets the final hidden vector back.
Everything inside is element-wise or a matrix product, so the Neural Engine can run all of it.

  python tools/coreml_trunk.py export MODEL.pt OUT.mlpackage
  python tools/coreml_trunk.py bench  MODEL.pt OUT.mlpackage      # parity + latency per compute unit
"""
import os, sys, time
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from obadh_lm.model import load


class Trunk(nn.Module):
    def __init__(self, m):
        super().__init__()
        c = m.cfg
        self.blocks, self.norm = m.blocks, m.norm
        self.L, self.h, self.kv, self.ctx = c["layers"], c["heads"], c["kv"], c["ctx"]
        self.dh = c["d"] // c["heads"]
        shape = (self.L, self.kv, self.ctx, self.dh)
        self.register_buffer("kc", torch.zeros(shape, dtype=torch.float16))
        self.register_buffer("vc", torch.zeros(shape, dtype=torch.float16))

    def forward(self, x, cos, sin, slot, mask):
        # x (1, d) embedding; cos/sin (1, dh/2); slot (ctx, 1) one-hot of this position; mask (1, ctx) additive
        def rot(t):  # t (heads, dh)
            a, b = t[:, : self.dh // 2], t[:, self.dh // 2:]
            return torch.cat([a * cos - b * sin, a * sin + b * cos], -1)

        for i, blk in enumerate(self.blocks):
            q, k, v = blk.qkv(blk.n1(x)).split([self.h * self.dh, self.kv * self.dh, self.kv * self.dh], -1)
            q = rot(q.view(self.h, self.dh))
            k = rot(k.view(self.kv, self.dh))
            v = v.view(self.kv, self.dh)
            kc = self.kc[i] * (1 - slot) + k[:, None, :] * slot          # (kv, ctx, dh)
            vc = self.vc[i] * (1 - slot) + v[:, None, :] * slot
            self.kc[i] = kc
            self.vc[i] = vc
            g = self.h // self.kv
            qg = q.view(self.kv, g, self.dh)
            att = torch.matmul(qg, kc.transpose(1, 2)) * self.dh ** -0.5 + mask   # (kv, g, ctx)
            a = torch.matmul(att.softmax(-1), vc).reshape(1, self.h * self.dh)
            x = x + blk.o(a)
            gg, u = blk.up(blk.n2(x)).chunk(2, -1)
            x = x + blk.down(torch.nn.functional.silu(gg) * u)
        return self.norm(x)


def step_inputs(m, pos):
    c = m.cfg; dh = c["d"] // c["heads"]; ctx = c["ctx"]
    inv = 1.0 / 10000 ** (np.arange(0, dh, 2) / dh)
    ang = pos * inv
    slot = np.zeros((ctx, 1), np.float32); slot[pos] = 1
    mask = np.full((1, ctx), -1e4, np.float32); mask[0, : pos + 1] = 0
    return np.cos(ang)[None].astype(np.float32), np.sin(ang)[None].astype(np.float32), slot, mask


def export(model_path, out):
    import coremltools as ct
    m, _, _ = load(model_path)
    t = Trunk(m).eval()
    d = m.cfg["d"]; ctx = m.cfg["ctx"]; dh = d // m.cfg["heads"]
    ex = (torch.zeros(1, d), *[torch.from_numpy(a) for a in step_inputs(m, 0)])
    with torch.no_grad():
        traced = torch.jit.trace(t, ex)
    mlm = ct.convert(
        traced,
        inputs=[ct.TensorType("x", (1, d)), ct.TensorType("cos", (1, dh // 2)), ct.TensorType("sin", (1, dh // 2)),
                ct.TensorType("slot", (ctx, 1)), ct.TensorType("mask", (1, ctx))],
        outputs=[ct.TensorType("hidden")],
        states=[ct.StateType(ct.TensorType(shape=(m.cfg["layers"], m.cfg["kv"], ctx, dh), dtype=np.float16), name="kc"),
                ct.StateType(ct.TensorType(shape=(m.cfg["layers"], m.cfg["kv"], ctx, dh), dtype=np.float16), name="vc")],
        minimum_deployment_target=ct.target.iOS18,
        compute_precision=ct.precision.FLOAT16,
    )
    mlm.save(out)
    print("saved", out)


def bench(model_path, pkg, words=24):
    import coremltools as ct
    m, words_list, idx = load(model_path)
    sent = "আমি আজ বাসায় ফিরে তোমাকে ফোন করব কারণ আমার মন ভালো নেই আর তুমি কি জানো".split()
    ids = [idx["<s>"]] + [idx.get(w, 1) for w in sent]
    ids = (ids * 3)[:words]
    with torch.no_grad():
        emb = m.ad.embed(torch.tensor([ids]))[0].numpy()
        ref = m.hidden(torch.tensor([ids]))[0].numpy()
    for cu in ("CPU_ONLY", "CPU_AND_GPU", "CPU_AND_NE", "ALL"):
        t0 = time.time()
        mlm = ct.models.MLModel(pkg, compute_units=getattr(ct.ComputeUnit, cu))
        load_ms = 1000 * (time.time() - t0)
        st = mlm.make_state()
        outs, times = [], []
        for p, e in enumerate(emb):
            cos, sin, slot, mask = step_inputs(m, p)
            t1 = time.perf_counter()
            r = mlm.predict({"x": e[None].astype(np.float32), "cos": cos, "sin": sin, "slot": slot, "mask": mask}, state=st)
            times.append(1000 * (time.perf_counter() - t1))
            outs.append(r["hidden"][0])
        outs = np.array(outs)
        err = np.abs(outs - ref).max() / np.abs(ref).max()
        # next-word agreement at each position: top-1 from the full head, float model vs this backend
        with torch.no_grad():
            a = m.ad.log_prob(torch.from_numpy(ref).float()).argmax(-1)
            b = m.ad.log_prob(torch.from_numpy(outs).float()).argmax(-1)
        agree = float((a == b).float().mean())
        print(f"{cu:12s} load {load_ms:7.0f} ms  per word median {np.median(times[2:]):6.3f} ms  "
              f"p90 {np.percentile(times[2:], 90):6.3f} ms  rel err {err:.4f}  top-1 agree {agree:.3f}", flush=True)


class TrunkANE(nn.Module):
    """No model state, channels-first (1, C, 1, 1) layout, 1x1 convolutions instead of Linear (the
    layout Apple recommends for the Neural Engine). The engine owns the cache: it passes the cached
    keys and values in and writes back the returned key and value of this position."""

    def __init__(self, m):
        super().__init__()
        c = m.cfg
        self.L, self.h, self.kv, self.ctx, self.d = c["layers"], c["heads"], c["kv"], c["ctx"], c["d"]
        self.dh = self.d // self.h
        conv = lambda lin: self._conv(lin)
        self.qkv = nn.ModuleList(conv(b.qkv) for b in m.blocks)
        self.o = nn.ModuleList(conv(b.o) for b in m.blocks)
        self.up = nn.ModuleList(conv(b.up) for b in m.blocks)
        self.down = nn.ModuleList(conv(b.down) for b in m.blocks)
        self.n1 = nn.ParameterList(nn.Parameter(b.n1.w.detach().view(1, -1, 1, 1)) for b in m.blocks)
        self.n2 = nn.ParameterList(nn.Parameter(b.n2.w.detach().view(1, -1, 1, 1)) for b in m.blocks)
        self.nf = nn.Parameter(m.norm.w.detach().view(1, -1, 1, 1))

    @staticmethod
    def _conv(lin):
        c = nn.Conv2d(lin.in_features, lin.out_features, 1, bias=False)
        c.weight.data = lin.weight.detach().view(lin.out_features, lin.in_features, 1, 1).clone()
        return c

    @staticmethod
    def _rms(x, w):  # x (1, C, 1, 1)
        return x * torch.rsqrt(x.pow(2).mean(1, keepdim=True) + 1e-6) * w

    def forward(self, x, cos, sin, mask, kc, vc):
        # x (1, d, 1, 1); cos/sin (1, dh/2); mask (1, ctx); kc/vc (L, ctx, dh) cache WITHOUT this position
        ks, vs = [], []
        half = self.dh // 2
        for i in range(self.L):
            qkv = self.qkv[i](self._rms(x, self.n1[i])).view(self.h + 2 * self.kv, self.dh)
            q, k, v = qkv[: self.h], qkv[self.h: self.h + self.kv], qkv[self.h + self.kv:]
            q = torch.cat([q[:, :half] * cos - q[:, half:] * sin, q[:, :half] * sin + q[:, half:] * cos], -1)
            k = torch.cat([k[:, :half] * cos - k[:, half:] * sin, k[:, :half] * sin + k[:, half:] * cos], -1)
            ks.append(k); vs.append(v)
            # scores against the cache plus this position's own key (kv = 1: every head shares them)
            sc = torch.matmul(q, kc[i].transpose(0, 1)) * self.dh ** -0.5 + mask        # (h, ctx)
            s0 = (q * k).sum(-1, keepdim=True) * self.dh ** -0.5                          # (h, 1)
            p = torch.cat([sc, s0], -1).softmax(-1)
            a = torch.matmul(p[:, :-1], vc[i]) + p[:, -1:] * v                            # (h, dh)
            x = x + self.o[i](a.reshape(1, self.d, 1, 1))
            g, u = self.up[i](self._rms(x, self.n2[i])).chunk(2, 1)
            x = x + self.down[i](torch.nn.functional.silu(g) * u)
        return self._rms(x, self.nf).view(1, self.d), torch.cat(ks, 0), torch.cat(vs, 0)


def export_ane(model_path, out):
    import coremltools as ct
    m, _, _ = load(model_path)
    assert m.cfg["kv"] == 1, "TrunkANE assumes one key/value head"
    t = TrunkANE(m).eval()
    d, ctx, L = m.cfg["d"], m.cfg["ctx"], m.cfg["layers"]; dh = d // m.cfg["heads"]
    cos, sin, _, mask = step_inputs(m, 0)
    ex = (torch.zeros(1, d, 1, 1), torch.from_numpy(cos), torch.from_numpy(sin), torch.from_numpy(mask),
          torch.zeros(L, ctx, dh), torch.zeros(L, ctx, dh))
    with torch.no_grad():
        traced = torch.jit.trace(t, ex)
    mlm = ct.convert(traced,
        inputs=[ct.TensorType("x", (1, d, 1, 1)), ct.TensorType("cos", (1, dh // 2)), ct.TensorType("sin", (1, dh // 2)),
                ct.TensorType("mask", (1, ctx)), ct.TensorType("kc", (L, ctx, dh)), ct.TensorType("vc", (L, ctx, dh))],
        outputs=[ct.TensorType("hidden"), ct.TensorType("k_new"), ct.TensorType("v_new")],
        minimum_deployment_target=ct.target.iOS18, compute_precision=ct.precision.FLOAT16)
    mlm.save(out)
    print("saved", out)


def bench_ane(model_path, pkg, words=24):
    import coremltools as ct
    m, _, idx = load(model_path)
    L, ctx, d = m.cfg["layers"], m.cfg["ctx"], m.cfg["d"]; dh = d // m.cfg["heads"]
    sent = "আমি আজ বাসায় ফিরে তোমাকে ফোন করব কারণ আমার মন ভালো নেই আর তুমি কি জানো".split()
    ids = ([idx["<s>"]] + [idx.get(w, 1) for w in sent]) * 3
    ids = ids[:words]
    with torch.no_grad():
        emb = m.ad.embed(torch.tensor([ids]))[0].numpy()
        ref = m.hidden(torch.tensor([ids]))[0].numpy()
    for cu in ("CPU_ONLY", "CPU_AND_GPU", "CPU_AND_NE", "ALL"):
        t0 = time.time()
        mlm = ct.models.MLModel(pkg, compute_units=getattr(ct.ComputeUnit, cu))
        load_ms = 1000 * (time.time() - t0)
        kc = np.zeros((L, ctx, dh), np.float32); vc = np.zeros_like(kc)
        outs, times = [], []
        for p, e in enumerate(emb):
            cos, sin, _, _ = step_inputs(m, p)
            mask = np.full((1, ctx), -1e4, np.float32); mask[0, :p] = 0   # cache holds positions < p
            t1 = time.perf_counter()
            r = mlm.predict({"x": e.reshape(1, d, 1, 1).astype(np.float32), "cos": cos, "sin": sin, "mask": mask,
                             "kc": kc, "vc": vc})
            times.append(1000 * (time.perf_counter() - t1))
            kc[:, p], vc[:, p] = r["k_new"], r["v_new"]
            outs.append(r["hidden"][0])
        outs = np.array(outs)
        err = np.abs(outs - ref).max() / np.abs(ref).max()
        with torch.no_grad():
            agree = float((m.ad.log_prob(torch.from_numpy(ref).float()).argmax(-1) ==
                           m.ad.log_prob(torch.from_numpy(outs).float()).argmax(-1)).float().mean())
        print(f"{cu:12s} load {load_ms:7.0f} ms  per word median {np.median(times[2:]):6.3f} ms  "
              f"p90 {np.percentile(times[2:], 90):6.3f} ms  rel err {err:.4f}  top-1 agree {agree:.3f}", flush=True)


def plan(pkg):
    import collections, coremltools as ct
    from coremltools.models.compute_plan import MLComputePlan
    compiled = ct.utils.compile_model(pkg)
    for cu in (ct.ComputeUnit.CPU_AND_NE, ct.ComputeUnit.ALL):
        pl = MLComputePlan.load_from_path(path=compiled, compute_units=cu)
        c, ops = collections.Counter(), collections.Counter()
        for fn in pl.model_structure.program.functions.values():
            for op in fn.block.operations:
                u = pl.get_compute_device_usage_for_mlprogram_operation(op)
                if u is not None:
                    dev = type(u.preferred_compute_device).__name__.replace("ML", "").replace("ComputeDevice", "")
                    c[dev] += 1
                    if dev == "CPU":
                        ops[op.operator_name] += 1
        print(cu, dict(c), "CPU ops:", dict(ops.most_common(8)))


if __name__ == "__main__":
    {"export": export, "bench": bench, "export-ane": export_ane, "bench-ane": bench_ane, "plan": plan}[sys.argv[1]](*sys.argv[2:])
