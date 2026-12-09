"""Training: random 64-word windows from the token stream, AdamW, warmup-stable-decay schedule.

During the final 20% of steps (the decay), a fixed share of each batch is drawn from the
conversational stream, so the model ends on the register people type in.
"""
import math, os, time
import numpy as np
import torch

from .model import WordLM, build, device, read_vocab, save


def tokens(path):
    return np.memmap(path, dtype=np.uint32 if path.endswith(".u32") else np.uint16, mode="r")


def train(a):
    torch.manual_seed(a.seed)
    dev = device()
    data = tokens(a.tokens_file)
    mix = tokens(a.mix) if a.mix else None
    words, _ = read_vocab(a.vocab)
    if a.init:
        ck = torch.load(a.init, map_location="cpu", weights_only=False)
        model = build(ck["cfg"]); model.load_state_dict(ck["state"])
    else:
        model = WordLM(len(words), d=a.d, layers=a.layers, heads=a.heads, kv=a.kv, ff=a.ff or int(8 * a.d / 3),
                       ctx=a.ctx, cutoffs=[int(c) for c in a.cutoffs.split(",")], div=a.div, drop=a.drop)
    model = model.to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    ctx, batch = model.cfg["ctx"], a.batch
    steps = int(a.train_tokens / (ctx * batch))
    print(f"device {dev}, vocab {len(words)}, params {n_params / 1e6:.1f}M, {len(data) / 1e6:.0f}M tokens, "
          f"{steps} steps of {ctx * batch}", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.1, betas=(0.9, 0.98))
    warm = min(1000, steps // 20)
    dstart = int((1 - a.decay) * steps)
    if a.sched == "wsd":
        lr_at = lambda s: min(1.0, (s + 1) / warm) * (1.0 if s < dstart else max(0.0, (steps - s) / (steps - dstart)))
        mix_from = dstart
    else:
        lr_at = lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps))
        mix_from = 0
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    rng = np.random.default_rng(a.seed)
    half = torch.bfloat16 if a.amp_dtype == "bf16" else torch.float16
    scaler = torch.amp.GradScaler(dev.type, enabled=a.amp and half == torch.float16)
    state_path, start = a.out + ".state", 0
    if a.resume and os.path.exists(state_path):  # continue after an interrupted allocation
        st = torch.load(state_path, map_location="cpu", weights_only=False)
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"])
        scaler.load_state_dict(st["scaler"]); sched.load_state_dict(st["sched"])
        rng.bit_generator.state = st["rng"]; start = st["step"]
        print(f"resumed at step {start}", flush=True)

    def checkpoint(step):
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(),
                    "sched": sched.state_dict(), "rng": rng.bit_generator.state, "step": step}, state_path + ".tmp")
        os.replace(state_path + ".tmp", state_path)
        save(model, a.vocab, a.out)

    t0, acc, cnt, last_save = time.time(), None, 0, time.time()
    model.train()
    for step in range(start, steps):
        rows = [data[i:i + ctx + 1] for i in rng.integers(0, len(data) - ctx - 1, batch)]
        if mix is not None and step >= mix_from:
            k = int(round(a.mix_frac * batch))
            rows[:k] = [mix[i:i + ctx + 1] for i in rng.integers(0, len(mix) - ctx - 1, k)]
        x = torch.from_numpy(np.stack(rows).astype(np.int64)).to(dev)
        with torch.autocast(dev.type, dtype=half, enabled=a.amp):
            h = model.hidden(x[:, :-1])
        loss = model.loss(h.float().reshape(-1, h.shape[-1]), x[:, 1:].reshape(-1))
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt); scaler.update(); sched.step()
        acc = loss.detach() if acc is None else acc + loss.detach()
        cnt += 1
        if (step + 1) % 500 == 0 or step == steps - 1:
            run = (acc / cnt).item(); acc, cnt = None, 0
            el, done = time.time() - t0, step + 1 - start
            print(f"step {step + 1}/{steps} loss {run:.3f} ppl {math.exp(run):.0f} "
                  f"{done * batch * ctx / el:.0f} tok/s eta {(steps - step) * el / done / 3600:.2f} h", flush=True)
        if time.time() - last_save > 60 * a.save_min:
            checkpoint(step + 1); last_save = time.time()
    checkpoint(steps)
    print("saved", a.out)
