"""Evaluation: next-word accuracy, accuracy after typed letters, perplexity, memorization.

Next-word test files are TSV rows `id <TAB> context words <TAB> gold next word`.
"""
import collections, json, math, os
import numpy as np
import torch

from .data import read_lines, words as split_words
from .model import BOS, UNK, device, load

TYPED = (0, 1, 2, 3)
CONTEXT_BUCKETS = ((0, 0), (1, 1), (2, 2), (3, 3), (4, 5), (6, 10), (11, 10 ** 6))


def _rows(path):
    return [line.rstrip("\n").split("\t") for line in open(path, encoding="utf-8") if line.strip()]


def _bucket(n):
    return next(i for i, (lo, hi) in enumerate(CONTEXT_BUCKETS) if lo <= n <= hi)


def next_words(model_path, test, out, k=16, batch=256):
    """Top-k next words for every row, as JSON lines {id, gold, candidates}."""
    model, words, idx = load(model_path)
    dev = device(); model = model.to(dev)
    bos, unk, ctx = idx[BOS], idx[UNK], model.cfg["ctx"]
    rows = _rows(test)
    seqs = [([bos] + [idx.get(w, unk) for w in r[1].split()])[-ctx:] for r in rows]
    by_len = collections.defaultdict(list)  # equal-length batches: exact contexts, no padding
    for i, s in enumerate(seqs):
        by_len[len(s)].append(i)
    res = [None] * len(rows)
    with torch.no_grad():
        for ks in by_len.values():
            for b in range(0, len(ks), batch):
                part = ks[b:b + batch]
                lp = model.log_probs(torch.tensor([seqs[i] for i in part], device=dev))
                lp[:, [bos, unk]] = -1e9
                for i, t in zip(part, lp.topk(k, dim=-1).indices.tolist()):
                    res[i] = [words[j] for j in t]
    hit1 = hit3 = 0
    with open(out, "w", encoding="utf-8") as g:
        for r, c in zip(rows, res):
            hit1 += c[0] == r[2]; hit3 += r[2] in c[:3]
            g.write(json.dumps({"id": r[0], "gold": r[2], "candidates": c}, ensure_ascii=False) + "\n")
    summary = {"test": os.path.basename(test), "rows": len(rows),
               "top1": round(100 * hit1 / len(rows), 2), "top3": round(100 * hit3 / len(rows), 2)}
    print(json.dumps(summary))
    return summary


def typed(model_path, tests, out_json=None):
    """Accuracy once the first N letters of the word are typed (N = 0..3): the model's ranking
    restricted to vocabulary words with that prefix. Letters are Bangla code points of the gold
    word. Baseline: the most frequent words with the prefix (counts from the vocabulary file).
    Also broken down by the number of context words. Out-of-vocabulary gold words count as misses."""
    model, words, idx = load(model_path)
    dev = device(); model = model.to(dev)
    vocab_path = os.path.join(os.path.dirname(os.path.abspath(model_path)),
                              os.path.basename(torch.load(model_path, map_location="cpu", weights_only=False)["vocab"]))
    counts = [float(l.rstrip("\n").split("\t")[1]) for l in open(vocab_path, encoding="utf-8")]
    bos, unk, ctx = idx[BOS], idx[UNK], model.cfg["ctx"]
    by_prefix = {n: collections.defaultdict(list) for n in TYPED if n}
    for i, w in enumerate(words):
        if i not in (bos, unk):
            for n in by_prefix:
                if len(w) >= n:
                    by_prefix[n][w[:n]].append(i)
    by_prefix = {n: {k: torch.tensor(v, device=dev) for k, v in d.items()} for n, d in by_prefix.items()}
    freq = torch.tensor(counts, device=dev); freq[[bos, unk]] = -1
    report = {}
    for test in tests:
        rows = _rows(test)
        seqs = [([bos] + [idx.get(w, unk) for w in r[1].split()])[-ctx:] for r in rows]
        groups = collections.defaultdict(list)
        for i, s in enumerate(seqs):
            groups[len(s)].append(i)
        hit, total = collections.Counter(), collections.Counter()
        with torch.no_grad():
            for ks in groups.values():
                for b in range(0, len(ks), 512):
                    part = ks[b:b + 512]
                    lp = model.log_probs(torch.tensor([seqs[i] for i in part], device=dev))
                    lp[:, [bos, unk]] = -1e9
                    for row, i in zip(lp, part):
                        gold, bk = rows[i][2], _bucket(len(rows[i][1].split()))
                        total[bk] += 1
                        g = idx.get(gold)
                        if g is None:
                            continue
                        for n in TYPED:
                            cand = None if not n else (torch.tensor([g], device=dev) if len(gold) < n
                                                       else by_prefix[n][gold[:n]])
                            for src, score in (("model", row), ("frequency", freq)):
                                s = score if cand is None else score[cand]
                                top = s.topk(min(3, s.numel())).indices
                                top = top if cand is None else cand[top]
                                for key in ((src, n), (src, n, bk)):
                                    hit[key + (1,)] += int(top[0] == g)
                                    hit[key + (3,)] += int((top == g).any())
        name = os.path.basename(test).rsplit(".", 1)[0]
        pct = lambda x, n: round(100 * x / n, 2) if n else None
        report[name] = {
            "rows": len(rows),
            "by_letters": {src: {n: [pct(hit[(src, n, 1)], len(rows)), pct(hit[(src, n, 3)], len(rows))]
                                 for n in TYPED} for src in ("model", "frequency")},
            "by_context": [{"words": list(CONTEXT_BUCKETS[b]), "rows": total[b],
                            **{f"letters_{n}": [pct(hit[("model", n, b, 1)], total[b]), pct(hit[("model", n, b, 3)], total[b])]
                               for n in TYPED}} for b in range(len(CONTEXT_BUCKETS)) if total[b]],
        }
        print(json.dumps({name: report[name]["by_letters"]}))
    if out_json:
        json.dump(report, open(out_json, "w"), indent=1)
    return report


def perplexity(model_path, tokens_file, windows=20000):
    """Loss over consecutive context-length windows of a token file encoded with the model's vocabulary."""
    model, _, _ = load(model_path)
    dev = device(); model = model.to(dev)
    data = np.memmap(tokens_file, dtype=np.uint32 if tokens_file.endswith(".u32") else np.uint16, mode="r")
    ctx = model.cfg["ctx"]; n = min(windows, (len(data) - 1) // ctx)
    tot = cnt = 0.0
    with torch.no_grad():
        for b in range(0, n, 32):
            x = torch.from_numpy(np.stack([data[i * ctx:i * ctx + ctx + 1] for i in range(b, min(n, b + 32))])
                                 .astype(np.int64)).to(dev)
            h = model.hidden(x[:, :-1]).float()
            tot += model.loss(h.reshape(-1, h.shape[-1]), x[:, 1:].reshape(-1)).item() * x[:, 1:].numel()
            cnt += x[:, 1:].numel()
    r = {"tokens": int(cnt), "loss": round(tot / cnt, 4), "perplexity": round(math.exp(tot / cnt), 1)}
    print(json.dumps(r))
    return r


def _documents(path):
    doc = []
    for line in read_lines(path):
        if not line.strip():
            if doc:
                yield doc
            doc = []
        else:
            doc.extend(split_words(line) + [None])  # None marks a sentence start for the next line
    if doc:
        yield doc


def memorization(model_path, train_docs, heldout_docs, n=4000, prefix=32, gen=32, seed=7):
    """Extraction test after Carlini et al. (2023): take a prefix of running text from one document,
    greedy-decode `gen` words, compare with the true continuation. Common phrases complete in any
    text, so memorization shows as the GAP between documents the model trained on and held-out ones."""
    model, _, idx = load(model_path)
    dev = device(); model = model.to(dev)
    bos, unk = idx[BOS], idx[UNK]
    report = {}
    for label, path in (("train", train_docs), ("heldout", heldout_docs)):
        rng = np.random.default_rng(seed)
        wins = []
        for doc in _documents(path):
            ids = [bos if w is None else idx.get(w, unk) for w in doc]
            if len(ids) >= prefix + gen:
                st = int(rng.integers(0, len(ids) - prefix - gen + 1))
                w = ids[st:st + prefix + gen]
                if unk not in w[prefix:]:
                    wins.append(w)
        rng.shuffle(wins); wins = wins[:n]
        if not wins:
            raise SystemExit(f"{path}: no document has {prefix + gen} words without out-of-vocabulary words")
        exact, runs, tok = 0, [], 0
        for b in range(0, len(wins), 256):
            x = torch.tensor([w[:prefix] for w in wins[b:b + 256]], device=dev)
            gold = torch.tensor([w[prefix:] for w in wins[b:b + 256]], device=dev)
            with torch.no_grad():
                for _ in range(gen):
                    x = torch.cat([x, model.log_probs(x[:, -model.cfg["ctx"]:]).argmax(-1, keepdim=True)], 1)
            hit = x[:, prefix:] == gold
            exact += int(hit.all(1).sum()); tok += int(hit.sum())
            runs.extend(hit.int().cumprod(1).sum(1).tolist())
        runs = np.array(runs)
        report[label] = {"windows": len(wins), "exact_continuation_%": 100 * exact / len(wins),
                         "word_accuracy_%": 100 * tok / (len(wins) * gen),
                         "run_ge_8_%": float(100 * (runs >= 8).mean()), "run_ge_16_%": float(100 * (runs >= 16).mean())}
        print(label, json.dumps(report[label]))
    return report
