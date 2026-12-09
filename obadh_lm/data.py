"""Corpus preparation: recipe -> normalized, decontaminated text -> vocabulary -> token files.

A corpus is described by a recipe (JSON). See docs/data.md for the format and the reasons behind
each rule. Output directory layout:

  main.txt            training text, one sentence per line, sources repeated as the recipe says
  conversational.txt  text mixed into each batch during the learning-rate decay (optional)
  heldout.txt         documents never trained on, for perplexity and the memorization test
  vocab.tsv           <s>, <unk>, then the N most frequent words of main.txt with their counts
  *.u32               token ids, <s> before every sentence
  prepare.json        what was kept and dropped, per source
"""
import collections, glob, gzip, json, os, sys, unicodedata
import numpy as np

from .model import BOS, UNK

BANGLA = (0x0980, 0x09FF)
ZERO_WIDTH = {"‌", "‍"}
NGRAM = 5


def words(line):
    """The word sequence of one line: NFC, zero-width joiners removed, every character outside the
    Bangla block treated as a separator (so punctuation, digits in other scripts and Latin text drop out)."""
    s = unicodedata.normalize("NFC", line)
    out, cur = [], []
    for ch in s:
        if ch in ZERO_WIDTH:
            continue
        if BANGLA[0] <= ord(ch) <= BANGLA[1]:
            cur.append(ch)
        elif cur:
            out.append("".join(cur)); cur = []
    if cur:
        out.append("".join(cur))
    return out


def read_lines(path):
    """Lines of a .txt or .txt.gz file; a blank line ends a document."""
    op = gzip.open if path.endswith(".gz") else open
    with op(path, "rt", encoding="utf-8") as f:
        for line in f:
            yield line.rstrip("\n")


def grams(toks):
    if len(toks) < NGRAM:
        return {tuple(toks)}
    return {tuple(toks[i:i + NGRAM]) for i in range(len(toks) - NGRAM + 1)}


def banned_grams(patterns, base):
    """Every 5-gram (or whole sentence, if shorter) of every evaluation sentence. Plain text files
    hold one sentence per line; .tsv files are next-word rows (id, context, gold), read as context + gold."""
    banned, n = set(), 0
    for pat in patterns:
        for path in sorted(glob.glob(os.path.join(base, pat))):
            for line in read_lines(path):
                toks = words(" ".join(line.split("\t")[1:]) if path.endswith(".tsv") else line)
                if toks:
                    banned |= grams(toks); n += 1
    return banned, n


def prepare(recipe_path, out_dir, vocab_size=200_000):
    recipe = json.load(open(recipe_path, encoding="utf-8"))
    base = os.path.dirname(os.path.abspath(recipe_path))
    os.makedirs(out_dir, exist_ok=True)
    banned, n_eval = banned_grams(recipe.get("exclude", []), base)
    report = {"recipe": os.path.basename(recipe_path), "eval_sentences": n_eval, "sources": []}
    outs = {r: open(os.path.join(out_dir, f"{r}.txt"), "w", encoding="utf-8")
            for r in ("main", "conversational", "heldout")}
    for src in recipe["sources"]:
        roles = src.get("roles", [src.get("role", "main")])
        reps = int(src.get("repeat", 1))
        kept = dropped = docs = 0
        files = sorted(p for pat in src["files"] for p in glob.glob(os.path.join(base, pat)))
        if not files:
            raise SystemExit(f"source {src['name']!r}: no files match {src['files']}")
        for path in files:
            last = ""
            for line in read_lines(path):
                last = line
                if not line.strip():
                    docs += 1
                    for r in roles:
                        if r == "heldout":
                            outs[r].write("\n")
                    continue
                toks = words(line)
                if not toks:
                    continue
                if "heldout" not in roles and grams(toks) & banned:
                    dropped += 1
                    continue
                s = " ".join(toks) + "\n"
                for r in roles:
                    for _ in range(1 if r == "heldout" else reps):
                        outs[r].write(s)
                kept += 1
            if last.strip():  # a file ends its last document
                docs += 1
                for r in roles:
                    if r == "heldout":
                        outs[r].write("\n")
        rec = {"name": src["name"], "roles": roles, "repeat": reps, "files": len(files),
               "documents": docs, "sentences_kept": kept, "sentences_dropped": dropped}
        report["sources"].append(rec)
        print(json.dumps(rec, ensure_ascii=False), file=sys.stderr)
    for f in outs.values():
        f.close()
    vocab(os.path.join(out_dir, "main.txt"), os.path.join(out_dir, "vocab.tsv"), vocab_size, report)
    for r in ("main", "conversational", "heldout"):
        txt = os.path.join(out_dir, f"{r}.txt")
        if os.path.getsize(txt):
            report[f"{r}_tokens"] = encode(txt, os.path.join(out_dir, "vocab.tsv"), os.path.join(out_dir, f"{r}.u32"))
    json.dump(report, open(os.path.join(out_dir, "prepare.json"), "w"), indent=1, ensure_ascii=False)
    return report


def vocab(text, out, size, report=None):
    c = collections.Counter()
    for line in open(text, encoding="utf-8"):
        c.update(line.split())
    total = sum(c.values())
    top = c.most_common(size)
    with open(out, "w", encoding="utf-8") as f:
        f.write(f"{BOS}\t0\n{UNK}\t0\n")
        for w, n in top:
            f.write(f"{w}\t{n}\n")
    cov = sum(n for _, n in top) / max(total, 1)
    print(f"vocabulary: {len(top)} words cover {100 * cov:.2f}% of {total} running words", file=sys.stderr)
    if report is not None:
        report.update(vocab_words=len(top), vocab_coverage=round(cov, 5), main_running_words=total,
                      main_distinct_words=len(c))


def encode(text, vocab_path, out):
    """uint32 ids, <s> before each sentence. Blank lines (document ends) are skipped."""
    ws = [line.rstrip("\n").split("\t")[0] for line in open(vocab_path, encoding="utf-8")]
    idx = {w: i for i, w in enumerate(ws)}
    bos, unk = idx[BOS], idx[UNK]
    n = 0
    with open(text, encoding="utf-8") as f, open(out, "wb") as g:
        buf = []
        for line in f:
            toks = line.split()
            if not toks:
                continue
            buf.append(bos)
            buf.extend(idx.get(w, unk) for w in toks)
            if len(buf) > 1 << 20:
                np.asarray(buf, dtype=np.uint32).tofile(g); n += len(buf); buf = []
        np.asarray(buf, dtype=np.uint32).tofile(g); n += len(buf)
    print(f"{n} tokens -> {out}", file=sys.stderr)
    return n
