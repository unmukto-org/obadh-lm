"""End-to-end smoke test on a made-up corpus: prepare, train a few steps, export, evaluate."""
import gzip, json, os, subprocess, sys, tempfile

SENTENCES = ["আমি আজ বাসায় যাব", "তুমি কি খেয়েছ", "আমরা কাল দেখা করব", "সে বই পড়ছে",
             "আমি তোমাকে ফোন করব", "আজ খুব গরম", "তুমি কোথায় যাচ্ছ", "আমি ভাত খেয়েছি"]


def run(*args):
    subprocess.run([sys.executable, "-m", "obadh_lm", *args], check=True,
                   cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def test_pipeline():
    d = tempfile.mkdtemp()
    os.makedirs(f"{d}/text")
    with gzip.open(f"{d}/text/a.txt.gz", "wt", encoding="utf-8") as f:
        for i in range(400):
            f.write(SENTENCES[i % len(SENTENCES)] + "।\n" + ("\n" if i % 20 == 19 else ""))
    with open(f"{d}/heldout.txt", "w", encoding="utf-8") as f:
        held = [x for x in SENTENCES if "ফোন" not in x]  # its words only occur in the excluded sentence
        f.write("\n\n".join("\n".join((held[i:] + held[:i]) * 3) for i in range(4)) + "\n")
    with open(f"{d}/eval.tsv", "w", encoding="utf-8") as f:
        f.write("1\tআমি তোমাকে ফোন\tকরব\n2\tআমি আজ\tবাসায়\n")
    json.dump({"sources": [{"name": "toy", "files": ["text/*.txt.gz"], "roles": ["main", "conversational"]},
                           {"name": "held", "files": ["heldout.txt"], "roles": ["heldout"]}],
               "exclude": ["eval.tsv"]}, open(f"{d}/recipe.json", "w"))
    run("prepare", f"{d}/recipe.json", f"{d}/out", "--vocab-size", "100")
    rep = json.load(open(f"{d}/out/prepare.json"))
    assert rep["sources"][0]["sentences_dropped"] == 50  # the eval sentence (every 8th line)
    o = f"{d}/out"
    run("train", f"{o}/main.u32", f"{o}/vocab.tsv", f"{o}/m.pt", "--train-tokens", "20000", "--batch", "8",
        "--d", "32", "--layers", "2", "--heads", "4", "--kv", "2", "--ff", "48", "--cutoffs", "8,16",
        "--mix", f"{o}/conversational.u32")
    run("export", f"{o}/m.pt", f"{o}/m.obnlm")
    run("check", f"{o}/m.pt", f"{o}/m.obnlm", f"{d}/eval.tsv")
    run("next", f"{o}/m.pt", f"{d}/eval.tsv", f"{o}/next.jsonl")
    run("typed", f"{o}/m.pt", f"{d}/eval.tsv")
    run("perplexity", f"{o}/m.pt", f"{o}/heldout.u32")
    run("memorization", f"{o}/m.pt", f"{d}/heldout.txt", f"{d}/heldout.txt", "--n", "10")


if __name__ == "__main__":
    test_pipeline(); print("ok")
