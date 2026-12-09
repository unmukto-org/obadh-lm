"""Command line: python -m obadh_lm COMMAND ...  (python -m obadh_lm COMMAND -h for details)."""
import argparse

from . import data, evaluate, export


def main():
    ap = argparse.ArgumentParser(prog="python -m obadh_lm")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("prepare", help="recipe -> text, vocabulary, token files")
    p.add_argument("recipe"); p.add_argument("out_dir")
    p.add_argument("--vocab-size", type=int, default=200_000)

    p = sub.add_parser("train", help="train a model")
    p.add_argument("tokens_file"); p.add_argument("vocab"); p.add_argument("out")
    p.add_argument("--train-tokens", type=float, default=1.7e9, help="tokens to train on (windows x context)")
    p.add_argument("--batch", type=int, default=256); p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--d", type=int, default=320); p.add_argument("--layers", type=int, default=12)
    p.add_argument("--heads", type=int, default=5); p.add_argument("--kv", type=int, default=1)
    p.add_argument("--ff", type=int, default=864); p.add_argument("--ctx", type=int, default=64)
    p.add_argument("--cutoffs", default="8000,32000"); p.add_argument("--div", type=int, default=4)
    p.add_argument("--drop", type=float, default=0.0)
    p.add_argument("--sched", default="wsd", choices=["wsd", "cosine"])
    p.add_argument("--decay", type=float, default=0.2, help="share of steps in the WSD decay")
    p.add_argument("--mix", help="conversational token file drawn into batches during the decay")
    p.add_argument("--mix-frac", type=float, default=0.3)
    p.add_argument("--amp", action="store_true"); p.add_argument("--amp-dtype", default="bf16", choices=["bf16", "fp16"])
    p.add_argument("--init", help="checkpoint to continue from"); p.add_argument("--resume", action="store_true")
    p.add_argument("--save-min", type=float, default=10); p.add_argument("--seed", type=int, default=1)

    p = sub.add_parser("export", help="checkpoint -> on-device .obnlm file"); p.add_argument("model"); p.add_argument("out")
    p = sub.add_parser("check", help="on-device file vs float model"); p.add_argument("model"); p.add_argument("obnlm"); p.add_argument("test")
    p = sub.add_parser("vectors", help="reference outputs for runtime tests"); p.add_argument("obnlm"); p.add_argument("out")
    p = sub.add_parser("tiny", help="random tiny model + vectors for runtime tests"); p.add_argument("out_dir")

    p = sub.add_parser("next", help="top-k next words for a test file"); p.add_argument("model"); p.add_argument("test"); p.add_argument("out")
    p = sub.add_parser("typed", help="accuracy after 0-3 typed letters, and by context length")
    p.add_argument("model"); p.add_argument("tests", nargs="+"); p.add_argument("--json")
    p = sub.add_parser("perplexity", help="held-out perplexity"); p.add_argument("model"); p.add_argument("tokens_file")
    p.add_argument("--windows", type=int, default=20000)
    p = sub.add_parser("memorization", help="extraction test: trained vs held-out documents")
    p.add_argument("model"); p.add_argument("train_docs"); p.add_argument("heldout_docs"); p.add_argument("--n", type=int, default=4000)

    a = ap.parse_args()
    if a.cmd == "prepare":
        data.prepare(a.recipe, a.out_dir, a.vocab_size)
    elif a.cmd == "train":
        from . import train
        train.train(a)
    elif a.cmd == "export":
        export.export(a.model, a.out)
    elif a.cmd == "check":
        export.check(a.model, a.obnlm, a.test)
    elif a.cmd == "vectors":
        export.vectors(a.obnlm, a.out)
    elif a.cmd == "tiny":
        export.tiny(a.out_dir)
    elif a.cmd == "next":
        evaluate.next_words(a.model, a.test, a.out)
    elif a.cmd == "typed":
        evaluate.typed(a.model, a.tests, a.json)
    elif a.cmd == "perplexity":
        evaluate.perplexity(a.model, a.tokens_file, a.windows)
    elif a.cmd == "memorization":
        evaluate.memorization(a.model, a.train_docs, a.heldout_docs, a.n)


if __name__ == "__main__":
    main()
