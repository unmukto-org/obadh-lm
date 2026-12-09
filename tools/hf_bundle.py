"""Assemble the Hugging Face release folder for one model version.

  python tools/hf_bundle.py MODEL.pt VOCAB.tsv MODEL.obnlm OUT_DIR

Writes model.safetensors (float32 weights), config.json, vocab.tsv, obadh-lm.obnlm (device file),
README.md (model card: YAML header + this repository's README with figure links made absolute)
and SHA256SUMS.
"""
import hashlib, json, os, re, shutil, sys
import torch
from safetensors.torch import save_file

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GITHUB_RAW = "https://raw.githubusercontent.com/unmukto-org/obadh-lm/main/"
GITHUB = "https://github.com/unmukto-org/obadh-lm/blob/main/"
CARD_HEADER = """---
license: mit
language:
- bn
library_name: pytorch
pipeline_tag: text-generation
tags:
- bangla
- bengali
- keyboard
- next-word-prediction
- autocorrect
- on-device
---

"""


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main(model, vocab, obnlm, out):
    os.makedirs(out, exist_ok=True)
    ck = torch.load(model, map_location="cpu", weights_only=False)
    save_file({k: v.float().contiguous() for k, v in ck["state"].items()}, os.path.join(out, "model.safetensors"),
              metadata={"format": "pt"})
    json.dump({"architecture": "obadh-lm word transformer", **ck["cfg"]}, open(os.path.join(out, "config.json"), "w"), indent=1)
    shutil.copyfile(vocab, os.path.join(out, "vocab.tsv"))
    shutil.copyfile(obnlm, os.path.join(out, "obadh-lm.obnlm"))
    card = open(os.path.join(ROOT, "README.md"), encoding="utf-8").read()
    card = re.sub(r'(srcset|src)="(figures/[^"]+)"', lambda m: f'{m.group(1)}="{GITHUB_RAW}{m.group(2)}"', card)
    card = re.sub(r"\]\((?!https?://|#)([^)]+)\)", lambda m: f"]({GITHUB}{m.group(1)})", card)
    card = card.replace("This repository holds the code", "The GitHub repository [unmukto-org/obadh-lm](https://github.com/unmukto-org/obadh-lm) holds the code", 1)
    open(os.path.join(out, "README.md"), "w", encoding="utf-8").write(CARD_HEADER + card)
    files = ["model.safetensors", "config.json", "vocab.tsv", "obadh-lm.obnlm"]
    with open(os.path.join(out, "SHA256SUMS"), "w") as f:
        for name in files:
            f.write(f"{sha256(os.path.join(out, name))}  {name}\n")
    print(open(os.path.join(out, "SHA256SUMS")).read(), end="")


if __name__ == "__main__":
    main(*sys.argv[1:5])
