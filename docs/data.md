# Training data format

`python -m obadh_lm prepare RECIPE OUT_DIR` turns a corpus into the files the trainer reads. A corpus
is any directory of text files plus a recipe that says what each file is for. Nothing in this
repository depends on a particular corpus; the released model was trained on the corpus described in
the [README](../README.md#3-data), prepared with exactly this format.

## Text files

- UTF-8, plain (`.txt`) or gzip-compressed (`.txt.gz`). Gzip shards keep each file under the
  100 MB limit of a plain Git repository without Git LFS.
- One sentence per line. Sentence splitting is the corpus builder's job; the trainer never joins
  lines, and each line is preceded by a sentence-start token `<s>`.
- A blank line ends a document. Documents matter in two places: held-out text is split by document
  (never by sentence, so no document is half in training and half in test), and the memorization
  test draws its windows from inside one document.

## What counts as a word

`obadh_lm.data.words` defines it, and every command uses the same function:

1. Unicode NFC normalization.
2. Zero-width non-joiner and zero-width joiner (U+200C, U+200D) are removed.
3. Every character outside the Bangla block (U+0980 to U+09FF) is a separator. Punctuation, the
   danda (U+0964, which sits in the Devanagari block), Latin text, emoji and ASCII digits therefore
   drop out; Bangla digits stay.
4. What remains, split on separators, is the word sequence.

The keyboard asks about words the user types in Bangla script, so the model only ever sees those.

## Recipe

A JSON file next to (or above) the text. Paths are glob patterns relative to the recipe.

```json
{
  "sources": [
    {"name": "literature",   "files": ["literature/train-*.txt.gz"], "roles": ["main"]},
    {"name": "news",         "files": ["news/*.txt.gz"],             "roles": ["main"]},
    {"name": "encyclopedia", "files": ["wiki/*.txt.gz"],             "roles": ["main"]},
    {"name": "chat",         "files": ["chat/*.txt.gz"],             "roles": ["main", "conversational"], "repeat": 5},
    {"name": "dialogue",     "files": ["literature/dialogue-*.txt.gz"], "roles": ["conversational"]},
    {"name": "heldout",      "files": ["literature/test-*.txt.gz"],  "roles": ["heldout"]}
  ],
  "exclude": ["eval/*.tsv"]
}
```

| field | meaning |
|---|---|
| `roles: main` | the training stream: random 64-word windows are drawn from it at every step |
| `roles: conversational` | a second stream; during the learning-rate decay, a fixed share of every batch (30% by default, `--mix-frac`) comes from it |
| `roles: heldout` | never trained on; used for perplexity and as the held-out side of the memorization test |
| `repeat` | write each kept sentence this many times (small sources that should weigh more) |
| `exclude` | evaluation files; any training sentence sharing a 5-gram with one of their sentences is dropped (a whole sentence if it is shorter than 5 words). `.tsv` files are read as next-word rows `id, context, gold` and their sentence is context + gold; other files hold one sentence per line |

A source may have several roles. Held-out sources are never decontaminated (they are evaluation
text themselves) and never repeated.

## Output

| file | content |
|---|---|
| `main.txt`, `conversational.txt`, `heldout.txt` | normalized text, one sentence per line |
| `vocab.tsv` | `<s>`, `<unk>`, then the `--vocab-size` most frequent words of `main.txt` with their counts, most frequent first |
| `main.u32`, `conversational.u32`, `heldout.u32` | little-endian uint32 word ids, `<s>` before every sentence |
| `prepare.json` | per source: files, documents, sentences kept and dropped; vocabulary coverage |

The vocabulary order is significant: the adaptive embedding puts the first 8,000 ids in its widest
band and the rarest in its narrowest, so ids must stay sorted by frequency.

## Training on the output

```
python -m obadh_lm train OUT_DIR/main.u32 OUT_DIR/vocab.tsv model.pt \
    --mix OUT_DIR/conversational.u32 --amp
```

The defaults are the released configuration (section 4 of the README). `--train-tokens` sets the
length; `--d`, `--layers`, `--heads`, `--kv`, `--ff` and `--cutoffs` set the shape.

## Next-word test files

`next`, `typed` and `check` read TSV rows `id <TAB> context words <TAB> gold next word`, one row per
predicted position. The context is the words of the same sentence before the gold word, already in
the word form above.
