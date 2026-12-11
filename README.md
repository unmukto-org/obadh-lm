# obadh-lm: a small word-level language model for Bangla typing

obadh-lm is a 20.9M-parameter decoder-only transformer over whole Bangla words. It does two jobs in
the [Obadh](https://github.com/unmukto-org/obadh_engine) keyboard: it scores how well each candidate for a
typed word fits the sentence so far (correction ranking), and it predicts the next word (suggestions). The device file is
31.1 MB, and on an iPad Pro (M4) adding a word to the context takes about 1 ms. With no letters of the next word typed,
it places the correct word first 14 to 17% of the time across four test sets. The previous n-gram
model managed 6 to 11%. After two typed letters, the correct word is among the first three 67 to 72%
of the time.

This repository holds the code to prepare data, train, evaluate and export the model. The weights
are released on Hugging Face at [unmukto/obadh-lm](https://huggingface.co/unmukto/obadh-lm).

## Contents

1. [Purpose](#1-purpose)
2. [Model](#2-model)
3. [Data](#3-data)
4. [Training](#4-training)
5. [Evaluation](#5-evaluation)
6. [On-device format](#6-on-device-format)
7. [Limitations](#7-limitations)
8. [Usage](#8-usage)
9. [References](#9-references)
10. [Licence](#10-licence)

## 1. Purpose

Obadh users type Bangla on a Latin keyboard: they spell a word as it sounds, and the engine turns it
into Bangla script. Romanized spelling is loose. `karon` may be meant as কারণ, and many users write
in casual or regional forms (করসেন for করছেন). The engine produces several candidates for every typed
word; something has to decide which one the user meant, and whether to replace what they wrote.

That decision depends on the sentence. A list of word frequencies ranks the candidates the same way
in every sentence; a model of the words before the cursor can rank them differently in each. The
same model, asked for the most likely next word, fills the suggestion bar.

The constraints come from where it runs. A keyboard extension on iOS lives under a tight memory
limit and must answer within a keystroke, with no network access. The model therefore has to be
small, quantized, readable in place from a memory-mapped file, and fast enough to score several
candidates per keystroke on a phone CPU.

## 2. Model

| | |
|---|---|
| Type | decoder-only transformer, word-level |
| Parameters | 20.9M (transformer 12.9M, word tables 8.0M) |
| Layers, width | 12 layers, d = 320 |
| Attention | 5 query heads, 1 key/value head (grouped-query attention), rotary positions |
| Feed-forward | SwiGLU, 864 hidden units |
| Normalization | RMSNorm, pre-norm, no biases |
| Context | 64 words |
| Vocabulary | 200,000 words, plus `<s>` (sentence start) and `<unk>` |
| Embedding | tied adaptive input and softmax, three frequency bands |

**Words, not subwords.** The keyboard asks two questions: how likely is this word here, and which
words come next. With a word vocabulary each is a single lookup in one output distribution; with
subwords both need several decoding steps per word. The cost is a large vocabulary and a fixed set
of known words (section 7).

**Adaptive, tied embeddings.** The vocabulary is sorted by frequency and cut into bands at 8,000 and
32,000 words. Band *i* has width 320 / 4<sup>*i*</sup>: 320 for the 8,000 most frequent words, 80 for the next
24,000, and 20 for the remaining 168,002. The same tables serve as input embeddings and output
softmax (Baevski and Auli, 2019). A full-width table would need 64M parameters; this one needs 8.0M,
which leaves room for depth. The head scores band 0 directly plus one logit per tail band, so a
rare word's probability is its band's probability times its probability within the band.

**Deep and thin.** At a fixed budget, more layers of a narrower model work better for small language
models (Liu et al., 2024). An A/B test on a reduced setup (50,000 words, 150M training tokens)
agreed: this design at 9M parameters scored 14.3% top-1 on the Dakshina next-word test, against
13.1% for an earlier 18M-parameter design with a full-width input embedding, learned positions and
LayerNorm.

## 3. Data

The model was trained on 39.0 million sentences (431 million tokens including sentence starts)
from four kinds of text.

| source | content | sentences kept | weight | licence |
|---|---|---:|---:|---|
| Literature | a private collection of Bangla fiction and non-fiction: 77,288 documents (3,537 multi-chapter books and 73,751 shorter works such as stories, poems and essays) | 25,745,945 | 1 | private |
| News | 408,471 Bangla news articles | 8,881,834 | 1 | not recorded |
| Encyclopedia | Bangla Wikipedia, 169,736 articles | 4,265,862 | 1 | CC BY-SA 4.0 |
| Conversation | BanglaTLit training split (Fahim et al., 2024), YouTube drama comments (Sazzed, 2020), Tatoeba | 81,098 | 5 | MIT; CC BY 4.0; CC BY 2.0 FR |

**Splits.** The literature collection was split by document into train, development and test
(75,448 / 927 / 913 documents), so no document contributes to both training and evaluation. The
book test sets in section 5 come from the 913 test documents.

**Conversational stream.** People type conversation, while most of the corpus is written prose. A
second stream of 3.3 million sentences (31.0 million tokens) holds the conversation sources (weight
5) and the dialogue sentences of the training literature. It is used only
during the last 20% of training (section 4).

**Decontamination.** Every training sentence that shares a 5-gram with any of the 13,948 benchmark
sentences, or equals one if it is shorter than five words, was removed: 46,746 sentences in total.
A later check found a weaker overlap that this rule misses (section 5.2).

**Normalization.** Text is NFC-normalized with zero-width joiners removed, and every character outside
the Bangla Unicode block acts as a word separator, so punctuation and Latin text drop out.
[docs/data.md](docs/data.md) specifies the format, the recipe file and the exact rules, so that the
same pipeline can be used with any corpus. The released model's text was produced by an earlier tool
with the same rules; it also rejected sentences containing the Assamese-only letters ৰ and ৱ.

**Vocabulary.** The 200,000 most frequent words of the training text. The share of test-set next
words outside the vocabulary is 6.4% (Dakshina), 4.5% (BanglaTLit), 3.2% (book dialogue) and 3.5%
(book prose). These are misses in every result below.

## 4. Training

| | |
|---|---|
| Tokens | 1.7 billion (about 3.9 passes over the main stream) |
| Batch | 256 windows of 64 words (16,384 tokens) |
| Optimizer | AdamW, β = (0.9, 0.98), weight decay 0.1, gradient clipping at 1.0 |
| Learning rate | 2 × 10<sup>-3</sup>, 1,000 warmup steps, then warmup-stable-decay: constant until 80%, linear to zero over the last 20% |
| Data mix | main stream only until the decay; from then on, 30% of each batch from the conversational stream |
| Precision | bfloat16 autocast, float32 weights |
| Hardware | one NVIDIA GH200, about 1.2 hours (103,759 steps), shared with a second training run |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/training-loss-dark.svg">
  <img alt="Training loss against tokens seen. It falls quickly to about 5.5, declines slowly to 5.40 by 1.36 billion tokens, then drops to 4.99 during the decay." src="figures/training-loss-light.svg">
</picture>

*Figure 1. Training loss, averaged over 500 steps. The shaded region is the learning-rate decay.*

With a warmup-stable-decay schedule (Hu et al., 2024) the loss stays nearly flat while the learning
rate is constant and falls during the decay. Part of the drop at 1.36 billion tokens comes from the
change in data mix rather than from learning: the conversational stream contains repeated short
sentences that are easier to predict. Held-out measures show the decay's effect: the checkpoint at
20% of training reached a held-out book perplexity of 325.3 and the final model 218.6, measured on
1.28 million tokens of the test documents.

## 5. Evaluation

### 5.1 Test sets

| test | source | rows |
|---|---|---:|
| Everyday sentences | Dakshina Bangla test sentences (Roark et al., 2020) | 54,536 |
| Casual chat | BanglaTLit test split (Fahim et al., 2024) | 23,042 |
| Book dialogue | dialogue lines from the 913 held-out literature documents | 18,631 |
| Book prose | narration from the same documents | 23,302 |

Every word position after the first in a sentence is one row: the model sees the preceding words of
the same sentence and predicts the next one. A row counts as correct when the gold word is ranked
first (top-1) or among the first three (top-3), the number of slots in the suggestion bar.

The baseline is the n-gram model Obadh shipped before this work: an interpolated modified Kneser-Ney
model of up to four words, 32.6 MB, built from the news, encyclopedia and conversation sources above
and 13 books.

### 5.2 Next word

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/next-word-dark.svg">
  <img alt="Bar chart of top-1 and top-3 next-word accuracy on four test sets for obadh-lm and the n-gram baseline. obadh-lm is higher on every test." src="figures/next-word-light.svg">
</picture>

*Figure 2. Next-word accuracy with no letters of the word typed.*

| test | obadh-lm top-1 | top-3 | n-gram top-1 | top-3 |
|---|---:|---:|---:|---:|
| Everyday sentences | 16.7 | 27.2 | 10.9 | 18.5 |
| Casual chat | 14.2 | 24.3 | 9.1 | 16.2 |
| Book dialogue | 15.4 | 25.5 | 5.9 | 10.0 |
| Book prose | 15.0 | 25.6 | 6.1 | 11.0 |

The largest gains are on book text, where the n-gram had seen little similar data. On casual chat
the gain is smaller but still about five points top-1.

*Overlap check.* The 5-gram rule does not catch a test sentence that begins a training sentence
with fewer than five shared words. In the casual chat test, 265 of 2,493 sentences begin a line of
the conversational training stream. Without them, top-1 is 14.0% for obadh-lm and 8.8% for the
n-gram; the comparison is unchanged.

*Combining with the n-gram.* Reciprocal-rank fusion of the two models' top-16 lists was worse than
obadh-lm alone at every weight tried (best: 15.3 / 25.5 on everyday sentences, against 16.7 / 27.2).
The n-gram's list adds the correct word to obadh-lm's top 16 in only 2 to 4% of rows, and otherwise
pushes better candidates down. Obadh uses obadh-lm alone for suggestions.

### 5.3 After typing letters

The suggestion bar updates as the user types. Restricting the model's ranking to words that begin
with the letters typed so far gives the accuracy the user sees mid-word. Letters here are Bangla code
points of the gold word, a proxy for the user's romanized keys; one Bangla letter is usually one or
two keys. The baseline ranks the same prefix-matching words by corpus frequency.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/typed-letters-dark.svg">
  <img alt="Line charts of top-3 accuracy against letters typed (0 to 3) for three test sets. obadh-lm rises from about 25% to 78-86%; the frequency baseline from about 3% to 64-73%." src="figures/typed-letters-light.svg">
</picture>

*Figure 3. Share of rows where the word is among the first three suggestions.*

| test | 0 letters | 1 | 2 | 3 | frequency baseline, 2 letters |
|---|---|---|---|---|---|
| Everyday sentences | 16.7 / 27.2 | 34.2 / 50.0 | 49.0 / 67.3 | 60.8 / 78.4 | 25.7 / 40.7 |
| Casual chat | 14.2 / 24.3 | 34.0 / 51.5 | 52.8 / 71.5 | 72.6 / 85.9 | 26.4 / 44.7 |
| Book dialogue | 15.4 / 25.5 | 33.1 / 49.9 | 51.3 / 69.9 | 66.9 / 82.6 | 31.4 / 48.8 |

*Top-1 / top-3, %.* The gap to the baseline is widest at one or two letters, where many words share
the prefix and context decides between them. By three letters the prefix alone narrows the choice,
and the baseline closes in.

### 5.4 Context length

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/context-length-dark.svg">
  <img alt="Top-1 accuracy with no letters typed against the number of preceding words. Everyday sentences rise from 5.8% to 22.6%, book dialogue from 6.6% to 23.1%, casual chat from 10.2% to 15.5%." src="figures/context-length-light.svg">
</picture>

*Figure 4. Top-1 accuracy by the number of words before the predicted word, no letters typed.*

Accuracy grows with context on every test, about fourfold on everyday sentences and book dialogue.
Casual chat starts higher after one word (10.2% against 5.8 and 6.6%) but levels off after four or
five words at about 15.5%. More than half of the casual chat rows have six or more preceding words,
so the plateau is not a lack of context; chat is harder to predict from context than the other text.

### 5.5 Correction ranking

In the Obadh engine (1.0.0) the model does not decide corrections by itself. A learned ranker orders
the candidates for each typed word, and obadh-lm gives it the context: each candidate's
log-probability after the words before it, its rank, its distance from the best candidate and from
the transliteration, and whether the model knows the word. The model also proposes likely words the
candidate generator did not produce. Whether a word is replaced automatically is each app's
decision; in engine 1.0 that decision reads the generator's order, not this ranking.

The ranking was measured once, with this release file, on the test part of the engine's
romanization benchmark, which nothing was trained, tuned or chosen on: 21,507 words of chat
messages (BanglaTLit) and 56,957 words of Wikipedia sentences (Dakshina), romanized by people. The
earlier words of each sentence are what an app commits with its default settings. Bar 2 is a
phone's suggestion bar, the transliteration and one alternative; bar 5 is a tablet's or a
computer's. A word counts when the intended word is on the bar. Slips re-type every letter as a tap
scattered 9 pt around its key, plus 0.4% stray taps.

| test | typing | bar 2, generator's order | bar 2, ranked | bar 5, generator's order | bar 5, ranked |
|---|---|---:|---:|---:|---:|
| chat | as written | 88.24% | 89.27% | 94.69% | 95.22% |
| chat | slips | 81.24% | 84.14% | 88.27% | 90.77% |
| Wikipedia | as written | 91.43% | 92.60% | 96.35% | 96.74% |
| Wikipedia | slips | 81.89% | 86.10% | 87.87% | 91.23% |

*Every gain is above zero at 95% confidence, from a bootstrap over sentences. The intervals are in
the engine's [model card](https://huggingface.co/unmukto/obadh_engine).*

With the transliteration competing like any other candidate, the ranker's first choice is the
intended word for 84.95% of chat words and 90.22% of Wikipedia words, against 47.81% and 42.90% for
the generator's first choice. With every earlier word correct instead of as committed, bar 2 rises
by about 0.2 points on both tests (89.50% and 92.78%), so a wrongly committed earlier word costs the
ranking little.

Two things were not measured: a ranker trained without obadh-lm's inputs, so the figures above are
the gain of the ranker with the model rather than the model's share of it; and automatic replacement
in the ranked order, which each app measures on a replay of its own typing path before it uses it.

### 5.6 Memorization

Part of the training text is private and under copyright, and the weights are public. Following
Carlini et al. (2023), we took 4,000 windows of running text from training documents and 4,000 from
held-out documents, gave the model the first 32 words, and let it continue for 32 words by always
choosing the most likely word.

| | training documents | held-out documents |
|---|---:|---:|
| continuation reproduced exactly | 0.0% | 0.0% |
| windows with 8 or more correct words in a row | 0.0% | 0.0% |
| continuation words correct | 3.65% | 3.54% |
| words before the first error, mean | 0.35 | 0.29 |

Common phrases complete in any text, so memorization would show as a gap between the two columns.
The gap is 0.1 percentage points of word accuracy, with no long reproduced spans. Within the
sensitivity of this test, the model does not reproduce its training text.

## 6. On-device format

The engine reads a single file, `.obnlm`, memory-mapped and used in place. It holds a header, a
tensor table, the vocabulary with a sorted index for binary search, and the weights. The format is
documented in [obadh_lm/export.py](obadh_lm/export.py).

| part | storage |
|---|---|
| transformer matrices | int8, one float32 scale per row |
| word tables, bands 0 and 1 | int8, one float32 scale per row |
| word table, band 2 (168,002 × 20) | float16 |
| band projections, cluster logits, norms | float32 |

The rarest band is kept at half precision. Its largest column reaches 1.25 in absolute value against
a median column maximum of 0.13, so a single int8 scale per row rounds the other columns too coarsely. With that band
in int8, 8.6% of contexts had a top-50 log-probability off by more than 1; in float16, none did.

| file | size | top-1 agreement with float | top-1 accuracy | worst top-50 log-probability error |
|---|---:|---:|---:|---:|
| float32 checkpoint | 83.6 MB | | 16.33% | |
| `.obnlm` | 31.1 MB | 97.7% | 16.37% | 0.30 |

*3,000 rows of the everyday sentences test.*

The Rust runtime ([obadh_engine](https://github.com/unmukto-org/obadh_engine), `neural` module) keeps a
key/value cache, so adding a word costs one transformer step. It scores candidate words without a
full softmax: the normalizer of each tail band is computed once per context, and each candidate
then costs one row of its band.

| device | open | add a word | score 5 candidates | top 3 next words |
|---|---:|---:|---:|---:|
| iPad Pro (M4), keyboard extension | 44.5 ms | 0.94 ms | 0.87 ms | 1.45 ms |
| MacBook Pro (M3 Max) | 13.0 ms | 1.08 ms | 0.25 ms | 2.22 ms |

*Single thread. The iPad numbers were measured with a checkpoint from 20% of training, which has the
same shape and file size as the release file and does the same work per word.* Inside the keyboard extension, memory grew by 5.5 MB when the
model opened and by a further 7.6 MB over the first twelve words, because pages of the mapped file
count toward the process footprint once they are read.

## 7. Limitations

- **Fixed vocabulary.** Words outside the 200,000 are `<unk>`. The model cannot suggest them and
  gives no evidence for or against them in autocorrect; Obadh falls back to its lexicon there. 3 to
  6% of test words are out of vocabulary.
- **Sentence-internal context.** Training windows cross sentence boundaries, but the evaluation and
  the keyboard condition on the current sentence only, and on at most 63 preceding words.
- **Register.** Most training text is written prose. Casual chat accuracy is the lowest of the four
  tests and gains least from longer context.
- **Typed-letter proxy.** Section 5.3 counts Bangla letters, not the romanized keys users press.
- **Standard spelling.** The model prefers standard written forms, which is the intended behaviour for
  autocorrect, and will rank dialect spellings lower even when they were meant.
- **Content.** The model predicts what is frequent in its data, including offensive words. Obadh
  filters suggestions before showing them; other users of the weights need their own filter.
- **Test sets.** The book tests come from the same collection as the training text (different
  documents). Section 5.2 describes the known overlap in the casual chat test.

## 8. Usage

Python 3.10 or later with PyTorch and NumPy.

```
python -m obadh_lm prepare recipe.json data/          # text, vocabulary, token files (docs/data.md)
python -m obadh_lm train data/main.u32 data/vocab.tsv model.pt --mix data/conversational.u32 --amp
python -m obadh_lm next model.pt test.tsv out.jsonl   # top-16 next words per row
python -m obadh_lm typed model.pt test.tsv            # section 5.3 and 5.4
python -m obadh_lm perplexity model.pt data/heldout.u32
python -m obadh_lm memorization model.pt train-docs.txt heldout-docs.txt
python -m obadh_lm export model.pt model.obnlm        # on-device file
python -m obadh_lm check model.pt model.obnlm test.tsv
```

`python tests/test_pipeline.py` runs every command on a toy corpus.

## 9. References

- Ainslie, J. et al. (2023). GQA: Training generalized multi-query transformer models from multi-head checkpoints. EMNLP.
- Baevski, A. and Auli, M. (2019). Adaptive input representations for neural language modeling. ICLR.
- Carlini, N. et al. (2023). Quantifying memorization across neural language models. ICLR.
- Fahim, M. et al. (2024). BanglaTLit: A benchmark dataset for back-transliteration of Romanized Bangla. Findings of EMNLP.
- Hu, S. et al. (2024). MiniCPM: Unveiling the potential of small language models with scalable training strategies.
- Liu, Z. et al. (2024). MobileLLM: Optimizing sub-billion parameter language models for on-device use cases. ICML.
- Roark, B. et al. (2020). Processing South Asian languages written in the Latin script: the Dakshina dataset. LREC.
- Sazzed, S. (2020). Cross-lingual sentiment classification in low-resource Bengali language. W-NUT.
- Shazeer, N. (2020). GLU variants improve transformer.
- Su, J. et al. (2021). RoFormer: Enhanced transformer with rotary position embedding.
- Zhang, B. and Sennrich, R. (2019). Root mean square layer normalization. NeurIPS.

## 10. Licence

The code and the model weights are released under the MIT licence ([LICENSE](LICENSE)). The licence
covers the weights only; it grants nothing over the texts the model was trained on.
