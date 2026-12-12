# kural-gpt

**A tiny GPT, built from scratch, that learns to write Thirukkural-style couplets.**

Thiruvalluvar wrote 1,330 kurals about 2,000 years ago, each exactly two lines of 4 + 3 words in
the *kural venba* meter. This repo builds a ~15M-parameter GPT from first principles, teaches it
Tamil on Wikipedia, fine-tunes it on the Kural, and then **grades its poetry with an automatic
meter exam**. No `from_pretrained`, no magic: every piece is small enough to read.

> "கற்க கசடறக் கற்பவை கற்றபின்
> நிற்க அதற்குத் தக." (Kural 391)
> *Learn thoroughly what should be learnt, then live by it.* Good advice for a model, too.

## What's inside

| # | Notebook | You'll learn | Time | Runtime |
|---|---|---|---|---|
| 01 | [Tokenizer](notebooks/01_tokenizer.ipynb) | Why GPT-2 turns Tamil into confetti; BPE from scratch; training an 8k Tamil tokenizer | 20 min | CPU |
| 02 | [GPT from scratch + pretraining](notebooks/02_pretrain.ipynb) | Self-attention by hand, the causal mask, a "can't cheat" test, pretraining on Tamil Wikipedia | 45 min | T4 GPU |
| 03 | [Fine-tune on the Kural](notebooks/03_finetune_kural.ipynb) | Fine-tuning vs training from scratch on 60 KB of data; overfitting you can see | 15 min | T4 GPU |
| 04 | [The meter exam](notebooks/04_eval_meter.ipynb) | Building an objective eval: 4+3 shape, venba feet (அசை), memorisation, attention heads that track the line break | 10 min | T4 GPU |
| 05 | [Step 2 preview: Agaram 2.5B + QLoRA](notebooks/05_step2_agaram_qlora.ipynb) | Tokenizer face-off with a real Tamil LLM; QLoRA scaffold for the next step | draft | T4 GPU |

Every notebook ends with a **✍️ Your turn** section. Those exercises are where most of the
learning happens.

```
kuralgpt/
  data.py       load the Kural + Tamil Wikipedia, chapter-level train/val split
  tokenizer.py  character-level BPE for Tamil (Hugging Face tokenizers)
  model.py      the whole GPT in ~150 lines (nanoGPT style)
  train.py      the training loop: AdamW, warmup + cosine, mixed precision, best-val checkpoint
  meter.py      the kural meter exam (Tamil syllable / asai parser + venba foot rules)
  sample.py     generate kurals for a chapter theme
```

## Running it

**On Colab** (free): open a notebook from the table above in Colab
(*File → Open notebook → GitHub*, tick "include private repos" while this repo is private).
The first cell clones the repo and, on Colab, stores data and checkpoints in your Google Drive
so later notebooks can pick them up.

While the repo is **private**, the clone step needs a token: create a fine-grained GitHub token
with read access to this repo, and add it in Colab under 🔑 *Secrets* as `GH_TOKEN`. Once the repo
is public, none of this is needed.

**Locally:**

```bash
pip install -r requirements.txt
jupyter lab notebooks/
python -m pytest tests            # unit tests (CPU, seconds)
./scripts/smoke_test.sh           # runs notebooks 01-04 on a tiny corpus (CPU, ~3 min)
```

The notebooks are generated from `scripts/build_notebooks.py`; edit that and re-run it, so
the diffs stay readable.

## The meter exam

A kural venba has rules you can check with code, so the eval doesn't rely on "looks cool":

1. **Shape:** two lines, 4 + 3 words.
2. **Venba feet:** each word is split into syllable units (நேர் / நிரை). Every foot except the
   last must have 2 units, or 3 ending in நேர். The last foot must be one unit, or two ending in
   "u" (the நாள் / மலர் / காசு / பிறப்பு rule).
3. **Memorisation:** does the output copy 4+ consecutive words from a real kural?
4. **Real words:** what share of generated words exist in Wikipedia + the Kural?

Calibration on the source text (from `tests/` and notebook 04):

| | 4+3 shape | venba feet OK |
|---|---|---|
| Real kurals (ceiling) | 98.1% | 89.3% |
| Random kural words arranged 4+3 | 100% | ~6% |

The shape check alone can't tell real poetry from word salad; the foot check can.

### Strict check (`venba_strict`), validated against KuralBench

The simple check above ignores the தளை linking rules between feet. Scored against the 2,632
yes/no items of [KuralBench](https://huggingface.co/datasets/Kural-Bench/kural-bench)
`venba_check` (real kurals vs. word-swapped fakes), it turned out to be a pushover:

| | accuracy | real kurals accepted | fakes accepted |
|---|---|---|---|
| simple (`venba_ok`) | 68.0% | 91.8% | 55.8% |
| strict (`venba_strict`: + வெண்டளை links + kutriyalukaram elision) | **99.1%** | 98.3% | **0.0%** |

On the training text (tk120404, raw) the strict check passes 93.8% of kurals (the yaappu
checker's base mode: 96.5%), and random kural words arranged 4+3 pass 0.1% (was ~7%).
Details in `results/meter_validation.json`. `venba_ok` is kept so earlier results stay comparable.

### Benchmark (December 2026, `scripts/benchmark.py`, CPU)

One couplet per KuralBench `compose` chapter theme (133), plus loss on 190 venba5k poems (venbas
that are not kurals, so no model here trained on them; bits per character, lower is better).

| | params | venba5k bits/char | strict meter | KuralBench compose |
|---|---|---|---|---|
| kural-gpt pretrained (Tamil Wikipedia only) | 13.9M | **3.06** | 0% | 0% |
| kural-gpt fine-tuned (run 3) | 13.9M | 3.59 | **8.3%** | **3.8%** |
| [Kural-LLM](https://huggingface.co/mogesh2004/Kural-LLM) (general Tamil GPT, MIT) | 91.6M | 3.97 | n/a | n/a |

Fine-tuned on 1,330 kurals: two lines 67%, 4+3 shape 27%, simple meter 23% (the 25% reported
above), strict meter 8%, exact copies 3%, reuses 4+ words from a real kural 15%. Fine-tuning costs
general verse modelling (3.06 → 3.59 bits/char). Most failures are shape, not feet: a third of
outputs aren't two lines. Full samples in `results/benchmark.json`.

### Constrained decoding (`KuralDecoder` in `kuralgpt/sample.py`)

Same model, no retraining. The decoder writes word by word, fixes the 4 + 3 layout, and
resamples any word that breaks a foot or a வெண்டளை link, repeats a word, or copies 3+
consecutive words of a real kural. `write_best` writes 4 and keeps the valid, non-copying
one the model finds most likely.

| | plain sampling | constrained | constrained, best of 4 |
|---|---|---|---|
| 4+3 shape | 27% | 100% | 100% |
| strict meter | 8% | 74% | 99% |
| KuralBench compose | 4% | 68% | 93% |
| copies 3+ consecutive words | 41% | 45% | 34% |
| second line lifted whole | 8% | 20% | 24% |
| seconds per kural (Mac CPU) | 0.1 | 0.5 | 2.1 |

**Read before quoting the 93%:** the decoder guarantees form, not meaning. Read by hand,
none of 10 passing samples was a fully coherent couplet. Most were metrical strings of
kural-flavoured phrases, and the 14M model still leans on memorised lines. (The best-of-4
row was measured before `write_best` began dropping copying candidates.) Meaning needs a
model that knows more Tamil: see step 2 (Agaram 2.5B + QLoRA), with this decoder on top.

### Step 2: Agaram 2.5B + QLoRA (Colab T4, December 2026)

[Agaram 2.5B](https://huggingface.co/murai-labs/agaram-2.5b-instruct) (Apache-2.0), QLoRA r16 on
all linear layers, 3 epochs on the same 1,260 training kurals (4 minutes on a T4). Validation
loss was best after epoch 1 (0.484, then 0.504, 0.523), so the epoch-1 adapter is the one kept.
Same 133 KuralBench themes, same scorers. Notebook: `05_step2_agaram_qlora`; numbers and every
sample in `results/agaram_step2.json`.

| | 14M fine-tuned | 14M constrained, best of 4 | Agaram zero-shot | Agaram + QLoRA | Agaram + QLoRA, constrained best of 4 |
|---|---|---|---|---|---|
| 4+3 shape | 27% | 100% | 0% | 92% | 100% |
| strict meter | 8% | 99% | 0% | 86% | 99% |
| **exact copy of a real kural** | 3% | n/a | 0% | **74%** | **41%** |
| copies 3+ consecutive words | 41% | 34% | 21% | 92% | 56% |
| KuralBench compose (needs originality) | 4% | 93% | 0% | 1% | 30% |
| minutes for 133 kurals | 0.2 (CPU) | 5 (CPU) | 7 | 5 | 77 (T4) |

**What this says:**

1. **Agaram already knows the Thirukkural by heart.** Zero-shot, asked for a new kural, it
   recites a real one (with a commentary). On venba5k it scores 0.47 bits/char against 3.06 for
   the 14M model: it has very likely seen those poems in pretraining, so that column is not a
   fair comparison and is left out above.
2. **QLoRA unlocks the recitation, not composition.** Plain sampling gives near-perfect meter
   because three quarters of the outputs are real kurals, word for word. The "held-out"
   chapters aren't held out for Agaram either: 57% of its samples there are exact copies of
   the very kurals we hid from fine-tuning.
3. **With the decoder pushing it off memorised lines, the new couplets read better.** 40 of
   133 pass KuralBench compose. By hand they are noticeably more fluent and more on-theme than
   the 14M model's, for example *கேள்வி*: "எண்பொருள வாகச் செவிசேர்த்து இனிதாக / கேட்கப் பெறுதல்
   இனிது". But many still recombine kural phrases, and at least one passing "original" is
   a line from another classical poem (Avvaiyar's "அற்ற குளத்தின் அறுநீர்ப் பறவைபோல்"), which a
   kural-only copy check cannot catch. Meaning still needs a Tamil reader's blind rating.

Bigger model, same lesson as the checkpoint story below: a 2.5B model's easiest path to
"perfect venba" is memory, so the eval has to punish copying from *all* Tamil verse, not just
the 1,330 kurals.

### Model results (Colab, December 2026)

100 kurals per model, sampled for 5 chapters the model never saw in fine-tuning:

| | two lines | 4+3 shape | venba feet OK | exact copy of a real kural | copies 4+ words |
|---|---|---|---|---|---|
| Pretrained on Wikipedia only | 13% | 0% | 0% | 0% | 0% |
| B: Kural only, from scratch | 80% | 19% | 8% | 0% | 2% |
| **A: pretrained + fine-tuned** | **69%** | **33%** | **25%** | **5%** | **15%** |

The 13.8M-parameter model was pretrained on 34.6M tokens of Tamil Wikipedia (val loss 3.905).
Pretraining clearly pays off: A beats B on every form metric.

### How we picked the checkpoint (the interesting part)

The same model, fine-tuned three times, only changing *which checkpoint we keep*:

| Model A, checkpoint chosen by | venba feet OK | exact copies | new **and** venba OK |
|---|---|---|---|
| lowest validation loss (step 100) | 4% | 0% | 4 / 100 |
| best meter score on training chapters | 83% | 79% | 9 / 100 |
| best meter score, copies score zero (step 300) | 25% | 5% | **21 / 100** |

1. **Val loss picked a model that hadn't learned the form.** On unseen chapters it bottoms
   out after ~100 steps, because it measures "guess the words of a new kural", which is
   about content, not shape.
2. **A plain meter score picked a model that had memorised Valluvar.** The easiest way to
   write perfect venba is to recite the 1,260 training kurals.
3. **"Metrical *and* new"** (any sample sharing 4+ consecutive words with a real kural
   scores zero) found the sweet spot at step 300, just before memorisation takes over.

Goodhart's law, in miniature: whatever you select on is what you get.

## Data and licences

- **Thirukkural text:** [tk120404/thirukkural](https://github.com/tk120404/thirukkural) (Apache-2.0).
  Only the Tamil couplets and chapter names are used. The original work is in the public domain.
- **Tamil Wikipedia:** [`wikimedia/wikipedia`](https://huggingface.co/datasets/wikimedia/wikipedia),
  config `20231101.ta`, **CC BY-SA 4.0**. Credit: Tamil Wikipedia contributors.
- Project Madurai is a lovely source of classical Tamil, but its reuse terms aren't clearly
  stated, so it's left out by default.
- Code in this repo: MIT.

## The learning ladder

This is **step 1** of a small ladder:

1. ✅ **Tiny GPT from scratch** (this repo): understand what's inside.
2. ✅ **QLoRA fine-tune of [Agaram 2.5B](https://huggingface.co/murai-labs/agaram-2.5b-instruct)**, a
   Tamil-English model trained from scratch by Murai Labs on ~50B tokens. Same data split, same
   meter exam, one comparison table (results above: it recites far more than it composes).
3. Go deeper: DPO or interpretability (notebook 04 already finds a head that watches the line break).

## Credits

- Andrej Karpathy's [nanoGPT](https://github.com/karpathy/nanoGPT) and *Neural Networks: Zero to Hero*,
  whose structure this model follows.
- Thiruvalluvar, for the dataset and the 2,000-year head start.
