# kural-gpt

**A tiny GPT, built from scratch, that learns to write Thirukkural-style couplets.**

Thiruvalluvar wrote 1,330 kurals about 2,000 years ago, each exactly two lines of 4 + 3 words in
the *kural venba* meter. This repo builds a ~15M-parameter GPT from first principles, teaches it
Tamil on Wikipedia, fine-tunes it on the Kural, and then **grades its poetry with an automatic
meter exam**. No `from_pretrained`, no magic: every piece is small enough to read.

> "கற்க கசடறக் கற்பவை கற்றபின்
> நிற்க அதற்குத் தக." (Kural 391)
> *Learn thoroughly what should be learnt, then live by it.* Good advice for a model, too.

**Try it in your browser:** [Kural GPT demo](https://huggingface.co/spaces/yasind24/kural-gpt-demo) ·
**Weights:** [yasind24/kural-gpt](https://huggingface.co/yasind24/kural-gpt) on Hugging Face

The demo shows a meaning in English and Tamil for every couplet that passes the meter check:
the source kural's meaning when a line is borrowed, or the closest real kural's when the couplet
is new. Demo source: [`space/`](space/).

## Watch Kural GPT in 18 seconds

Choose கல்வி (Learning), generate 24 attempts, and see how the checker scans
the seven metrical feet of a new couplet.

<a href="https://raw.githubusercontent.com/Yasind24/kural-gpt/main/assets/kural-gpt-demo.mp4"><img src="assets/kural-gpt-demo.gif" width="420" alt="Kural GPT generating a Tamil couplet on Learning and checking its metre, with Kural 395 shown for comparison"></a>

[Download the MP4](https://raw.githubusercontent.com/Yasind24/kural-gpt/main/assets/kural-gpt-demo.mp4) · [Try the live demo](https://huggingface.co/spaces/yasind24/kural-gpt-demo)

## Results at a glance

A learning project with honest numbers. It writes **metrically valid couplets; their meaning is
still weak**, and it does not rival Valluvar.

- **An LLM built end to end from scratch:** its own 8,192-token Tamil tokenizer (3 tokens per
  word, against GPT-2's 24), a 14M-parameter GPT pretrained on Tamil Wikipedia, then
  fine-tuned on the 1,330 kurals.
- **Reads unseen venbas better than a model 6.6× its size:** 3.06 vs 3.97 bits per character
  against [Kural-LLM](https://huggingface.co/mogesh2004/Kural-LLM) (91.6M).
- **Caught and fixed its own flawed evaluation:** the first meter checker passed 56% of
  word-swapped fakes; the strict one is 99.1% accurate on KuralBench `venba_check`.
- **Constrained decoding** took KuralBench compose from 4% to 93% with no retraining. That
  guarantees form, not meaning.
- **Found memorisation at 2.5B:** after QLoRA, [Agaram 2.5B](https://huggingface.co/murai-labs/agaram-2.5b)
  (Murai Labs, Apache-2.0) recited real kurals 74% of the time.
- **Measured meaning, not just meter:** an LLM judge (checked against real kurals and nonsense
  first) and a letter-level copy check over classical verse. Reranking raised KuralBench compose
  from 30% to 48%, but couplets that are both new and meaningful stayed at about 1 in 100.

**Known limits:** meaning is weak; outputs often borrow kural phrases; the copy check doesn't
cover Avvaiyar's Moothurai (no openly licensed copy), so a borrowed Avvaiyar line can slip
through, as one did in step 2.

## What's inside

| # | Notebook | You'll learn | Time | Runtime |
|---|---|---|---|---|
| 01 | [Tokenizer](notebooks/01_tokenizer.ipynb) | Why GPT-2 turns Tamil into confetti; BPE from scratch; training an 8k Tamil tokenizer | 20 min | CPU |
| 02 | [GPT from scratch + pretraining](notebooks/02_pretrain.ipynb) | Self-attention by hand, the causal mask, a "can't cheat" test, pretraining on Tamil Wikipedia | 45 min | T4 GPU |
| 03 | [Fine-tune on the Kural](notebooks/03_finetune_kural.ipynb) | Fine-tuning vs training from scratch on 60 KB of data; overfitting you can see | 15 min | T4 GPU |
| 04 | [The meter exam](notebooks/04_eval_meter.ipynb) | Building an objective eval: 4+3 shape, venba feet (அசை), memorisation, attention heads that track the line break | 10 min | T4 GPU |
| 05 | [Step 2 preview: Agaram 2.5B + QLoRA](notebooks/05_step2_agaram_qlora.ipynb) | Tokenizer face-off with a real Tamil LLM; QLoRA scaffold for the next step | draft | T4 GPU |
| 06 | [Step 3a: does it mean anything?](notebooks/06_meaning_rerank.ipynb) | An LLM judge for meaning (and testing the judge), a letter-level copy check over classical verse, best-of-N reranking | 3 h | T4 GPU + Colab Pro |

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
  judge.py      LLM judge for meaning (on-theme, grammar, sense, gloss)
  verse.py      letter-level copy check against classical Tamil verse
  rerank.py     best-of-N: filter copies, let the judge pick, evaluate
space/          the browser demo (Transformers.js, meter checker in JS, kural meanings)
```

The meter exam also runs in the browser: [`blood/`](blood/) is a port of `meter.py` to the Blood
language, compiled to WebAssembly and checked against the Python version.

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

### Step 3a: does it *mean* anything? (judge, wider copy check, best-of-16)

Notebook `06_meaning_rerank`, Colab T4, December 2026. Three additions, no retraining:

1. **A meaning judge** (`kuralgpt/judge.py`): an LLM scores each couplet 1-5 for on-theme,
   grammar and sense, writes a one-line gloss, and names a source if it recognises a line.
   Gemini 3.8 Flash picks, a *different* model (Gemini 3.1 Pro) grades, so the picker isn't
   marking its own homework. Sanity test first, and the grader passes it: real kurals 4.8,
   our 14M model's constrained couplets 2.3 (sense 1.25), random kural words 1.0.
2. **A wider copy check** (`kuralgpt/verse.py`): ~255k passages of classical verse (the Kural,
   nine Sentamizh Corpus texts, ~5,600 venba5k poems, mostly Naladiyar), matched on *letters*
   so sandhi spellings can't hide a lifted line. A line is "borrowed" when 60%+ of its letter
   3-grams sit in one reference line (0.8% of real kural lines trip it against the other
   texts, 0% of random lines). Avvaiyar's Moothurai has no openly licensed copy we could
   find, so that line is caught only by the judge's `source` field.
3. **Best-of-16**: 16 constrained couplets per theme (2,112 in all), drop any that copy or
   borrow, let the picker choose. Compared against "keep the likeliest" on the *same*
   candidates.

| | step 2 best-of-4 | likeliest of 4 | likeliest of 16, clean | judge's pick of 16 |
|---|---|---|---|---|
| KuralBench compose | 30% | 15% | 39% | **48%** |
| strict meter | 99% | 100% | 100% | 100% |
| copies 3+ consecutive kural words | 56% | 75% | 35% | 35% |
| has a (near-)verbatim kural line | **79%** | 91% | 69% | 69% |
| has a line of another classical poem | 4.5% | 0% | 3.8% | 4.5% |
| compose **and** no borrowed line | 17% | 9% | 27% | 27% |
| coherence, 1-5 (grader, 102 themes) | 3.87 | 4.46 | 3.74 | 3.49 |
| original (no copied/borrowed line, judge names no source) | 18% | 8% | 22% | 22% |
| **original and coherence ≥ 4** | **2 / 102** | 1 / 102 | 1 / 102 | 1 / 102 |

**What this says:**

1. **The 30% was flattering.** 79% of step 2's "best-of-4" couplets contain a kural line with a
   letter or two changed (மக்கட்பேறு அல்ல பிற → மக்கட்பே றல்ல பிற). KuralBench's whole-couplet
   similarity and our word n-gram check both missed them.
2. **Coherence and recital are the same thing here.** The most "coherent" row is the one that
   recites most (likeliest of 4: 4.46, 91% kural lines). Couplets that are genuinely new
   average 1.8-2.1: the grader usually can't gloss them.
3. **Reranking moves the benchmark, not the meaning.** The judge's pick lifts KuralBench
   compose from 30% to 48%, but coherent *and* original couplets stay at about 1 in 100.
   Only 2.2% of the 2,112 candidates were clean at all, and only 38 of 133 themes had even
   one. A judge can only choose among what the model writes; it can't add meaning that
   isn't there. Example of the best one: *வினைசெயல்வகை*: "கால மறிந்தாங் கிடமறிந்து
   செய்வினையின் / மூல மறிந்தான் முடிவு" (grader's gloss: "He who understands the time, place
   and root cause of an action will see it through"), still assembled from kural phrases.

Caveats: the grader's Colab quota ran out after 102 of 133 themes, so coherence rows cover
those 102 (form rows cover all 133). For speed the step-2 adapter was merged into a 16-bit
base model; that model recites even more than the 4-bit one (likeliest of 4: 15% compose vs
30%). KuralBench has two chapters named குறிப்பறிதல், which share candidates. Every candidate,
pick and score is in `results/rerank_step3.json`. A blind sheet for Tamil readers (20 themes x
{real kural, step 2, judge's pick}, shuffled) is in `results/human_rating/`; send only the
`.xlsx`, not the answer key.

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
- **Copy check only (downloaded at run time, never trained on or stored here):**
  [Sentamizh Corpus](https://github.com/indic-corpora/sentamizh-corpus) (Apache-2.0; its texts
  were extracted from Project Madurai) and [venba5k](https://huggingface.co/datasets/RajuKandasamy/venba5k)
  (GPL-3.0). The poems themselves are centuries old and in the public domain.
- Project Madurai is a lovely source of classical Tamil, but its reuse terms aren't clearly
  stated, so it's not used for training.
- Code in this repo: MIT.

## The learning ladder

Three steps, done in December 2026:

1. ✅ **Tiny GPT from scratch** (this repo): understand what's inside.
2. ✅ **QLoRA fine-tune of [Agaram 2.5B](https://huggingface.co/murai-labs/agaram-2.5b-instruct)**, a
   Tamil-English model trained from scratch by Murai Labs on ~50B tokens. Same data split, same
   meter exam, one comparison table (results above: it recites far more than it composes).
3. ✅ **Measure meaning** (notebook 06): a judge, a wider copy check and best-of-16 reranking.
   Reranking can't add meaning the model doesn't have.

Paused here. Next, if it resumes: blind ratings from Tamil readers (`scripts/rating_sheet.py`)
to check the judge, then training data that pairs each kural with its meaning, then DPO.

## Credits

- Andrej Karpathy's [nanoGPT](https://github.com/karpathy/nanoGPT) and *Neural Networks: Zero to Hero*,
  whose structure this model follows.
- Thiruvalluvar, for the dataset and the 2,000-year head start.
