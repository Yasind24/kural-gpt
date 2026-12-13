"""Generate the notebooks in notebooks/ from the cell lists below.

Editing a .ipynb by hand is painful in a diff, so the notebooks are written
here as plain Python. Run `python scripts/build_notebooks.py` after editing.
"""

import os
import textwrap

import nbformat as nbf

OUT = os.path.join(os.path.dirname(__file__), "..", "notebooks")
COLAB = "https://colab.research.google.com/github/Yasind24/kural-gpt/blob/main/notebooks/"


def md(s):
    return nbf.v4.new_markdown_cell(textwrap.dedent(s).strip())


def code(s):
    return nbf.v4.new_code_cell(textwrap.dedent(s).strip())


def badge(name):
    return f"[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)]({COLAB}{name})"


SETUP = code('''
    # --- Setup: works on Colab, Kaggle or your laptop -----------------------------
    import os, sys, subprocess
    REPO = "https://github.com/Yasind24/kural-gpt.git"
    if os.path.exists("../kuralgpt"):            # running from notebooks/ in a local clone
        os.chdir("..")
    elif not os.path.exists("kuralgpt"):         # fresh Colab/Kaggle machine: clone the repo
        url = REPO
        try:  # while the repo is private: add a GitHub token as a Colab secret called GH_TOKEN
            from google.colab import userdata
            url = REPO.replace("https://", f"https://{userdata.get('GH_TOKEN')}@")
        except Exception:
            pass
        if not os.path.exists("kural-gpt"):
            subprocess.run(["git", "clone", "-q", url], check=True)
        os.chdir("kural-gpt")
    sys.path.insert(0, os.getcwd())
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", "requirements.txt"], check=True)

    from kuralgpt.env import SMOKE, setup_storage
    setup_storage(use_drive=True)   # on Colab, keeps data/ and checkpoints/ in your Google Drive
    print("working in", os.getcwd(), "| smoke test mode" if SMOKE else "")
''')

# =============================================================================
nb1 = [
    md(f'''
    # 01 · Teaching a computer to *read* Tamil: the tokenizer
    {badge("01_tokenizer.ipynb")}

    Before a model can learn anything, text has to become numbers. That step, the
    **tokenizer**, quietly decides how hard the rest of the job will be.

    In this notebook you will:
    1. Meet the data: 1,330 kurals (tiny) and Tamil Wikipedia (big).
    2. See why English-trained tokenizers turn Tamil into confetti.
    3. Write byte-pair encoding (BPE) **from scratch** on the kurals and watch it learn Tamil syllables.
    4. Train a proper 8k-token BPE tokenizer and measure it.

    ⏱ about 20 minutes. No GPU needed (CPU runtime is fine).
    '''),
    SETUP,
    md('''
    ## 1. Meet Valluvar's dataset

    Each kural is two lines: four words, then three. 133 chapters (அதிகாரம்) × 10 kurals.
    '''),
    code('''
    from kuralgpt.data import load_kurals, format_kural
    kurals = load_kurals()
    print(len(kurals), "kurals in", len({k.chapter_no for k in kurals}), "chapters\\n")
    for k in kurals[390:393]:   # chapter 40: Learning
        print(f"#{k.number} · {k.chapter} ({k.chapter_en})\\n{k.text}\\n")
    total = sum(len(k.text.encode("utf-8")) for k in kurals)
    print(f"All of the Thirukkural is {total/1024:.0f} KB of UTF-8. A phone photo is bigger.")
    '''),
    code('''
    from collections import Counter
    shapes = Counter(f"{len(k.line1.split())}+{len(k.line2.split())}" for k in kurals)
    print(shapes.most_common())
    print(f"\\n{shapes['4+3']/len(kurals):.1%} of kurals are exactly 4+3 words in this edition.")
    '''),
    md('''
    So even the source text is not a perfect 4+3. That is spacing in the printed edition, not
    Valluvar slipping. **98.1% is our ceiling** for the simple shape check in notebook 04.
    Remember this number: a model that scores 100% is suspicious, not brilliant.

    ## 2. Why 60 KB is not enough

    Our model will have about 15 million parameters. The Kural is about 40k tokens. Asking 15M
    numbers to learn Tamil *and* poetry from 40k examples is like learning English from one
    greeting card. It will memorise the card.

    So we do what the big labs do, in miniature:
    - **Pretrain** on lots of general Tamil (Tamil Wikipedia) to learn the language.
    - **Fine-tune** on the Kural to learn the form.

    Tamil Wikipedia is licensed **CC BY-SA 4.0**. Credit "Tamil Wikipedia contributors" in your
    README and blog post. The download takes a few minutes; it's cached for later notebooks.
    '''),
    code('''
    from kuralgpt.data import load_tamil_wikipedia, load_smoke_corpus, read_documents
    if SMOKE:
        corpus_path = load_smoke_corpus()
    else:
        corpus_path = load_tamil_wikipedia("data/ta_wiki.txt", max_chars=150_000_000)
    docs = read_documents(corpus_path)
    print(f"{len(docs):,} documents, {sum(map(len, docs))/1e6:.1f}M characters")
    print(docs[min(5, len(docs)-1)][:400])
    '''),
    md('''
    ## 3. Characters, code points and bytes

    A Tamil "letter" you see is often **two Unicode code points**: a consonant plus a vowel sign.
    And every code point is **3 bytes** of UTF-8.
    '''),
    code('''
    import unicodedata
    word = "எழுத்தெல்லாம்"
    print(word, "=", len(word), "code points,", len(word.encode("utf-8")), "bytes\\n")
    for ch in word:
        print(f"  {ch!r:6} U+{ord(ch):04X}  {unicodedata.name(ch)}")
    '''),
    md('''
    ### How GPT-2 sees Tamil

    GPT-2's tokenizer was trained on English web text and works on **bytes**. Tamil bytes were
    rare in its training data, so they barely merged. Let's look.
    '''),
    code('''
    first = kurals[0].text
    try:
        import tiktoken
        enc = tiktoken.get_encoding("gpt2")
        ids = enc.encode(first)
        print(f"GPT-2: {len(ids)} tokens for {len(first.split())} words "
              f"= {len(ids)/len(first.split()):.1f} tokens per word")
        print([enc.decode_single_token_bytes(i) for i in ids[:12]], "...")
    except Exception as e:   # no internet for the GPT-2 vocab file
        print("tiktoken unavailable here:", type(e).__name__)
    print(f"\\nFor comparison: {len(first)} characters, {len(first.encode())} bytes")
    '''),
    md('''
    Each of those `b'\\xe0\\xae'` fragments is *a third of a letter*. The model would spend its
    capacity learning to spell. That's the "confetti" problem, and it's why serious Tamil models
    (like Agaram, which we meet in step 2) train their own tokenizers.

    ## 4. BPE from scratch

    Byte-pair encoding is surprisingly simple:
    1. Start with every character as its own token.
    2. Count every adjacent pair of tokens.
    3. Merge the most frequent pair into a new token. Repeat.

    Let's write it on the kurals. We work on characters (code points), not bytes.
    '''),
    code('''
    from collections import Counter

    def get_pair_counts(seqs):
        counts = Counter()
        for s in seqs:
            for a, b in zip(s, s[1:]):
                counts[(a, b)] += 1
        return counts

    def merge(seq, pair, new):
        out, i = [], 0
        while i < len(seq):
            if i < len(seq) - 1 and (seq[i], seq[i+1]) == pair:
                out.append(new); i += 2
            else:
                out.append(seq[i]); i += 1
        return out

    # one sequence per word, so merges never cross a space (same as the real tokenizer)
    words = [w for k in kurals for w in k.text.split()]
    seqs = [list(w) for w in words]
    print("start:", sum(map(len, seqs)), "tokens")
    for step in range(25):
        pair, n = get_pair_counts(seqs).most_common(1)[0]
        new = pair[0] + pair[1]
        seqs = [merge(s, pair, new) for s in seqs]
        print(f"merge {step+1:>2}: {pair[0]!r} + {pair[1]!r} -> {new!r:8} (seen {n} times)")
    print("after 25 merges:", sum(map(len, seqs)), "tokens")
    '''),
    md('''
    Look at the first merges: consonant + vowel sign (e.g. `க` + `்`), i.e. BPE rediscovered
    **Tamil letters** on its own, and then common endings. Nobody told it about Tamil grammar.

    ## 5. The real tokenizer

    Our hand-written version is slow (pure Python). The Hugging Face `tokenizers` library does the
    same algorithm in Rust. Design choices are explained in `kuralgpt/tokenizer.py`. We train on
    Wikipedia **plus** the kurals so poetic words get tokens too.
    '''),
    code('''
    from kuralgpt.tokenizer import train_tokenizer, tokenizer_fertility
    VOCAB_SIZE = 2048 if SMOKE else 8192
    kural_texts = [format_kural(k.chapter, k.text) for k in kurals]
    tok = train_tokenizer(docs + kural_texts * 3, vocab_size=VOCAB_SIZE)
    tok.save("data/tokenizer.json")
    print("vocab size:", tok.get_vocab_size())

    enc = tok.encode(kural_texts[0])
    print(len(enc.ids), "tokens:", enc.tokens)
    assert tok.decode(enc.ids, skip_special_tokens=False) == kural_texts[0], "round trip failed!"
    '''),
    code('''
    import random
    random.seed(0)
    sample_docs = random.sample(docs, min(500, len(docs)))
    plain_kurals = [k.text for k in kurals]
    print(f"{'':<14}{'kurals':>10}{'wikipedia':>12}   (tokens per word, lower is better)")
    print(f"{'characters':<14}{sum(map(len, plain_kurals))/sum(len(t.split()) for t in plain_kurals):>10.2f}"
          f"{sum(map(len, sample_docs))/sum(len(t.split()) for t in sample_docs):>12.2f}")
    print(f"{'ours (BPE)':<14}{tokenizer_fertility(tok, plain_kurals):>10.2f}{tokenizer_fertility(tok, sample_docs):>12.2f}")
    try:
        print(f"{'GPT-2':<14}{len(enc_gpt := tiktoken.get_encoding('gpt2').encode(' '.join(plain_kurals)))/sum(len(t.split()) for t in plain_kurals):>10.2f}")
    except Exception:
        pass
    '''),
    md('''
    Kurals cost more tokens per word than Wikipedia does. Classical Tamil glues words together
    (புணர்ச்சி, sandhi) into long compounds our tokenizer rarely saw. That is a nice line for
    your blog post.

    ## ✍️ Your turn

    1. Retrain with `VOCAB_SIZE` = 2048, 4096, 16384 and plot tokens-per-word. Where do the gains flatten?
    2. What does a bigger vocabulary *cost*? Hint: the embedding table is `vocab_size × n_embd`
       parameters, which for a 15M-parameter model is a big slice.
    3. Find the longest token in the vocabulary (`tok.get_vocab()`). Is it a real word?

    Next: **02 · building the GPT and pretraining it on Tamil Wikipedia.**
    '''),
]

# =============================================================================
nb2 = [
    md(f'''
    # 02 · A GPT from scratch, pretrained on Tamil
    {badge("02_pretrain.ipynb")}

    Now we build the model ourselves and teach it Tamil by having it predict the next token of
    Wikipedia, millions of times.

    In this notebook you will:
    1. Build self-attention by hand on a toy example and **see** the causal mask.
    2. Check the real model (`kuralgpt/model.py`) piece by piece, including a test that it can't cheat.
    3. Pretrain a ~15M-parameter GPT on Tamil Wikipedia.

    ⏱ about 45 minutes. **Needs a GPU**: in Colab, *Runtime → Change runtime type → T4 GPU*.
    Run notebook 01 first (it saves the tokenizer and corpus).
    '''),
    SETUP,
    code('''
    import math, numpy as np, torch
    from kuralgpt.data import read_documents
    from kuralgpt.tokenizer import load_tokenizer
    from kuralgpt.train import encode_to_array, pick_device

    device = pick_device()
    print("device:", device, "| GPU:", torch.cuda.get_device_name(0) if device == "cuda" else "none")
    tok = load_tokenizer("data/tokenizer.json")
    corpus = "data/smoke_corpus.txt" if SMOKE else "data/ta_wiki.txt"
    docs = read_documents(corpus)
    split = int(0.95 * len(docs))
    train_ids = encode_to_array(tok, docs[:split], "data/pretrain_train.bin")
    val_ids = encode_to_array(tok, docs[split:], "data/pretrain_val.bin")
    print(f"train {len(train_ids)/1e6:.1f}M tokens, val {len(val_ids)/1e6:.2f}M tokens")
    '''),
    md('''
    ## 1. Self-attention by hand

    Every token asks a **query** ("what am I looking for?"), offers a **key** ("what do I
    contain?") and a **value** ("what I'll pass on if you pick me"). Attention scores are
    query · key. Then the one rule that makes it a *language model*: **a token may only look
    at itself and the past.** That's the triangular mask.
    '''),
    code('''
    torch.manual_seed(0)
    T, C, D = 5, 8, 4                          # 5 tokens, 8-dim embeddings, one head of size 4
    x = torch.randn(T, C)
    Wq, Wk, Wv = (torch.randn(C, D) for _ in range(3))
    q, k, v = x @ Wq, x @ Wk, x @ Wv            # (T, D) each

    scores = q @ k.T / math.sqrt(D)             # (T, T): how much token i likes token j
    mask = torch.tril(torch.ones(T, T)).bool()  # lower triangle = the past
    scores = scores.masked_fill(~mask, float("-inf"))
    weights = scores.softmax(dim=-1)            # each row sums to 1
    out = weights @ v                           # each token: weighted average of past values

    np.set_printoptions(precision=2, suppress=True)
    print("attention weights (row = token, column = who it looks at):")
    print(weights.numpy())
    '''),
    md('''
    Row 0 can only look at itself (weight 1.00). Row 4 spreads its attention over all five.
    The zeros above the diagonal are the model being *unable* to read the future. Why divide by
    √D? Without it, dot products grow with D, softmax saturates and gradients vanish.

    ## 2. The real model

    `kuralgpt/model.py` does the same thing for 6 heads at once, inside 6 stacked blocks, with an
    MLP after each attention step and residual connections around both. Open it; it's ~150 lines.
    '''),
    code('''
    from kuralgpt.model import GPT, GPTConfig
    cfg = GPTConfig(vocab_size=tok.get_vocab_size(), block_size=256,
                    n_layer=2 if SMOKE else 6, n_head=6, n_embd=96 if SMOKE else 384, dropout=0.1)
    model = GPT(cfg).to(device)
    print(f"{model.num_params()/1e6:.1f}M parameters (embedding table: "
          f"{cfg.vocab_size*cfg.n_embd/1e6:.1f}M of them)")

    # Test 1: shapes
    x = torch.randint(0, cfg.vocab_size, (2, 16), device=device)
    logits, loss = model(x, x)
    print("logits shape:", tuple(logits.shape), "(batch, time, vocab)")

    # Test 2: loss at initialisation should be about ln(vocab): a uniform guess
    print(f"initial loss {loss.item():.2f} vs ln(vocab) = {math.log(cfg.vocab_size):.2f}")

    # Test 3: no cheating. Changing token 10 must not change predictions for tokens 0-9.
    model.eval()
    x2 = x.clone(); x2[:, 10] = (x2[:, 10] + 1) % cfg.vocab_size
    with torch.no_grad():
        a, _ = model(x); b, _ = model(x2)
    print("past unaffected by the future:", torch.allclose(a[:, :10], b[:, :10], atol=1e-5))
    print("future does change:            ", not torch.allclose(a[:, 10:], b[:, 10:], atol=1e-5))
    '''),
    md('''
    If the initial loss were much higher than ln(vocab), the model would be *confidently wrong*
    at birth: a sign of bad initialisation. Ours starts properly clueless. 🙂

    ## 3. Pretraining

    The loop in `kuralgpt/train.py` is ~40 lines: grab random 256-token windows, predict each
    next token, backprop, step. Learning rate warms up, then follows a cosine down.
    On a T4 the default 5,000 steps take about 15 to 25 minutes.
    '''),
    code('''
    from kuralgpt.train import TrainConfig, train
    tc = TrainConfig(batch_size=64, max_iters=40 if SMOKE else 5000, lr=1e-3, warmup_iters=10 if SMOKE else 200,
                     eval_interval=20 if SMOKE else 250, eval_iters=5 if SMOKE else 50,
                     out_path="checkpoints/pretrained.pt")
    print(f"each step sees {tc.batch_size * cfg.block_size:,} tokens; "
          f"total {tc.batch_size * cfg.block_size * tc.max_iters / 1e6:.0f}M tokens "
          f"(~{tc.batch_size * cfg.block_size * tc.max_iters / len(train_ids):.1f} passes over the data)")
    hist = train(model, train_ids, val_ids, tc, device=device)
    '''),
    code('''
    import matplotlib.pyplot as plt
    plt.figure(figsize=(7, 4))
    plt.plot(hist["iter"], hist["train"], label="train")
    plt.plot(hist["iter"], hist["val"], label="val")
    plt.axhline(math.log(cfg.vocab_size), ls=":", c="gray", label="random guessing")
    plt.xlabel("step"); plt.ylabel("cross-entropy loss"); plt.legend(); plt.title("Pretraining on Tamil Wikipedia")
    plt.show()
    print(f"final val loss {hist['val'][-1]:.2f} → perplexity {math.exp(hist['val'][-1]):.0f} "
          f"(the model is as unsure as picking between ~{math.exp(hist['val'][-1]):.0f} tokens)")
    '''),
    md('''
    ## 4. What has it learned?

    Let's give it the start of a sentence. Expect fluent-looking Tamil that confidently says
    nonsense, like a very sleepy encyclopaedia.
    '''),
    code('''
    from kuralgpt.sample import generate_text
    from kuralgpt.train import load_checkpoint
    best = load_checkpoint("checkpoints/pretrained.pt", device=device)
    for prompt in ["தமிழ்நாடு", "சென்னை ஒரு", "திருவள்ளுவர்"]:
        for t in generate_text(best, tok, prompt, max_new_tokens=60, n=2):
            print(prompt + t.replace("\\n", " "), "\\n")
    '''),
    md('''
    ## ✍️ Your turn

    1. **Scaling, in miniature.** Train with `n_layer=4, n_embd=256` and `n_layer=8, n_embd=512`
       for the same steps. Plot val loss against parameter count. You've just drawn a
       (very small) scaling law.
    2. Set `dropout=0.0`. Does the train/val gap change? Why barely, with this much data?
    3. Change `block_size` to 64. What happens to the loss, and to the generated text?

    Next: **03 · teaching it to write kurals.**
    '''),
]

# =============================================================================
nb3 = [
    md(f'''
    # 03 · Fine-tuning on the Thirukkural
    {badge("03_finetune_kural.ipynb")}

    Our model now speaks Wikipedia-Tamil. Time to teach it poetry: 1,260 kurals for training,
    70 held back.

    You will run **two** experiments, and the comparison is the point:
    - **A: pretrained → fine-tuned** (the model from notebook 02)
    - **B: from scratch, Kural only** (same architecture, no pretraining)

    ⏱ about 15 minutes on a T4.
    '''),
    SETUP,
    code('''
    import math, random, numpy as np, torch
    from kuralgpt.data import load_kurals, split_kurals, format_kural
    from kuralgpt.tokenizer import load_tokenizer
    from kuralgpt.train import encode_to_array, pick_device

    device = pick_device()
    tok = load_tokenizer("data/tokenizer.json")
    kurals = load_kurals()
    train_k, val_k = split_kurals(kurals, n_val_chapters=7)
    print(f"train {len(train_k)} kurals, val {len(val_k)} kurals")
    print("held-out chapters:", sorted({(k.chapter, k.chapter_en) for k in val_k}))
    print("\\nThe model sees each training example like this:\\n")
    print(format_kural(train_k[0].chapter, train_k[0].text))
    '''),
    md('''
    ### Why hold out whole chapters?

    If we held out random kurals, the model could do well on "friendship #7" by remembering
    friendship #1 to #6. Holding out whole chapters asks a harder question: *did you learn the
    form, or the verses?*

    ### Packing the data
    We shuffle the kurals, glue them into one long stream (separated by `<|endoftext|>`), and
    repeat with a fresh shuffle each time, so the model sees each kural next to different
    neighbours.
    '''),
    code('''
    def build_stream(ks, repeats, seed):
        rng = random.Random(seed)
        texts = []
        for _ in range(repeats):
            order = ks[:]; rng.shuffle(order)
            texts += [format_kural(k.chapter, k.text) for k in order]
        return encode_to_array(tok, texts)

    train_ids = build_stream(train_k, repeats=20, seed=1)
    val_ids = build_stream(val_k, repeats=20, seed=2)
    per_kural = len(encode_to_array(tok, [format_kural(k.chapter, k.text) for k in train_k])) / len(train_k)
    print(f"~{per_kural:.0f} tokens per kural; one epoch is only "
          f"{per_kural*len(train_k)/1e3:.0f}k tokens. Pretraining saw ~1000x more.")
    '''),
    md('''
    ## Experiment A: pretrained → fine-tuned

    Fine-tuning uses a **smaller learning rate** (we want to adjust, not erase, what it knows)
    and more dropout (the dataset is tiny, so overfitting is the main danger).

    **Which checkpoint do we keep?** The obvious answer is "lowest validation loss", i.e. early
    stopping. Our first full run did exactly that, and it backfired: val loss on unseen chapters
    bottomed out at step ~100, *before* the model had learned the 2-line, 4+3 shape, and the
    saved model scored 4% on the venba check in notebook 04. Val loss measures "can you guess
    the words of a kural you've never seen", which is mostly about content. We care about
    *form*. So every 50 steps we sample a few kurals for **training** chapters and grade them
    with the meter checker, and keep the checkpoint with the best meter score. (The held-out
    chapters stay untouched for the final exam in notebook 04.)

    **Second lesson: reward novelty, too.** Our next run scored 83% on the venba check, but
    79% of its couplets were word-for-word copies of training kurals. The easiest way to
    write perfect venba is to recite Valluvar. So a sample that shares 4+ consecutive words
    with any real kural now scores zero: we are selecting for *new* couplets in the right form.
    '''),
    code('''
    from kuralgpt.train import TrainConfig, train, load_checkpoint
    from kuralgpt.sample import meter_score_fn
    ITERS = 30 if SMOKE else 1500
    ft_cfg = dict(batch_size=32, max_iters=ITERS, warmup_iters=5 if SMOKE else 50,
                  eval_interval=10 if SMOKE else 50, eval_iters=5 if SMOKE else 20)
    # meter score on 4 *training* chapters x 8 samples: 0.2 two lines + 0.3 4+3 + 0.5 venba OK,
    # and 0 for any sample that copies 4+ consecutive words from a real kural
    score_chapters = sorted({k.chapter for k in train_k})[:4]
    meter = meter_score_fn(tok, score_chapters, real_texts=[k.text for k in kurals], n=2 if SMOKE else 8)

    model_a = load_checkpoint("checkpoints/pretrained.pt", device=device, dropout=0.2)
    hist_a = train(model_a, train_ids, val_ids,
                   TrainConfig(lr=3e-4, min_lr=3e-5, out_path="checkpoints/kural_finetuned.pt", **ft_cfg),
                   device=device, score_fn=meter)
    '''),
    md('''
    ## Experiment B: from scratch, Kural only

    Same architecture, random weights, a higher learning rate (it has nothing to protect).
    '''),
    code('''
    from kuralgpt.model import GPT
    model_b = GPT(model_a.cfg).to(device)
    hist_b = train(model_b, train_ids, val_ids,
                   TrainConfig(lr=1e-3, min_lr=1e-4, out_path="checkpoints/kural_scratch.pt", **ft_cfg),
                   device=device, score_fn=meter)
    '''),
    code('''
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for a, h, title in [(ax[0], hist_a, "A: pretrained → fine-tuned"), (ax[1], hist_b, "B: Kural only, from scratch")]:
        a.plot(h["iter"], h["train"], label="train"); a.plot(h["iter"], h["val"], label="val (unseen chapters)")
        a2 = a.twinx(); a2.plot(h["iter"], h["score"], "g--", label="meter score"); a2.set_ylim(0, 1)
        a.set_title(title); a.set_xlabel("step"); a.legend(loc="upper left"); a2.legend(loc="upper right")
    ax[0].set_ylabel("loss"); plt.show()
    for name, h in [("A", hist_a), ("B", hist_b)]:
        i = max(range(len(h["score"])), key=h["score"].__getitem__)
        print(f"{name}: best val loss {min(h['val']):.2f} at step {h['iter'][h['val'].index(min(h['val']))]}, "
              f"best meter score {h['score'][i]:.2f} at step {h['iter'][i]} (the one we keep)")
    '''),
    md('''
    **What to look for:** in B, train loss dives towards zero while val loss turns around and
    climbs. That's memorisation: it learned *these* 1,260 kurals, not kurals in general.
    A should reach a lower val loss, because it already knows Tamil words and only has to learn
    the form. That gap is the whole argument for pretraining, on your own laptop-sized model.

    ## Let it write

    First on the held-out chapters (it never saw a single kural from these), then on some
    chapters Valluvar didn't get round to writing.
    '''),
    code('''
    from kuralgpt.sample import write_kurals
    best_a = load_checkpoint("checkpoints/kural_finetuned.pt", device=device)
    for ch, en in sorted({(k.chapter, k.chapter_en) for k in val_k})[:3]:
        print(f"=== {ch} ({en}) ===")
        for t in write_kurals(best_a, tok, ch, n=3, temperature=0.8):
            print(t, "\\n")
    '''),
    code('''
    modern = {
        "கைபேசி": "the mobile phone",
        "போக்குவரத்து நெரிசல்": "traffic jams",
        "இணையம்": "the internet",
        "காபி": "coffee (a matter of great virtue in Chennai)",
    }
    for ch, en in modern.items():
        print(f"=== {ch} · {en} ===")
        for t in write_kurals(best_a, tok, ch, n=2, temperature=0.9):
            print(t, "\\n")
    '''),
    md('''
    Be honest in the blog post: a 15M-parameter model has only a vague idea what கைபேசி means,
    so the "theme" mostly nudges word choice. The *form* is what it has really learned. Step 2
    (fine-tuning the 2.5B-parameter Agaram) is where meaning shows up.

    ## ✍️ Your turn

    1. Sample at temperature 0.3, 0.8 and 1.3. When does it start copying Valluvar word for word?
       When does it stop being Tamil?
    2. Fine-tune A for 3× more steps. Where does val loss bottom out?
    3. Ask a Tamil-speaking friend or family member to rate 10 kurals from A and 10 from B,
       blind. Human evals are still the gold standard, and a great anecdote for the post.

    Next: **04 · the meter exam.**
    '''),
]

# =============================================================================
nb4 = [
    md(f'''
    # 04 · The meter exam: did it learn the venba?
    {badge("04_eval_meter.ipynb")}

    "Looks cool" is not an evaluation. A kural has a strict, checkable form, so we can score
    every generated couplet automatically.

    | level | check | what it tests |
    |---|---|---|
    | 1 | two lines, **4 + 3 words** | the visible shape |
    | 2 | every foot (சீர்) has a legal number of **asai** (அசை) | the actual venba rhythm |
    | 3 | copied 4+ consecutive words from a real kural? | memorisation |
    | 4 | generated words found in Wikipedia/Kural vocabulary | real words vs invented ones |

    ⏱ about 10 minutes.
    '''),
    SETUP,
    md('''
    ## The prosody checker

    `kuralgpt/meter.py` splits each word into short (S), long (L) and consonant-only (C)
    letters, groups them into **நேர்** (N) and **நிரை** (R) units, then checks the venba foot
    rules. Here it is on the first kural:
    '''),
    code('''
    from kuralgpt.data import load_kurals, split_kurals
    from kuralgpt.meter import letters, asai, check, score, format_report
    kurals = load_kurals()
    for w in kurals[0].text.split():
        print(f"{w:<16} letters {''.join(letters(w)):<8} asai {'-'.join(asai(w))}")
    print(check(kurals[0].text))
    '''),
    md('''
    ## Calibrate the exam first

    An eval is only useful if it separates good from bad. So before grading our models, grade:
    - the **real kurals** (should score high, the ceiling)
    - **random kural words** arranged 4 + 3 (perfect shape, no rhythm: should fail level 2)
    '''),
    code('''
    import random
    real = [k.text for k in kurals]
    rng = random.Random(0)
    vocab_words = [w for t in real for w in t.split()]
    shuffled = [" ".join(rng.sample(vocab_words, 4)) + "\\n" + " ".join(rng.sample(vocab_words, 3)) for _ in range(500)]
    print(format_report("real kurals (ceiling)", score(real)))
    print(format_report("random words, 4+3", score(shuffled)))
    '''),
    md('''
    The shape check alone can't tell them apart (random words score 100%!), but `venba_ok`
    can: roughly 89% vs 6%. Our checker is simplified (it ignores the linking rules between
    feet, தளை), which is why real kurals don't hit 100%.

    ## Grade the models

    Each model writes 100 kurals (20 for each held-out chapter). We also grade the
    *pretrained-only* model: given just a chapter header, does Wikipedia-Tamil accidentally
    produce poetry? (Spoiler: no.)
    '''),
    code('''
    import os, json, torch
    from kuralgpt.tokenizer import load_tokenizer
    from kuralgpt.train import load_checkpoint, pick_device
    from kuralgpt.sample import write_kurals
    from kuralgpt.data import read_documents

    device = pick_device()
    tok = load_tokenizer("data/tokenizer.json")
    train_k, val_k = split_kurals(kurals)
    val_chapters = sorted({k.chapter for k in val_k})[:5]
    N = 4 if SMOKE else 20

    corpus = "data/smoke_corpus.txt" if SMOKE else "data/ta_wiki.txt"
    known = {w for d in read_documents(corpus)[:20000] for w in d.replace("<|endoftext|>", " ").split()}
    known |= {w.strip(".,;:!?") for k in train_k for w in k.text.split()}

    models = {
        "pretrained only": "checkpoints/pretrained.pt",
        "B: Kural only, from scratch": "checkpoints/kural_scratch.pt",
        "A: pretrained + fine-tuned": "checkpoints/kural_finetuned.pt",
    }
    samples, reports = {}, {}
    reports["real kurals (ceiling)"] = score(real, real_texts=real, known_words=known)
    reports["random words 4+3"] = score(shuffled, real_texts=real, known_words=known)
    for name, path in models.items():
        m = load_checkpoint(path, device=device)
        torch.manual_seed(0)
        samples[name] = [t for ch in val_chapters for t in write_kurals(m, tok, ch, n=N, temperature=0.8, max_new_tokens=50)]
        reports[name] = score(samples[name], real_texts=real, known_words=known)
    for name, rep in reports.items():
        print(format_report(name, rep))
    '''),
    code('''
    import matplotlib.pyplot as plt, numpy as np
    metrics = ["shape_4_3", "venba_ok", "copied_4plus_words", "known_words"]
    names = list(reports)
    xs = np.arange(len(metrics)); w = 0.8 / len(names)
    plt.figure(figsize=(11, 4))
    for i, n in enumerate(names):
        plt.bar(xs + i*w, [reports[n].get(m, 0)*100 for m in metrics], w, label=n)
    plt.xticks(xs + w*(len(names)-1)/2, ["4+3 shape", "venba feet", "copied ≥4 words", "real words"])
    plt.ylabel("% of couplets / words"); plt.legend(fontsize=8); plt.title("The Kural meter exam")
    plt.show()
    '''),
    md('''
    **How to read it.** You want high *shape* and *venba*, high *real words*, but **low
    copying**. A model that scores like the real kurals on everything, including copying,
    has just memorised Valluvar. Valluvar's lawyers have been notified. 🧑‍⚖️

    ## Caught copying?
    '''),
    code('''
    from kuralgpt.meter import build_ngrams, longest_shared_run
    grams = build_ngrams(real)
    name = "A: pretrained + fine-tuned"
    runs = [(longest_shared_run(t.split(), grams), t) for t in samples[name]]
    for run, t in sorted(runs, reverse=True)[:3]:
        print(f"shares {run} consecutive words with a real kural:\\n{t}\\n")
    print("Most original-looking ones that still pass the venba check:")
    for t in [t for r, t in sorted(runs) if check(t).venba_ok][:3]:
        print(t, "\\n")
    '''),
    md('''
    ## Peeking inside: does any head "know" about the line break?

    The 4 + 3 shape means line 2 must start after exactly four words. To get the count right,
    a head might track where the `\\n` is. Let's look at how strongly tokens in line 2 attend
    to the newline token, for every head.
    '''),
    code('''
    from kuralgpt.data import format_kural
    m = load_checkpoint("checkpoints/kural_finetuned.pt", device=device)
    m.eval(); m.set_save_attention(True)
    k = val_k[0]
    ids = tok.encode(format_kural(k.chapter, k.text)).ids
    with torch.no_grad():
        m(torch.tensor([ids], device=device))
    maps = m.attention_maps()                   # n_layer × (1, H, T, T)
    nl = [i for i, t in enumerate(ids) if tok.id_to_token(t) == "\\n"]
    header_nl, line_nl = nl[0], nl[1]
    line2 = list(range(line_nl + 1, len(ids) - 1))
    grid = np.array([[maps[l][0, h][line2, line_nl].mean().item() for h in range(maps[l].shape[1])]
                     for l in range(len(maps))])
    plt.imshow(grid, cmap="viridis"); plt.colorbar(label="avg attention to the line break")
    plt.xlabel("head"); plt.ylabel("layer"); plt.title("Line-2 tokens → the '\\\\n' between lines"); plt.show()
    l, h = np.unravel_index(grid.argmax(), grid.shape)
    print(f"layer {l}, head {h} puts {grid[l, h]:.0%} of line 2's attention on the line break "
          f"(uniform would be about {1/np.mean([i+1 for i in line2]):.0%}).")
    m.set_save_attention(False)
    '''),
    md('''
    A head that stares at the line break far more than chance is a candidate "where am I in the
    couplet?" head. To *prove* it, you'd intervene: zero that head out and re-run the meter
    exam. That's step 3 of your ladder (interpretability) in miniature.

    ## Save the results for the README and blog
    '''),
    code('''
    os.makedirs("results", exist_ok=True)
    with open("results/meter_eval.json", "w", encoding="utf-8") as f:
        json.dump({"reports": reports, "samples": samples}, f, ensure_ascii=False, indent=1, default=str)
    print("saved results/meter_eval.json")
    '''),
    md('''
    ## ✍️ Your turn

    1. Plot `venba_ok` and `copied_4plus_words` against temperature (0.3 → 1.3). Find the sweet spot.
    2. Add the **தளை** (linking) rule to `meter.py`: in a venba, a foot ending in ner must be
       followed by one starting with nirai, and so on. Does it widen the gap between real
       kurals and the models?
    3. Zero out the "line-break head" you found (multiply its output by 0 in
       `CausalSelfAttention.forward`) and rerun the exam. Does `shape_4_3` drop?

    Next: **05 · step 2 preview: fine-tuning Agaram 2.5B and putting both models through the same exam.**
    '''),
]

# =============================================================================
nb5 = [
    md(f"""
    # 05 · Step 2: QLoRA on Agaram 2.5B, same exam
    {badge("05_step2_agaram_qlora.ipynb")}

    Our 14M model can be *forced* into perfect meter by `KuralDecoder` (KuralBench compose
    4% → 93%), but what it says is mostly kural-flavoured nonsense. It simply doesn't know
    enough Tamil. Step 2 asks: **does a real Tamil LLM, fine-tuned on the same 1,330 kurals,
    write couplets that mean something, with the decoder keeping the meter honest?**

    [Agaram 2.5B](https://huggingface.co/murai-labs/agaram-2.5b) is a Tamil-English model
    trained from scratch by Murai Labs on ~50B tokens. Licence: **Apache-2.0** (base and
    instruct model cards, checked 2026-12-12).

    What this notebook does (T4 is enough; ~45 min on a T4, ~15 on an L4/A100):
    1. Tokenizer face-off.
    2. Zero-shot baseline: Agaram *instruct*, asked for a kural on each KuralBench theme.
    3. QLoRA: Agaram *base* in 4-bit + LoRA adapters, trained on the kurals of 126 chapters.
    4. The same benchmark as `scripts/benchmark.py`: KuralBench compose on 133 themes (plain
       sampling and constrained decoding), the 7 held-out chapters, and venba5k bits/char.
    5. Save the adapter and results to Drive.
    """),
    SETUP,
    code("""
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers>=5.5", "peft>=0.17",
                    "bitsandbytes>=0.46", "accelerate>=1.10", "huggingface_hub"], check=True)
    import torch
    print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NO GPU: switch the runtime to a GPU")
    """),
    md("""
    ## 1. Tokenizer face-off

    Agaram uses a 64k-token byte-level BPE. Ours is 8k, character-level. Same text, who's thriftier?
    """),
    code("""
    BASE, INSTRUCT = "murai-labs/agaram-2.5b", "murai-labs/agaram-2.5b-instruct"
    from transformers import AutoTokenizer
    from kuralgpt.data import load_kurals
    from kuralgpt.tokenizer import load_tokenizer, tokenizer_fertility, fertility
    kurals = load_kurals()
    texts = [k.text for k in kurals]
    tok = AutoTokenizer.from_pretrained(BASE)
    print(f"Agaram (vocab {len(tok):>6,}): "
          f"{fertility([len(tok(t, add_special_tokens=False).input_ids) for t in texts], texts):.2f} tokens/word")
    if os.path.exists("data/tokenizer.json"):
        ours = load_tokenizer("data/tokenizer.json")
        print(f"ours   (vocab {ours.get_vocab_size():>6,}): {tokenizer_fertility(ours, texts):.2f} tokens/word")
    print("eos:", tok.eos_token, tok.eos_token_id, "| newline ids:", tok.encode("\\n", add_special_tokens=False))
    """),
    md("""
    ## 2. Benchmark helpers

    `scripts/benchmark.py` runs the exact exam we used for the 14M model. Each model is wrapped
    so it can (a) write a kural for a theme and (b) give its loss on unseen venbas.
    """),
    code("""
    import json, time, gc
    sys.path.insert(0, "scripts")
    import benchmark as B
    from kuralgpt import meter
    from kuralgpt.data import EOT, format_kural, split_kurals
    from kuralgpt.hf_decode import HFKuralDecoder
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    THEMES = B.themes()                 # the 133 KuralBench compose themes
    REAL = B.real_kurals()
    train_k, val_k = split_kurals(kurals)
    VAL_CHAPTERS = sorted({k.chapter for k in val_k})
    print(len(THEMES), "themes | held-out chapters:", VAL_CHAPTERS)

    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
    os.makedirs("results", exist_ok=True)
    ALL = {}

    def show(res):
        for name, r in res["models"].items():
            kb, mt = r.get("kuralbench_compose", {}), r.get("meter", {})
            print(f"{name:<40} bits/char {r['venba5k_bits_per_char']:.3f}  "
                  + (f"4+3 {mt['shape_4_3']:.0%}  strict {mt['venba_strict']:.0%}  "
                     f"KB compose {kb['compose_score']:.0%}  copies3+ {mt['copied_3plus_words']:.0%}" if kb else ""))
    """),
    md("""
    ## 3. Zero-shot baseline: just ask Agaram instruct

    Same prompt KuralBench gives any chat model. If prompting alone writes good kurals,
    that's a finding too.
    """),
    code("""
    inst = AutoModelForCausalLM.from_pretrained(INSTRUCT, quantization_config=bnb, device_map="auto").eval()
    itok = AutoTokenizer.from_pretrained(INSTRUCT)
    SYS = "Reply with the two lines of the kural only, one per row, in Tamil script, with no translation, transliteration or commentary."

    @torch.no_grad()
    def zero_shot(theme, seed):
        msg = [{"role": "user", "content": SYS + "\\n\\nWrite a new kural venba (two lines, 4 + 3 seers) on this theme: " + theme}]
        ids = itok.apply_chat_template(msg, add_generation_prompt=True, return_tensors="pt", return_dict=True)["input_ids"].to(inst.device)
        out = inst.generate(ids, max_new_tokens=60, do_sample=False, eos_token_id=2)
        return itok.decode(out[0, ids.shape[1]:], skip_special_tokens=True).strip()

    print(zero_shot("கல்வி", 0))
    t0 = time.time()
    res = B.run([B.LoadedHF(inst, itok, "Agaram instruct, zero-shot", zero_shot)], n_poems=500)
    ALL.update(res["models"]); show(res); print(f"{time.time()-t0:.0f}s")
    del inst; gc.collect(); torch.cuda.empty_cache()
    """),
    md("""
    ## 4. QLoRA fine-tune on the kurals

    Load the **base** model in 4-bit (≈2 GB), freeze it, and train LoRA adapters on every
    linear layer. Same text format as our model, `<|endoftext|>அதிகாரம்: …\\n<line 1>\\n<line 2><|endoftext|>`,
    and the same chapter-level split, so the 7 held-out chapters are never seen.
    """),
    code("""
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import DataCollatorForLanguageModeling, Trainer, TrainingArguments
    from datasets import Dataset

    base = AutoModelForCausalLM.from_pretrained(BASE, quantization_config=bnb, device_map="auto")
    base = prepare_model_for_kbit_training(base)
    model = get_peft_model(base, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05,
                                            task_type="CAUSAL_LM", target_modules="all-linear"))
    model.print_trainable_parameters()
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    def to_ds(ks):
        rows = [EOT + format_kural(k.chapter, k.text) for k in ks]       # EOT == Agaram's eos string
        return Dataset.from_dict({"text": rows}).map(
            lambda b: tok(b["text"], add_special_tokens=False, truncation=True, max_length=128),
            batched=True, remove_columns=["text"])

    train_ds, val_ds = to_ds(train_k), to_ds(val_k)
    args = TrainingArguments(output_dir="checkpoints/agaram-lora-run", num_train_epochs=3,
                             per_device_train_batch_size=16, gradient_accumulation_steps=1,
                             learning_rate=2e-4, lr_scheduler_type="cosine", warmup_steps=10,
                             logging_steps=10, eval_strategy="epoch", save_strategy="epoch",
                             load_best_model_at_end=True, metric_for_best_model="eval_loss",
                             save_total_limit=1, fp16=True, report_to=[], gradient_checkpointing=True)
    trainer = Trainer(model=model, args=args, train_dataset=train_ds, eval_dataset=val_ds,
                      data_collator=DataCollatorForLanguageModeling(tok, mlm=False))
    t0 = time.time(); trainer.train(); print(f"trained in {(time.time()-t0)/60:.1f} min")
    print(trainer.evaluate())
    model.save_pretrained("checkpoints/agaram-kural-lora"); tok.save_pretrained("checkpoints/agaram-kural-lora")
    model.eval()
    """),
    md("""
    ## 5. The exam: plain sampling vs constrained decoding

    Plain sampling is the honest measure of what the model learned. Constrained decoding
    (`HFKuralDecoder`, the same rules as `KuralDecoder`) shows what it can do with the meter
    enforced. The question that matters: **do the valid couplets now mean something?**
    """),
    code("""
    @torch.no_grad()
    def plain(theme, seed):
        torch.manual_seed(seed)
        ids = tok(EOT + format_kural(theme), return_tensors="pt", add_special_tokens=False).input_ids.to(model.device)
        out = model.generate(ids, do_sample=True, temperature=0.8, top_k=50, max_new_tokens=60,
                             eos_token_id=tok.eos_token_id, pad_token_id=tok.eos_token_id)
        return tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True).strip()

    dec = HFKuralDecoder(model, tok, real_texts=REAL)
    def constrained(theme, seed):
        return dec.write_best(theme, n=4, seed=seed, tries=24)

    print("plain:      ", plain("கல்வி", 0))
    print("constrained:", constrained("கல்வி", 0))
    t0 = time.time()
    res = B.run([B.LoadedHF(model, tok, "Agaram + QLoRA, plain", plain),
                 B.LoadedHF(model, tok, "Agaram + QLoRA, constrained best-of-4", constrained)], n_poems=500)
    ALL.update(res["models"]); show(res); print(f"{(time.time()-t0)/60:.1f} min")
    """),
    md("""
    ### Held-out chapters only

    The 133 KuralBench themes include the chapters Agaram was fine-tuned on. These 7 it never saw.
    """),
    code("""
    held = {}
    for name, fn in [("plain", plain), ("constrained", constrained)]:
        samples = [fn(ch, seed=s) for ch in VAL_CHAPTERS for s in range(5)]
        rep = meter.score(samples, real_texts=REAL); rep.pop("shapes", None)
        held[name] = {"meter": rep, "samples": samples}
        print(name, meter.format_report("held-out", rep))
    ALL["Agaram + QLoRA, held-out chapters"] = held
    """),
    md("""
    ## 6. Read them yourself

    The numbers check form. Only a reader can check meaning. Below are 10 constrained couplets
    that pass KuralBench compose. Do they *say* something, on theme?
    """),
    code("""
    from kuralbench.score import venba_parts
    r = ALL["Agaram + QLoRA, constrained best-of-4"]
    good = [(t, s) for t, s in zip(THEMES, r["samples"]) if all(venba_parts(s).values())]
    for t, s in good[:10]:
        print(f"[{t}]\\n{s}\\n")
    """),
    code("""
    out = {"note": "Agaram 2.5B (Apache-2.0) zero-shot and QLoRA, same exam as results/benchmark.json", "models": ALL}
    json.dump(out, open("results/agaram_step2.json", "w"), ensure_ascii=False, indent=1)
    print("saved results/agaram_step2.json (and the adapter in checkpoints/agaram-kural-lora)")
    """),
    md("""
    ## ✍️ Your turn
    1. Compare the table with the 14M model (README). Where did 180× more parameters help: form, copying, or meaning?
    2. Try `r=64` or 5 epochs. Does the held-out eval loss keep falling, or does it start reciting?
    3. Ask a Tamil reader to rate 20 couplets from each model blind (1-5 for meaning). That's the eval the meter can't do.
    """),
]

# =============================================================================
nb6 = [
    md(f"""
    # 06 · Step 3a: does it *mean* anything? A judge, a wider copy check, and best-of-N
    {badge("06_meaning_rerank.ipynb")}

    Step 2 ended with Agaram + QLoRA + the constrained decoder passing KuralBench compose on
    30% of themes, but by hand the couplets read as *metrically valid, weak on meaning*, and
    one "original" was really a line of Avvaiyar. Three fixes, no retraining:

    1. **Measure meaning.** An LLM judge scores each couplet 1-5 for on-theme, grammar and
       sense, with a one-line gloss (`kuralgpt/judge.py`). We check the judge first: does it
       put real kurals above metrical nonsense?
    2. **Widen the copy check** from the 1,330 kurals to ~70k lines of classical Tamil verse,
       matched on letters so sandhi spellings can't hide a lifted line (`kuralgpt/verse.py`).
    3. **Best-of-N with the judge.** Write N valid couplets per theme, drop copies, keep the
       one the judge rates best (`kuralgpt/rerank.py`). Compare with "keep the likeliest" on
       the *same* candidates, so the gap is what the judge adds.

    Needs: the step-2 adapter in Drive (`checkpoints/agaram-kural-lora`, from notebook 05), a
    GPU (T4 is fine), and **Colab Pro** for the built-in Gemini judge (`google.colab.ai`, no API
    key). Without Colab Pro, set `GEMINI_API_KEY` and switch `BACKEND` below.
    Writing 16 candidates for 133 themes takes roughly 1-2 hours on a T4. It saves as it goes,
    so a disconnect only costs the theme in progress: just run the cells again.
    """),
    SETUP,
    code("""
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers>=5.5", "peft>=0.17",
                    "accelerate>=1.10", "huggingface_hub", "google-genai", "openpyxl"], check=True)
    import json, time, gc, random
    import torch
    sys.path.insert(0, "scripts")
    import benchmark as B
    from kuralgpt.data import load_kurals, split_kurals
    from kuralgpt.judge import Judge, colab_backend, gemini_backend, summarise
    from kuralgpt.rerank import Checker, pick_judged, pick_likeliest, evaluate_many
    from kuralgpt.verse import default_index

    N = 16                 # candidates per theme (24 is better and 1.5x slower)
    TRIES = 24             # samples per foot inside the decoder
    TEMP = 0.8             # sampling temperature; higher = more variety, fewer recited kurals
    TAG = "" if TEMP == 0.8 else f"_T{TEMP}"
    BACKEND = "colab"      # "colab" (Colab Pro, free) or "gemini" (GEMINI_API_KEY)
    RERANK_MODEL = "flash" # the judge that picks: fast and cheap
    EVAL_MODEL = "pro"     # the judge that grades: a different, stronger model, so the
                           # picker isn't marking its own homework
    THEMES, REAL = B.themes(), B.real_kurals()
    print(len(THEMES), "themes;", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NO GPU")
    """),
    md("""
    ## 1. The wider copy check

    Reference texts (downloaded now, not stored in the repo): the Kural (Apache-2.0), nine
    classical works from the Sentamizh Corpus (Apache-2.0: Sangam anthologies, the two epics,
    Thevaram, Divya Prabandham, Thirumanthiram) and ~5,000 venbas from venba5k (GPL-3.0),
    which has the didactic poems (Avvaiyar, Naladiyar, ...). A generated line counts as
    *borrowed* when 60% or more of its letter 3-grams sit inside one line of a reference poem.
    On real kurals checked against the *other* texts that fires for 0.8% of lines, and for 0%
    of random 4-word lines made of kural words.
    """),
    code("""
    idx = default_index(REAL)
    checker = Checker(REAL, idx)
    avvai = "அற்ற குளத்தில் அறுநீர்ப் பறவைபோல்\\nஉற்றுழித் தீர்வார் உறவு"   # step 2's "original"
    print("step 2's Avvaiyar line:", idx.borrowed(avvai) or "not caught (is venba5k loaded?)")

    step2 = json.load(open("results/agaram_step2.json"))["models"]["Agaram + QLoRA, constrained best-of-4"]["samples"]
    base = evaluate_many({"step 2 best-of-4": step2}, THEMES, checker)["step 2 best-of-4"]
    print({k: round(v, 3) for k, v in base.items() if k != "n"})
    """),
    md("""
    ## 2. The judges, and is the judge any good?

    Before trusting a judge, give it a test it should pass: 20 real kurals (the ceiling),
    20 couplets from our 14M model with the constrained decoder (metrical, mostly nonsense by
    hand), and 20 random 4 + 3 strings of kural words (the floor). If it can't order those, its
    scores below mean nothing. (It knows the real kurals by heart, so they are an easy ceiling.)
    """),
    code("""
    def make(prefer):
        if BACKEND == "colab":
            gen, name = colab_backend(prefer)
        else:
            gen, name = gemini_backend("gemini-2.5-flash" if prefer == "flash" else "gemini-2.5-pro")
        return Judge(gen, name=name, cache_path=f"results/judge_cache_{name.replace('/', '_')}.jsonl")

    picker, grader = make(RERANK_MODEL), make(EVAL_MODEL)
    print("picker:", picker.name, "| grader:", grader.name)
    if picker.name == grader.name:
        print("WARNING: only one judge model available; grader scores for the reranked row are biased upwards")

    ks = load_kurals(); rng = random.Random(0)
    real20 = rng.sample(ks, 20)
    words = [w for k in ks for w in k.text.split()]
    salad20 = [(k.chapter, " ".join(rng.sample(words, 4)) + "\\n" + " ".join(rng.sample(words, 3))) for k in real20]
    small = json.load(open("results/benchmark_constrained.json"))["models"]
    small = next(v["samples"] for k, v in small.items() if "constrained" in k)
    th_all = B.themes()
    small20 = [(th_all[i], small[i]) for i in rng.sample(range(len(small)), 20)]
    calib = {}
    for name, items in [("real kurals", [(k.chapter, k.text) for k in real20]),
                        ("14M constrained", small20), ("random kural words", salad20)]:
        calib[name] = summarise(grader.score(items))
        print(f"{name:<20}", {k: round(v, 2) for k, v in calib[name].items()})
    """),
    md("""
    ## 3. Load Agaram + the step-2 adapter

    For speed we load the base model in 16-bit (≈5 GB, fits a T4) and merge the LoRA adapter,
    instead of 4-bit. The decoder now keeps a KV cache, too. To check the switch didn't change
    the model, section 5 rebuilds step 2's best-of-4 from the first 4 candidates.
    """),
    code("""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel
    from kuralgpt.hf_decode import HFKuralDecoder
    ADAPTER = "checkpoints/agaram-kural-lora"
    assert os.path.isdir(ADAPTER), "run notebook 05 first (it saves the adapter to Drive)"
    tok = AutoTokenizer.from_pretrained(ADAPTER)
    dt = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16   # T4: fp16
    model = AutoModelForCausalLM.from_pretrained("murai-labs/agaram-2.5b", dtype=dt, device_map="auto")
    model = PeftModel.from_pretrained(model, ADAPTER).merge_and_unload().eval()
    dec = HFKuralDecoder(model, tok, real_texts=REAL)
    t0 = time.time(); print(dec.write("கல்வி", seed=0, tries=TRIES)); print(f"{time.time()-t0:.1f}s per kural")
    """),
    md("""
    ## 4. Write N candidates per theme (resumable)
    """),
    code("""
    CANDS = f"results/rerank_candidates{TAG}.jsonl"
    done = {}
    if os.path.exists(CANDS):
        for line in open(CANDS, encoding="utf-8"):
            r = json.loads(line); done[r["theme"]] = r["candidates"]
    t0 = time.time(); todo = [t for t in THEMES if t not in done or len(done[t]) < N]
    for j, theme in enumerate(todo):
        have = done.get(theme, [])
        for i in range(len(have), N):
            text = dec.write(theme, seed=1000 * THEMES.index(theme) + i, tries=TRIES, temperature=TEMP)
            have.append({"text": text, "nll": dec.nll_per_token(theme, text)})
        done[theme] = have
        with open(CANDS, "a", encoding="utf-8") as f:
            f.write(json.dumps({"theme": theme, "candidates": have}, ensure_ascii=False) + "\\n")
        el = time.time() - t0
        print(f"{j+1}/{len(todo)} {theme}: {el/60:.1f} min, ~{el/(j+1)*(len(todo)-j-1)/60:.0f} min left")
    """),
    md("""
    ## 5. Pick one per theme, four ways

    | row | how the couplet is chosen |
    |---|---|
    | step 2 best-of-4 | the published step-2 samples (4-bit model) |
    | likeliest of 4 | step 2's rule rebuilt from our first 4 candidates (checks the fp16 switch) |
    | likeliest of N, clean | lowest loss among the N that pass strict meter and copy nothing (wide check) |
    | **judge's pick of N** | the same clean candidates, the picker judge chooses |
    """),
    code("""
    C = {t: [checker.annotate(c["text"], c["nll"]) for c in done[t]] for t in THEMES}
    picks = {"step 2 best-of-4": step2,
             "likeliest of 4": [pick_likeliest(C[t][:4]).text for t in THEMES],
             f"likeliest of {N}, clean": [pick_likeliest(C[t], wide=True).text for t in THEMES]}
    t0 = time.time()
    judged = [pick_judged(t, C[t], picker) for t in THEMES]
    picks[f"judge's pick of {N}"] = [c.text for c in judged]
    print(f"picked in {(time.time()-t0)/60:.1f} min;",
          sum(any(c.clean for c in C[t]) for t in THEMES), "of", len(THEMES), "themes had a clean candidate")
    """),
    md("""
    ## 6. Results

    Graded by the *other* judge, all four rows' couplets for a theme side by side.
    """),
    code("""
    R = evaluate_many(picks, THEMES, checker, grader)
    cols = [("kuralbench_compose", "KB compose"), ("strict", "strict"), ("copies_3plus_kural_words", "copies 3+ words"),
            ("borrowed_line_kural", "kural line"), ("borrowed_line_other_poem", "other poem's line"),
            ("compose_and_no_borrowed_line", "compose + no borrowed line")]
    print(f"{'':<24}" + "".join(f"{h:>15}" for _, h in cols) + f"{'coherence':>11}{'≥4':>6}")
    for name, r in R.items():
        print(f"{name:<24}" + "".join(f"{r[k]:>15.0%}" for k, _ in cols)
              + f"{r['judge']['coherence']:>11.2f}{r['judge']['coherence_4plus']:>6.0%}")
    out = {"note": "Step 3a: judge + wide copy check + best-of-N rerank on Agaram + QLoRA (step 2 adapter)",
           "N": N, "tries": TRIES, "temperature": TEMP, "picker": picker.name, "grader": grader.name, "judge_calibration": calib,
           "systems": R, "picks": picks, "themes": THEMES,
           "judged_candidates": [[c.to_dict() for c in C[t]] for t in THEMES]}
    json.dump(out, open(f"results/rerank_step3{TAG}.json", "w"), ensure_ascii=False, indent=1)
    print(f"saved results/rerank_step3{TAG}.json")
    """),
    md("""
    ## 7. Read them yourself

    The judge's pick for 12 themes, with the grader's gloss. Does the gloss match what you read?
    """),
    code("""
    jp = R[f"judge's pick of {N}"]
    for t, s, sc in list(zip(THEMES, picks[f"judge's pick of {N}"], jp["judge_scores"]))[:12]:
        print(f"[{t}] coherence {sc['coherence']:.1f}\\n{s}\\n  → {sc['gloss']}\\n")
    """),
    md("""
    ## ✍️ Your turn
    1. Set `N = 24`. Does coherence keep rising, or does it flatten (the model simply never writes a good one)?
    2. Swap picker and grader. How much does the score move when a model grades its own picks?
    3. Run `python scripts/rating_sheet.py` and give the sheet to three Tamil readers. Do they agree with the judge?
    4. Best-of-N only *selects*. Step 3b (DPO) trains the model on the judge's preferences, so it writes better ones in the first place.
    """),
]

notebooks = {
    "01_tokenizer.ipynb": nb1,
    "02_pretrain.ipynb": nb2,
    "03_finetune_kural.ipynb": nb3,
    "04_eval_meter.ipynb": nb4,
    "05_step2_agaram_qlora.ipynb": nb5,
    "06_meaning_rerank.ipynb": nb6,
}

if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for name, cells in notebooks.items():
        nb = nbf.v4.new_notebook()
        nb.cells = cells
        nb.metadata = {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                       "language_info": {"name": "python"}, "accelerator": "GPU",
                       "colab": {"provenance": [], "gpuType": "T4"}}
        nbf.write(nb, os.path.join(OUT, name))
        print("wrote", name)
