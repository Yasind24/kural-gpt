# Kural GPT demo (Hugging Face Space)

Source of the static Space [yasind24/kural-gpt-demo](https://huggingface.co/spaces/yasind24/kural-gpt-demo).
The Space itself is the live copy; this folder mirrors it so the demo code is versioned with the model.

- `index.html`: loads [yasind24/kural-gpt](https://huggingface.co/yasind24/kural-gpt) with Transformers.js,
  writes couplets for a chapter theme, grades them, flags lines borrowed from real kurals, and shows a
  meaning (English + Tamil) for every couplet that passes the strict meter check.
- `meter.js`: JavaScript port of `kuralgpt/meter.py` (`venba_strict`).
- `themes.json`: the 133 chapter (அதிகாரம்) names used as prompts.

Meanings are fetched at runtime from [tk120404/thirukkural](https://github.com/tk120404/thirukkural)
(Apache-2.0, pinned to a commit): Mu. Varadarasanar's Tamil commentary and the English explanation.
A borrowed couplet shows the source kural's meaning; a new couplet shows the closest real kural
(letter 3-gram overlap, a near-copy anywhere wins, otherwise the closest in the chosen chapter).
Kural text for the copy check comes from KuralBench (CC0).

To update the Space, upload these files to the Space repo (the Space's own `README.md` holds its
Hugging Face metadata and is not mirrored here).
