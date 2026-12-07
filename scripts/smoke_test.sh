#!/usr/bin/env bash
# Run notebooks 01-04 end to end on a tiny corpus and tiny model (a few minutes on CPU).
# This checks the code paths, not the quality. Notebook 05 needs a GPU and Hugging Face.
set -euo pipefail
cd "$(dirname "$0")/.."
export KURALGPT_SMOKE=1 MPLBACKEND=Agg
mkdir -p /tmp/kuralgpt-smoke
for nb in 01_tokenizer 02_pretrain 03_finetune_kural 04_eval_meter; do
  echo "== $nb"
  jupyter nbconvert --to notebook --execute "notebooks/$nb.ipynb" \
    --output-dir /tmp/kuralgpt-smoke --ExecutePreprocessor.timeout=900
done
echo "smoke test passed"
