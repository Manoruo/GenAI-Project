#!/usr/bin/env bash
# Stretch goals from the midway report, run only if time allows after scripts/run_main.sh.
# Usage: bash scripts/run_stretch.sh   (from repo root)
set -euo pipefail
CFG=configs/cherokee.yaml
run() {  # name, then --set overrides
  name=$1; shift
  python src/train.py    --config $CFG --run_name "$name" --set wandb.group=stretch "$@"
  python src/evaluate.py --config $CFG --run_name "$name" --set wandb.group=stretch "$@"
}

# Data sizes: 10% and 30% of the 11,639 training pairs. Subsets are nested for a fixed seed,
# and oft-n1164 (10% OFT) already ran as the pilot in run_main.sh.
run lora-n1164 adapter.type=lora dataset.n_train=1164
run oft-n3492  adapter.type=oft  dataset.n_train=3492
run lora-n3492 adapter.type=lora dataset.n_train=3492

# The smaller MADLAD-400-3B backbone on the full data, with its own zero-shot row first.
B3=(backbone=google/madlad400-3b-mt "wandb.tags=[cherokee,madlad-3b]")
python src/evaluate.py --config $CFG --run_name zero-shot-3b --zero_shot --set wandb.group=stretch "${B3[@]}"
run oft-full-3b  adapter.type=oft  "${B3[@]}"
run lora-full-3b adapter.type=lora "${B3[@]}"
