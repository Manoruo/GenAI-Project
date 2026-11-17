#!/usr/bin/env bash
# Learning curve: one adapter per training-set size; 3 seeds at small n, 1 seed otherwise.
# Usage: bash scripts/run_data_size_sweep.sh   (from repo root, after `wandb login`)
set -euo pipefail
CFG=configs/cherokee_lora.yaml
run() {  # n seed
  name="n${1/null/full}-s$2"
  python src/train_lora.py --config $CFG --run_name $name --set dataset.n_train=$1 seed=$2 wandb.group=learning-curve
  python src/evaluate.py   --config $CFG --run_name $name --set dataset.n_train=$1 seed=$2 wandb.group=learning-curve
}
python src/evaluate.py --config $CFG --run_name zero-shot --zero_shot --set wandb.group=learning-curve
for seed in 1 2 3; do for n in 100 500; do run $n $seed; done; done
for n in 1000 5000 null; do run $n 1; done
