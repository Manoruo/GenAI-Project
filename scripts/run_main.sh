#!/usr/bin/env bash
# Main experiments from the midway report: OFT vs LoRA on MADLAD-400-10.7B, English->Cherokee.
# Usage: bash scripts/run_main.sh   (from repo root, after `wandb login`)
# The zero-shot baseline is already in results/zero-shot-eval.json and uses the same eval settings.
set -euo pipefail
CFG=configs/cherokee.yaml
run() {  # name, then --set overrides
  name=$1; shift
  python src/train.py    --config $CFG --run_name "$name" --set wandb.group=main "$@"
  python src/evaluate.py --config $CFG --run_name "$name" --set wandb.group=main "$@"
}

# 1. Pilot: OFT on 10% of the training pairs (1,164 of 11,639) to check the pipeline, time, and memory.
run oft-n1164 adapter.type=oft dataset.n_train=1164

# 2. Main comparison on the full training split.
run oft-full  adapter.type=oft
run lora-full adapter.type=lora

# 3. Replicate a published MADLAD-400 FLORES-200 result (course requirement).
python src/replicate_flores.py --config $CFG --run_name flores-replication --set wandb.group=main
