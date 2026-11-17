#!/usr/bin/env bash
# Ablations at full training data: LoRA rank, and attention-only vs attention+FFN.
set -euo pipefail
CFG=configs/cherokee_lora.yaml
run() {  # name, then extra --set args...
  name=$1; shift
  python src/train_lora.py --config $CFG --run_name $name --set wandb.group=ablation "$@"
  python src/evaluate.py   --config $CFG --run_name $name --set wandb.group=ablation "$@"
}
for r in 4 16 64; do run rank$r lora.r=$r lora.alpha=$((2*r)); done
run attn_ffn lora.target=attn_ffn
