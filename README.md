<div align="center">

# Lost in Translation

### Adapting Multilingual Models for Endangered Languages with Limited Data

**English ↔ Cherokee · LoRA vs. OFT · MADLAD-400-10.7B**

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Transformers](https://img.shields.io/badge/Transformers-FFD21E?logo=huggingface&logoColor=black)
![PEFT](https://img.shields.io/badge/PEFT-Adapters-7C3AED)

[Final Report](docs/final_report.pdf) ·
[Results](#reported-results) ·
[Setup](#setup) ·
[Reproduce the Experiments](#commands-to-reproduce-the-experiments)

Mike Anoruo · Rushabh Kankariya · Jaivardhan Singh<br>
Carnegie Mellon University · 10-623 Generative AI Course Project

</div>

---

This project compares Low-Rank Adaptation (LoRA) and Orthogonal Fine-Tuning
(OFT) for English ↔ Cherokee translation using MADLAD-400-10.7B. We train
both adapters on matched subsets of the ChrEn dataset and compare translation
quality, training time, and peak allocated GPU memory. Frozen MADLAD,
full-model fine-tuning, and zero-shot Claude Opus 5.5 provide reference results,
and a FLORES-200 run checks our pipeline against a published MADLAD score.

See the [final report](docs/final_report.pdf) for methods, complete results,
error analysis, and the project timeline.

## Experimental setup

- **Backbone:** `google/madlad400-10b-mt`, a pretrained encoder–decoder.
- **Data:** the original `parallel` version of ChrEn, with 11,639 training
  pairs. The nested subsets contain 1,164 (10%), 3,492 (30%), and 11,639
  (100%) pairs, selected with seed 42.
- **Directions:** each pair yields an English-to-Cherokee and a
  Cherokee-to-English example, using `<2chr>` and `<2en>` target tags.
- **LoRA:** rank 8, alpha 16, dropout 0.05; 9.44M trainable parameters.
- **OFT:** block size 32 and five Cayley–Neumann terms; 6.09M trainable
  parameters. Both adapters target attention query and value projections.
- **Full fine-tuning:** all 10.71B parameters, using the full training split.
- **Evaluation:** 1,000 in-domain and 256 out-of-domain test pairs, scored
  separately in each direction. Metrics include corpus-level chrF++, BLEU,
  and repetition rate. A repetitive output contains a word trigram at least
  three times.

Adapters use AdamW with learning rate `1e-3`. Full fine-tuning uses Adafactor
with learning rate `5e-5` and gradient checkpointing. Shared settings include
bfloat16 precision, weight decay 0.01, 6% warmup, a linear scheduler, label
smoothing 0.1, and source/target training limits of 128 tokens. A per-device
batch of 4 with 16 accumulation steps gives 64 directional examples per
optimizer step on one GPU.

After each epoch, greedy decoding of the in-domain development set picks the
checkpoint with the best English-to-Cherokee chrF++. Training has a 15-epoch
limit and early-stopping patience of five epochs, and all reported runs
reached 15 epochs. Test decoding uses four beams, a maximum input length of
256 tokens, and up to 256 generated tokens.

## Reported results

Full-data chrF++ scores, from `results/*-bidir-eval.json` (the frozen
baseline has no fine-tuning):

| Method           | En → Chr ID | En → Chr OOD | Chr → En ID | Chr → En OOD | Training hours | Peak GPU GB |
|------------------|------------:|-------------:|------------:|-------------:|---------------:|------------:|
| Frozen MADLAD    |        1.71 |         3.57 |       19.37 |        19.86 |              — |           — |
| LoRA             |       23.94 |         9.35 |       45.77 |        28.01 |           6.43 |       38.21 |
| OFT              |       17.76 |         8.04 |       43.68 |        26.68 |           9.97 |       38.12 |
| Full fine-tuning |       35.64 |        12.24 |       51.71 |        29.53 |           8.95 |       51.48 |

Experiments ran on one NVIDIA RTX PRO 6000 Blackwell Max-Q GPU with 96 GB of
memory. Training time includes development evaluation and checkpointing.
The reported experiments used about 49.63 hours of logged runtime, and all
31 logged runs, including preliminary experiments and failed attempts,
totaled 81.51 hours.

## Setup

Run commands from the repository root in a Python environment with a
CUDA-enabled PyTorch installation and a GPU supporting bfloat16. The reported
hardware and memory measurements above describe the tested setup.

```bash
pip install -r requirements.txt
wandb login
```

`requirements.txt` pins the package versions from our training environment.
ChrEn data and the pretrained checkpoint download automatically on first use.
The defaults are in [`configs/cherokee.yaml`](configs/cherokee.yaml).
Training and evaluation log to the W&B project `endangered-mt`. Set
`wandb.entity` in the YAML to choose an account or team; `wandb.group` and
`wandb.tags` control run organization. For local logging without signing in,
set `WANDB_MODE=offline` before running the commands.

## Commands to reproduce the experiments

These commands rerun the experimental configurations with the current code.
Even with pinned packages, scores can differ slightly across GPUs and CUDA
versions. Run names include `repro-` to distinguish new outputs from the
checked-in results; choose a fresh name for later reruns.

### Frozen MADLAD baseline

```bash
python src/evaluate.py --config configs/cherokee.yaml \
  --run_name repro-zero-shot-bidir --zero_shot
```

This evaluates the pretrained model without task-specific fine-tuning in
both directions on both test splits.

### LoRA and OFT at 10%, 30%, and 100%

Run the following block in Bash. Each training run is followed by evaluation
of its selected checkpoint. `dataset.n_train=null` selects the full split.

```bash
set -e
for method in lora oft; do
  for size in 1164 3492 full; do
    if [ "$size" = full ]; then
      n_train=null
    else
      n_train="$size"
    fi
    run_name="repro-${method}-${size}-bidir"
    python src/train.py --config configs/cherokee.yaml \
      --run_name "$run_name" \
      --set "adapter.type=$method" "dataset.n_train=$n_train"
    python src/evaluate.py --config configs/cherokee.yaml \
      --run_name "$run_name" \
      --set "adapter.type=$method" "dataset.n_train=$n_train"
  done
done
```

To run one configuration, for example 30% OFT:

```bash
python src/train.py --config configs/cherokee.yaml \
  --run_name repro-oft-3492-bidir \
  --set adapter.type=oft dataset.n_train=3492
python src/evaluate.py --config configs/cherokee.yaml \
  --run_name repro-oft-3492-bidir \
  --set adapter.type=oft dataset.n_train=3492
```

### Full fine-tuning at 100%

```bash
python src/train.py --config configs/cherokee.yaml \
  --run_name repro-full-ft-bidir \
  --set adapter.type=full dataset.n_train=null
python src/evaluate.py --config configs/cherokee.yaml \
  --run_name repro-full-ft-bidir \
  --set adapter.type=full dataset.n_train=null
```

The full-fine-tuning defaults save model-only checkpoints, omitting optimizer
state. The current training entry point does not implement checkpoint resume.

### Claude Opus 5.5 baseline

[`baselines/claude_zero_shot/`](baselines/claude_zero_shot/) holds the scripts,
translations, and scores for the zero-shot Claude baseline. Its README
describes how the translations were collected and how to rescore them.

### FLORES-200 replication

```bash
python src/replicate_flores.py --config configs/cherokee.yaml \
  --run_name flores-replication
```

This translates FLORES-200 devtest from English to Scottish Gaelic (1,012
sentences) with frozen MADLAD. Our run in `results/flores-replication.json`
scored 20.05 BLEU and 50.38 chrF, against 21.3 and 50.2 in Table 17 of the
MADLAD-400 paper.

### Outputs

- `outputs/<run_name>/`: selected adapter or full-model checkpoint, training
  checkpoints, and `train_summary.json`.
- `train_summary.json`: trainable parameters, selected checkpoint information,
  elapsed training hours, and peak allocated GPU memory.
- `results/<run_name>-eval.json`: resolved evaluation configuration, metrics,
  and sentence-level sources, references, and translations.

Evaluation must use the same run name and method settings as training so it
loads the correct checkpoint. Additional settings can be overridden with
`--set`, for example `seed=43` or `train.batch_size=2`.

The `results/` directory holds the bidirectional runs reported in the paper
(`*-bidir-eval.json`) and earlier English-to-Cherokee-only runs
(`*-eval.json` without `bidir`). `full-ft-bidir-eval.json` holds the full
fine-tuning run's logged metrics and the 100 sample translations logged to
W&B, not all 2,512 outputs.

## Repository layout

```text
configs/cherokee.yaml        Default training and evaluation settings
docs/final_report.pdf        Final report
src/config.py                YAML loading and command-line overrides
src/data.py                  ChrEn loading, nested subsets, bidirectional examples
src/train.py                 LoRA, OFT, and full-model training
src/evaluate.py              Frozen, adapter, and full-model evaluation
src/metrics.py               chrF++, BLEU, repetition, and other diagnostics
src/replicate_flores.py      FLORES-200 replication of a published MADLAD result
results/                     Saved evaluation outputs
baselines/claude_zero_shot/  Zero-shot Claude Opus 5.5 baseline: scripts, translations, scores
```
