# Cherokee Translation with OFT and LoRA

This project compares two parameter-efficient fine-tuning methods, orthogonal
fine-tuning (OFT) and LoRA, for English-to-Cherokee translation with
MADLAD-400-10.7B. Both adapters train on the same ChrEn sentence pairs with the
same recipe and the same modules (attention query and value projections), so
the method is the only thing that changes. The plan follows Section 4 of the
midway report.

The project measures:

- zero-shot MADLAD performance;
- OFT and LoRA on the full ChrEn training split (and on 10% and 30% if time allows);
- in-domain and out-of-domain translation quality;
- trainable parameters, training time, and peak GPU memory for each method;
- a replication of a published MADLAD-400 FLORES-200 result.

The primary metric is chrF++; BLEU and generation-quality diagnostics are also
reported.

## Setup

Install the dependencies and authenticate with Weights & Biases:

```bash
pip install -r requirements.txt
wandb login
```

Run commands from the repository root. The ChrEn and FLORES-200 data and the
MADLAD checkpoint are downloaded automatically on first use. Training and
evaluation require a CUDA GPU with bf16 support and enough memory for
MADLAD-400-10.7B (about 21 GB of bf16 weights plus activations).

## Zero-shot baseline

This evaluates the untrained MADLAD model without loading an adapter:

```bash
python src/evaluate.py --config configs/cherokee.yaml --run_name zero-shot --zero_shot
```

Results are written to `results/zero-shot-eval.json`. The evaluation settings in
`configs/cherokee.yaml` (beam 4, up to 256 new tokens, batch 8, inputs up to 256
tokens) match this run, so adapter scores are directly comparable to it.

## Train and evaluate

Choose LoRA, OFT, or full-model fine-tuning with `adapter.type`:

```bash
python src/train.py    --config configs/cherokee.yaml --run_name oft-full --set adapter.type=oft
python src/evaluate.py --config configs/cherokee.yaml --run_name oft-full --set adapter.type=oft
```

Full fine-tuning is supported as a separate path. Start with the 3B backbone;
the 10.7B model may still exceed a 96 GB GPU even with the memory-saving defaults:

```bash
python src/train.py --config configs/cherokee.yaml --run_name full-3b \
  --set adapter.type=full backbone=google/madlad400-3b-mt
python src/evaluate.py --config configs/cherokee.yaml --run_name full-3b \
  --set adapter.type=full backbone=google/madlad400-3b-mt
```

Full training automatically uses `train.full_lr`, Adafactor, gradient
checkpointing, and model-only checkpoints. Model-only checkpoints reduce disk
and optimizer-state usage but cannot be used to resume an interrupted run.

Training translates the in-domain dev set greedily after every epoch, keeps the
checkpoint with the best dev chrF++, and stops after 5 epochs without
improvement or at 15 epochs. It saves the adapter/full model and `train_summary.json`
(trainable parameters, epochs to the best checkpoint, wall-clock hours, peak GPU
memory) under `outputs/<run_name>/`. Evaluation saves metrics and sentence-level
outputs under `results/<run_name>-eval.json`.

Any YAML setting can be overridden with `--set`, for example:

```bash
--set adapter.type=lora dataset.n_train=1164
```

## Run the experiments

```bash
bash scripts/run_main.sh      # OFT pilot on 10%, OFT and LoRA on the full data, FLORES replication
bash scripts/run_stretch.sh   # if time allows: 10% and 30% data sizes, and the 3B backbone
```

## FLORES-200 replication

```bash
python src/replicate_flores.py --config configs/cherokee.yaml --run_name flores-replication
```

This translates FLORES-200 devtest English to Scottish Gaelic with the frozen
backbone and compares BLEU and chrF with Table 17 of the MADLAD-400 paper. Add
`--pairs eng_Latn-gla_Latn gla_Latn-eng_Latn eng_Latn-mri_Latn mri_Latn-eng_Latn`
to run all four published pairs.

## Weights & Biases

Training and evaluation runs are logged to the shared `endangered-mt` project.
To collaborate through a W&B team project:

1. Set `wandb.entity` in `configs/cherokee.yaml`.
2. Run `wandb login` once, or set `WANDB_API_KEY` in the environment.
3. Use `wandb.group` and `wandb.tags` to organize runs.

## Repository layout

```text
configs/cherokee.yaml     Experiment configuration (adapter, recipe, evaluation)
docs/plan.md              Earlier research plan (superseded by the midway report)
scripts/                  Main and stretch experiment runs
src/config.py             YAML loading and command-line overrides
src/data.py               ChrEn loading and example construction
src/metrics.py            chrF++, BLEU, and generation diagnostics
src/train.py              LoRA or OFT fine-tuning
src/evaluate.py           Zero-shot and adapter evaluation
src/replicate_flores.py   FLORES-200 replication of a published MADLAD result
results/                  Saved evaluation outputs
```
