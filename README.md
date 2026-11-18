# Cherokee Translation with LoRA

This project studies parameter-efficient fine-tuning for endangered-language
translation. It trains small LoRA adapters on top of the multilingual
MADLAD-400-10B model and evaluates translation between English and Cherokee
using limited parallel data.

The project measures:

- zero-shot MADLAD performance;
- performance as the training-set size increases;
- LoRA rank and target-layer ablations;
- in-domain and out-of-domain translation quality.

The primary metric is chrF++; BLEU and generation-quality diagnostics are also
reported.

## Setup

Install the dependencies and authenticate with Weights & Biases:

```bash
pip install -r requirements.txt
wandb login
```

Run commands from the repository root. The ChrEn dataset and MADLAD checkpoint
are downloaded automatically on first use. Training and evaluation require a
CUDA GPU with bf16 support and enough memory for MADLAD-400-10B.

## Run the zero-shot baseline

This evaluates the untrained MADLAD model without loading an adapter:

```bash
python src/evaluate.py \
  --config configs/cherokee_lora.yaml \
  --run_name zero-shot \
  --zero_shot
```

Results are written to `results/zero-shot-eval.json`.

## Train and evaluate an adapter

Train on 500 sentence pairs with a fixed seed:

```bash
python src/train_lora.py \
  --config configs/cherokee_lora.yaml \
  --run_name n500-s1 \
  --set dataset.n_train=500 seed=1
```

Evaluate the resulting adapter with the same run name:

```bash
python src/evaluate.py \
  --config configs/cherokee_lora.yaml \
  --run_name n500-s1 \
  --set dataset.n_train=500 seed=1
```

Training saves the adapter under `outputs/<run_name>/`; evaluation saves
metrics and sentence-level outputs under `results/<run_name>-eval.json`.

Any YAML setting can be overridden with `--set`, for example:

```bash
--set lora.r=64 lora.target=attn_ffn
```

## Run experiment sweeps

Learning-curve sweep:

```bash
bash scripts/run_data_size_sweep.sh
```

This trains adapters at 100, 500, 1,000, 5,000, and the full training-set
sizes, using multiple seeds for the smallest datasets.

LoRA ablations:

```bash
bash scripts/run_lora_ablations.sh
```

This compares LoRA ranks 4, 16, and 64, plus attention-only versus
attention-and-feed-forward target layers.

## Weights & Biases

Training and evaluation runs are logged to the shared `endangered-mt` project.
To collaborate through a W&B team project:

1. Set `wandb.entity` in `configs/cherokee_lora.yaml`.
2. Run `wandb login` once, or set `WANDB_API_KEY` in the environment.
3. Use `wandb.group` and `wandb.tags` to organize learning-curve and ablation runs.

Training logs loss, validation metrics, generated translation metrics, and
configuration details. Evaluation logs chrF++, BLEU, diagnostics, and example
translations.

## Repository layout

```text
configs/                  Experiment configuration
docs/plan.md              Research plan and experiment design
scripts/                  Learning-curve and LoRA-ablation sweeps
src/config.py             YAML loading and command-line overrides
src/data.py               ChrEn loading and example construction
src/metrics.py            chrF++, BLEU, and generation diagnostics
src/train_lora.py         LoRA fine-tuning
src/evaluate.py           Zero-shot and adapter evaluation
results/                  Saved evaluation outputs
```
