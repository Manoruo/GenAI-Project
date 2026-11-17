# GenAI-Project
Course Project focusing on Parameter-Efficient Fine-Tuning (PEFT) for translating endangered languages.

**Goal:** train small per-language adapters (LoRA) on top of a multilingual backbone to translate English <-> an endangered language from few examples.
Start with Cherokee; extend to Kalamang (MTOB), Māori, Inuktitut, and the Indonesian-region set if time permits.

See `docs/plan.md` for the plan, midway-report checklist, and division of work.

## Layout
- `configs/` – experiment configs (one per language/backbone)
- `src/data.py` – ChrEn loading, nested few-shot subsets, both-direction examples
- `src/config.py` – config loading with `--set` overrides
- `scripts/` – learning-curve and ablation sweeps
- `src/train_lora.py` – LoRA fine-tuning (logs to wandb)
- `src/evaluate.py` – chrF++ / BLEU on in-domain and out-of-domain test sets, both directions
- `docs/plan.md` – project plan

## Quickstart
```bash
pip install -r requirements.txt && wandb login
python src/evaluate.py   --config configs/cherokee_lora.yaml --run_name zero-shot --zero_shot
python src/train_lora.py --config configs/cherokee_lora.yaml --run_name n500-s1 --set dataset.n_train=500 seed=1
python src/evaluate.py   --config configs/cherokee_lora.yaml --run_name n500-s1 --set dataset.n_train=500 seed=1
bash scripts/run_data_size_sweep.sh     # full learning curve (100/500/1k/5k/full)
bash scripts/run_lora_ablations.sh          # LoRA rank and attention vs attention+FFN
```
`--run_name` is required. Training saves the adapter to `outputs/<run_name>/` and eval loads it from there, so use the same name for both. Eval results go to `results/<run_name>-eval.json`.
Any config value can be overridden with `--set key=value` (e.g. `lora.r=64`). ChrEn is downloaded automatically to `data/` on first run. Metrics and generated outputs are saved to `results/` and logged to wandb.

## Monitoring runs (Weights & Biases)
Training and eval both log to one shared wandb project so everyone can watch progress.
1. One person creates a wandb **team** (free for academic use) and a project named `endangered-mt`, then invites teammates.
2. Set `wandb.entity` in the config to the team name.
3. Everyone runs `wandb login` once (API key from wandb.ai/authorize). On a shared machine, use `export WANDB_API_KEY=...` instead of committing a key. Never commit keys.
4. Train runs log loss and eval loss. Eval runs log `test/chrF++`, `test/BLEU` and a table of 50 example translations.
5. Use `wandb.group` and `wandb.tags` (e.g. `ablation-rank`, `n100`) to keep the learning-curve and ablation runs organized. To let people without accounts view runs, set the project to public in its settings.
