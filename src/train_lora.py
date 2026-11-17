"""LoRA fine-tune MADLAD-400 on ChrEn, one adapter for both directions.

  python src/train_lora.py --config configs/cherokee_lora.yaml --run_name n500-s1 --set dataset.n_train=500 seed=1
"""
import math
import torch
import wandb
from transformers import (AutoModelForSeq2SeqLM, AutoTokenizer, DataCollatorForSeq2Seq,
                          Seq2SeqTrainer, Seq2SeqTrainingArguments, TrainerCallback)
from peft import LoraConfig, get_peft_model

from config import load_config
from data import few_shot_subset, load_chren, make_examples
from metrics import git_info, score


class ListDataset(torch.utils.data.Dataset):
    def __init__(self, rows): self.rows = rows
    def __len__(self): return len(self.rows)
    def __getitem__(self, i): return self.rows[i]


def tokenize(tok, examples, max_len):
    enc = tok([e["input"] for e in examples], max_length=max_len, truncation=True)
    lab = tok(text_target=[e["target"] for e in examples], max_length=max_len, truncation=True)
    rows = [{"input_ids": i, "attention_mask": m, "labels": l}
            for i, m, l in zip(enc["input_ids"], enc["attention_mask"], lab["input_ids"])]
    # a sequence cut by truncation has exactly max_len tokens
    trunc = sum(len(r["input_ids"]) >= max_len or len(r["labels"]) >= max_len for r in rows) / max(len(rows), 1)
    return ListDataset(rows), trunc


class DevTranslationMetrics(TrainerCallback):
    """After each evaluation, translate a small dev subset (greedy) and log chrF++/BLEU per direction.
    Loss says little about translation quality; this shows the metric we care about during training."""

    def __init__(self, tok, dev_pairs, directions, max_len):
        self.tok, self.max_len = tok, max_len
        self.sets = {d: make_examples(dev_pairs, [d]) for d in directions}

    def on_evaluate(self, args, state, control, model=None, **kw):
        was_training = model.training
        model.eval()
        log = {"train/global_step": state.global_step}
        for d, ex in self.sets.items():
            hyps = []
            for i in range(0, len(ex), 16):
                enc = self.tok([x["input"] for x in ex[i:i + 16]], return_tensors="pt", padding=True,
                               truncation=True, max_length=self.max_len).to(model.device)
                with torch.no_grad():
                    out = model.generate(**enc, max_new_tokens=128, num_beams=1)
                hyps += self.tok.batch_decode(out, skip_special_tokens=True)
            for k, v in score(hyps, [x["target"] for x in ex]).items():
                log[f"dev/{d}/{k}"] = v
        wandb.log(log)
        model.train(was_training)


def main():
    cfg, _ = load_config()
    d, t, l, w = cfg["dataset"], cfg["train"], cfg["lora"], cfg["wandb"]

    data = load_chren(d["data_dir"], d["version"])
    train_pairs = few_shot_subset(data["train"], d["n_train"], cfg["seed"])
    train_ex = make_examples(train_pairs, d["directions"])
    dev_pairs = data["dev"][:d["val_size"]]
    print(f"train: {len(train_pairs)} pairs -> {len(train_ex)} examples; dev: {len(dev_pairs)} pairs")

    tok = AutoTokenizer.from_pretrained(cfg["backbone"])
    model = AutoModelForSeq2SeqLM.from_pretrained(cfg["backbone"], torch_dtype=torch.bfloat16, device_map="auto")
    model = get_peft_model(model, LoraConfig(
        r=l["r"], lora_alpha=l["alpha"], lora_dropout=l["dropout"],
        target_modules=l["target_modules"], task_type="SEQ_2_SEQ_LM"))
    model.print_trainable_parameters()
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

    tr, trunc = tokenize(tok, train_ex, t["max_len"])
    # Validate on all dev examples combined (used to pick the best checkpoint) and per direction.
    evals = {"all": tokenize(tok, make_examples(dev_pairs, d["directions"]), t["max_len"])[0]}
    for dr in d["directions"]:
        evals[dr] = tokenize(tok, make_examples(dev_pairs, [dr]), t["max_len"])[0]

    eff_batch = t["batch_size"] * t["grad_accum"]
    steps_per_epoch = math.ceil(len(tr) / eff_batch)
    epochs = max(t["epochs"], math.ceil(t["min_steps"] / steps_per_epoch))
    print(f"{steps_per_epoch} steps/epoch -> {epochs} epochs ({epochs * steps_per_epoch} steps)")

    args = Seq2SeqTrainingArguments(
        output_dir=t["output_dir"], learning_rate=float(t["lr"]), num_train_epochs=epochs,
        per_device_train_batch_size=t["batch_size"], per_device_eval_batch_size=t["batch_size"],
        gradient_accumulation_steps=t["grad_accum"], bf16=True, logging_steps=10,
        eval_strategy="steps", eval_steps=t["eval_steps"], save_strategy="steps", save_steps=t["eval_steps"],
        save_total_limit=2, load_best_model_at_end=True, metric_for_best_model="eval_all_loss",
        greater_is_better=False, warmup_steps=0.05, lr_scheduler_type="cosine",
        report_to="wandb", run_name=w["run_name"], seed=cfg["seed"])

    # Start the run ourselves so the full config is saved; the Trainer's wandb callback attaches to it.
    wandb.init(project=w["project"], entity=w.get("entity"), name=w["run_name"], job_type="train",
               group=w.get("group"), tags=w.get("tags", []), config=cfg)
    # Flat numeric fields so runs can be grouped/plotted in the wandb UI (e.g. chrF++ vs n_train_pairs).
    wandb.config.update({"n_train_pairs": len(train_pairs), "n_train_examples": len(train_ex),
                         "trainable_params": n_trainable, "train_truncated_frac": trunc,
                         "epochs_run": epochs, "steps_per_epoch": steps_per_epoch, **git_info()},
                        allow_val_change=True)
    callbacks = []
    if t.get("dev_metric_n", 0):
        callbacks.append(DevTranslationMetrics(tok, data["dev"][:t["dev_metric_n"]], d["directions"], t["max_len"]))
    trainer = Seq2SeqTrainer(model=model, args=args, train_dataset=tr, eval_dataset=evals,
                             data_collator=DataCollatorForSeq2Seq(tok, model=model), callbacks=callbacks)
    trainer.train()
    model.save_pretrained(t["output_dir"])      # best checkpoint (adapter weights only)
    wandb.summary["best_step"] = trainer.state.best_global_step
    wandb.summary["best_eval_all_loss"] = trainer.state.best_metric
    wandb.finish()


if __name__ == "__main__":
    main()
