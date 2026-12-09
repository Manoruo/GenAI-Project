"""Fine-tune MADLAD-400 on ChrEn with LoRA, OFT, or full-model training.

  python src/train.py --config configs/cherokee.yaml --run_name oft-full  --set adapter.type=oft
  python src/train.py --config configs/cherokee.yaml --run_name lora-full --set adapter.type=lora
  python src/train.py --config configs/cherokee.yaml --run_name oft-n1164 --set adapter.type=oft dataset.n_train=1164
  python src/train.py --config configs/cherokee.yaml --run_name full-3b --set adapter.type=full backbone=google/madlad400-3b-mt

After every epoch the dev set is translated greedily and scored with chrF++. Trainer keeps the
checkpoint with the best en->chr dev chrF++ and stops after `train.patience` epochs without
improvement, or at `train.max_epochs`.
"""

import json
import math
import os
import time

import torch
import wandb
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    EarlyStoppingCallback,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    TrainerCallback,
    set_seed,
)
from peft import LoraConfig, OFTConfig, get_peft_model

from config import load_config
from data import few_shot_subset, load_chren, make_examples
from metrics import git_info, score

# Trainer looks this up as "eval_dev_chrF++" in the evaluation metrics.
SELECTION_METRIC = "dev_chrF++"


class ListDataset(torch.utils.data.Dataset):
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        return self.rows[i]


def tokenize(tokenizer, examples, max_len):
    # Tokenize inputs and targets separately because seq2seq models use the
    # source tokens as encoder input and target tokens as decoder labels.
    encoded_inputs = tokenizer(
        [example["input"] for example in examples],
        max_length=max_len,
        truncation=True,
    )
    encoded_labels = tokenizer(
        text_target=[example["target"] for example in examples],
        max_length=max_len,
        truncation=True,
    )
    rows = [
        {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}
        for input_ids, attention_mask, labels in zip(
            encoded_inputs["input_ids"],
            encoded_inputs["attention_mask"],
            encoded_labels["input_ids"],
        )
    ]
    # a sequence cut by truncation has exactly max_len tokens
    truncation_fraction = sum(
        len(row["input_ids"]) >= max_len or len(row["labels"]) >= max_len
        for row in rows
    ) / max(len(rows), 1)
    return ListDataset(rows), truncation_fraction


def adapter_config(adapter_cfg):
    """LoRA or OFT on the same modules; the method is the only thing that changes."""
    if adapter_cfg["type"] == "lora":
        return LoraConfig(
            r=adapter_cfg["lora_r"],
            lora_alpha=adapter_cfg["lora_alpha"],
            lora_dropout=adapter_cfg["lora_dropout"],
            target_modules=adapter_cfg["target_modules"],
            task_type="SEQ_2_SEQ_LM",
        )
    # OFTv2 in PEFT: block-diagonal orthogonal matrices from the Cayley transform,
    # with the inverse replaced by a Neumann series. r=0 means "set by block size".
    return OFTConfig(
        r=0,
        oft_block_size=adapter_cfg["oft_block_size"],
        use_cayley_neumann=True,
        num_cayley_neumann_terms=adapter_cfg["oft_neumann_terms"],
        target_modules=adapter_cfg["target_modules"],
        task_type="SEQ_2_SEQ_LM",
    )


def training_recipe(adapter_cfg, train_cfg):
    """Return settings that differ between PEFT and full-model training."""
    if adapter_cfg["type"] == "full":
        return {
            "learning_rate": float(train_cfg["full_lr"]),
            "optim": train_cfg["full_optim"],
            "gradient_checkpointing": train_cfg["full_gradient_checkpointing"],
            "save_only_model": train_cfg["full_save_only_model"],
            "save_total_limit": train_cfg["full_save_total_limit"],
        }
    return {
        "learning_rate": float(train_cfg["lr"]),
        "optim": "adamw_torch",
        "gradient_checkpointing": False,
        "save_only_model": False,
        "save_total_limit": 2,
    }


class DevChrF(TrainerCallback):
    """After each evaluation, translate the dev set greedily and score it.

    Logs chrF++/BLEU per direction and adds the en->chr chrF++ (or the first direction's) to the
    evaluation metrics as `eval_dev_chrF++`, so Trainer keeps the best checkpoint by it and
    EarlyStoppingCallback stops on it. Must be listed before EarlyStoppingCallback.
    """

    def __init__(self, tokenizer, dev_pairs, directions, max_len, max_new_tokens, batch_size):
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.max_new_tokens = max_new_tokens
        self.batch_size = batch_size
        self.examples_by_direction = {
            direction: make_examples(dev_pairs, [direction]) for direction in directions
        }
        self.select_direction = "en-chr" if "en-chr" in directions else directions[0]
        self.last_step = None
        self.last_value = None

    def on_evaluate(self, args, state, control, model=None, metrics=None, **kw):
        # Trainer calls on_evaluate once per eval dataset; translate once per evaluation step.
        if state.global_step != self.last_step:
            self.last_step = state.global_step
            self.last_value = self._translate_and_log(model, state)
        if metrics is not None:
            metrics[f"eval_{SELECTION_METRIC}"] = self.last_value

    def _translate_and_log(self, model, state):
        was_training = model.training
        model.eval()
        metrics_log = {"train/global_step": state.global_step}
        selected = None
        for direction, examples in self.examples_by_direction.items():
            hypotheses = []
            for batch_start in range(0, len(examples), self.batch_size):
                batch = examples[batch_start : batch_start + self.batch_size]
                encoded_inputs = self.tokenizer(
                    [example["input"] for example in batch],
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=self.max_len,
                ).to(model.device)
                with torch.no_grad():
                    generated_ids = model.generate(
                        **encoded_inputs, max_new_tokens=self.max_new_tokens, num_beams=1
                    )
                hypotheses += self.tokenizer.batch_decode(
                    generated_ids, skip_special_tokens=True
                )
            scores = score(hypotheses, [example["target"] for example in examples])
            for metric_name, metric_value in scores.items():
                metrics_log[f"dev/{direction}/{metric_name}"] = metric_value
            if direction == self.select_direction:
                selected = scores["chrF++"]
        metrics_log[f"dev/{SELECTION_METRIC}"] = selected
        wandb.log(metrics_log)
        model.train(was_training)
        return selected


def main():
    cfg, _ = load_config()
    dataset_cfg = cfg["dataset"]
    adapter_cfg = cfg["adapter"]
    train_cfg = cfg["train"]
    wandb_cfg = cfg["wandb"]

    # Load data and build the training examples.
    data = load_chren(dataset_cfg["data_dir"], dataset_cfg["version"])
    train_pairs = few_shot_subset(data["train"], dataset_cfg["n_train"], cfg["seed"])
    if not train_pairs:
        raise ValueError(
            "dataset.n_train=0 leaves no training data; "
            "use evaluate.py --zero_shot for the untrained model"
        )
    train_examples = make_examples(train_pairs, dataset_cfg["directions"])
    dev_pairs = data["dev"][: dataset_cfg["val_size"]]
    print(
        f"train: {len(train_pairs)} pairs -> {len(train_examples)} examples; "
        f"dev: {len(dev_pairs)} pairs"
    )

    # Seed before creating the adapter so its random initialization is
    # reproducible. Trainer also seeds, but only after the adapter already exists.
    set_seed(cfg["seed"])

    # Load the backbone. PEFT runs freeze it and attach an adapter; full training
    # leaves all backbone parameters trainable.
    tokenizer = AutoTokenizer.from_pretrained(cfg["backbone"])
    model = AutoModelForSeq2SeqLM.from_pretrained(
        cfg["backbone"], dtype=torch.bfloat16, device_map="auto"
    )
    if adapter_cfg["type"] != "full":
        model = get_peft_model(model, adapter_config(adapter_cfg))
        model.print_trainable_parameters()
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in model.parameters())
    if adapter_cfg["type"] == "full":
        print(
            f"trainable params: {n_trainable:,} || all params: {n_total:,} || "
            f"trainable%: {100 * n_trainable / n_total:.4f}"
        )
    recipe = training_recipe(adapter_cfg, train_cfg)

    train_dataset, truncation_fraction = tokenize(
        tokenizer, train_examples, train_cfg["max_len"]
    )
    # The dev loss is logged for diagnostics; checkpoints are chosen by dev chrF++.
    dev_dataset = tokenize(
        tokenizer, make_examples(dev_pairs, dataset_cfg["directions"]), train_cfg["max_len"]
    )[0]

    # Optimizer steps per epoch, computed the way Trainer does.
    steps_per_epoch = math.ceil(
        math.ceil(len(train_dataset) / train_cfg["batch_size"]) / train_cfg["grad_accum"]
    )
    print(
        f"{steps_per_epoch} steps/epoch, up to {train_cfg['max_epochs']} epochs, "
        f"early stopping after {train_cfg['patience']} epochs without improvement"
    )

    args = Seq2SeqTrainingArguments(
        output_dir=train_cfg["output_dir"],
        learning_rate=recipe["learning_rate"],
        weight_decay=float(train_cfg["weight_decay"]),
        label_smoothing_factor=float(train_cfg["label_smoothing"]),
        warmup_steps=float(train_cfg["warmup"]),  # below 1 = fraction of all steps (transformers 5)
        lr_scheduler_type=train_cfg["lr_scheduler"],
        num_train_epochs=train_cfg["max_epochs"],
        per_device_train_batch_size=train_cfg["batch_size"],
        per_device_eval_batch_size=train_cfg["batch_size"],
        gradient_accumulation_steps=train_cfg["grad_accum"],
        bf16=True,
        logging_steps=10,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=recipe["save_total_limit"],
        save_only_model=recipe["save_only_model"],
        load_best_model_at_end=True,
        metric_for_best_model=SELECTION_METRIC,
        greater_is_better=True,
        optim=recipe["optim"],
        gradient_checkpointing=recipe["gradient_checkpointing"],
        # Batch sentences of similar length together to waste less work on padding.
        train_sampling_strategy="group_by_length",
        report_to="wandb",
        run_name=wandb_cfg["run_name"],
        seed=cfg["seed"],
    )

    # Start W&B manually so the complete resolved config is recorded.
    wandb.init(
        project=wandb_cfg["project"],
        entity=wandb_cfg.get("entity"),
        name=wandb_cfg["run_name"],
        job_type="train",
        group=wandb_cfg.get("group"),
        tags=wandb_cfg.get("tags", []) + [adapter_cfg["type"]],
        config=cfg,
    )
    wandb.config.update(
        {
            "adapter_type": adapter_cfg["type"],
            "n_train_pairs": len(train_pairs),
            "n_train_examples": len(train_examples),
            "trainable_params": n_trainable,
            "total_params": n_total,
            "learning_rate": recipe["learning_rate"],
            "optimizer": recipe["optim"],
            "train_truncated_frac": truncation_fraction,
            "steps_per_epoch": steps_per_epoch,
            **git_info(),
        },
        allow_val_change=True,
    )

    trainer = Seq2SeqTrainer(
        model=model,
        args=args,
        train_dataset=train_dataset,
        eval_dataset=dev_dataset,
        data_collator=DataCollatorForSeq2Seq(tokenizer, model=model),
        # DevChrF must come first: it adds the metric EarlyStoppingCallback reads.
        callbacks=[
            DevChrF(
                tokenizer,
                dev_pairs,
                dataset_cfg["directions"],
                train_cfg["max_len"],
                train_cfg["dev_max_new_tokens"],
                train_cfg["dev_batch_size"],
            ),
            EarlyStoppingCallback(early_stopping_patience=train_cfg["patience"]),
        ],
    )
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    start = time.time()
    trainer.train()  # restores the best checkpoint at the end (load_best_model_at_end)
    wall_clock_s = time.time() - start

    # Save the selected best adapter or full model without the Trainer state.
    model.save_pretrained(train_cfg["output_dir"])
    best_step = trainer.state.best_global_step
    summary = {
        "adapter_type": adapter_cfg["type"],
        "trainable_params": n_trainable,
        "total_params": n_total,
        "learning_rate": recipe["learning_rate"],
        "optimizer": recipe["optim"],
        "n_train_pairs": len(train_pairs),
        "best_dev_chrF++": trainer.state.best_metric,
        "best_step": best_step,
        "epochs_to_best": round(best_step / steps_per_epoch, 2) if best_step else None,
        "epochs_run": round(trainer.state.epoch or 0, 2),
        "wall_clock_hours": round(wall_clock_s / 3600, 3),
        "peak_gpu_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)
        if torch.cuda.is_available()
        else None,
    }
    # Table 3 of the report needs these; keep a copy next to the adapter as well.
    with open(os.path.join(train_cfg["output_dir"], "train_summary.json"), "w", encoding="utf8") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps(summary, indent=1))
    wandb.summary.update(summary)
    wandb.finish()


if __name__ == "__main__":
    main()
