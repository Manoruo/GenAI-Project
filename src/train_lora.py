"""LoRA fine-tune MADLAD-400 on ChrEn, one adapter for both directions.

  python src/train_lora.py --config configs/cherokee_lora.yaml --run_name n500-s1 --set dataset.n_train=500 seed=1
"""

import math
import torch
import wandb
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    TrainerCallback,
)
from peft import LoraConfig, get_peft_model

from config import load_config
from data import few_shot_subset, load_chren, make_examples
from metrics import git_info, score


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


class DevTranslationMetrics(TrainerCallback):
    """After each evaluation, translate a small dev subset (greedy) and log chrF++/BLEU per direction.
    Loss says little about translation quality; this shows the metric we care about during training.
    """

    def __init__(self, tokenizer, dev_pairs, directions, max_len):
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.examples_by_direction = {
            direction: make_examples(dev_pairs, [direction]) for direction in directions
        }

    def on_evaluate(self, args, state, control, model=None, **kw):
        # Trainer evaluation computes loss; this callback additionally measures
        # actual generated translations on a small fixed dev sample.
        was_training = model.training
        model.eval()
        metrics_log = {"train/global_step": state.global_step}
        for direction, examples in self.examples_by_direction.items():
            hypotheses = []
            for batch_start in range(0, len(examples), 16):
                batch = examples[batch_start : batch_start + 16]
                encoded_inputs = self.tokenizer(
                    [example["input"] for example in batch],
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=self.max_len,
                ).to(model.device)
                with torch.no_grad():
                    generated_ids = model.generate(
                        **encoded_inputs, max_new_tokens=128, num_beams=1
                    )
                hypotheses += self.tokenizer.batch_decode(
                    generated_ids, skip_special_tokens=True
                )
            for metric_name, metric_value in score(
                hypotheses, [example["target"] for example in examples]
            ).items():
                metrics_log[f"dev/{direction}/{metric_name}"] = metric_value
        wandb.log(metrics_log)
        model.train(was_training)


def main():
    cfg, _ = load_config()
    dataset_cfg = cfg["dataset"]
    train_cfg = cfg["train"]
    lora_cfg = cfg["lora"]
    wandb_cfg = cfg["wandb"]

    # Load data and create the bidirectional training examples.
    data = load_chren(dataset_cfg["data_dir"], dataset_cfg["version"])
    train_pairs = few_shot_subset(data["train"], dataset_cfg["n_train"], cfg["seed"])
    train_examples = make_examples(train_pairs, dataset_cfg["directions"])
    dev_pairs = data["dev"][: dataset_cfg["val_size"]]
    print(
        f"train: {len(train_pairs)} pairs -> {len(train_examples)} examples; "
        f"dev: {len(dev_pairs)} pairs"
    )

    # Load the backbone and attach the trainable LoRA adapter.
    # The base model remains frozen; only the LoRA parameters added below train.
    tokenizer = AutoTokenizer.from_pretrained(cfg["backbone"])
    model = AutoModelForSeq2SeqLM.from_pretrained(
        cfg["backbone"], torch_dtype=torch.bfloat16, device_map="auto"
    )
    model = get_peft_model(
        model,
        LoraConfig(
            r=lora_cfg["r"],
            lora_alpha=lora_cfg["alpha"],
            lora_dropout=lora_cfg["dropout"],
            target_modules=lora_cfg["target_modules"],
            task_type="SEQ_2_SEQ_LM",
        ),
    )
    model.print_trainable_parameters()
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

    # Tokenize training and validation data.
    train_dataset, truncation_fraction = tokenize(
        tokenizer, train_examples, train_cfg["max_len"]
    )

    # "all" combines both translation directions and is used to choose the best
    # checkpoint. The direction-specific datasets provide separate diagnostics.
    evaluation_datasets = {
        "all": tokenize(
            tokenizer,
            make_examples(dev_pairs, dataset_cfg["directions"]),
            train_cfg["max_len"],
        )[0]
    }
    for direction in dataset_cfg["directions"]:
        evaluation_datasets[direction] = tokenize(
            tokenizer,
            make_examples(dev_pairs, [direction]),
            train_cfg["max_len"],
        )[0]

    # Calculate the number of epochs needed for the requested minimum step count.
    # Gradient accumulation makes several smaller batches behave like one larger
    # effective batch without requiring all examples to fit in memory at once.
    effective_batch_size = train_cfg["batch_size"] * train_cfg["grad_accum"]
    steps_per_epoch = math.ceil(len(train_dataset) / effective_batch_size)
    epochs = max(
        train_cfg["epochs"],
        math.ceil(train_cfg["min_steps"] / steps_per_epoch),
    )
    print(
        f"{steps_per_epoch} steps/epoch -> {epochs} epochs ({epochs * steps_per_epoch} steps)"
    )

    # Configure evaluation, checkpointing, scheduling, and W&B reporting.
    # Save checkpoints at evaluation intervals so Trainer can restore the one
    # with the lowest combined dev loss after training finishes.
    args = Seq2SeqTrainingArguments(
        output_dir=train_cfg["output_dir"],
        learning_rate=float(train_cfg["lr"]),
        num_train_epochs=epochs,
        per_device_train_batch_size=train_cfg["batch_size"],
        per_device_eval_batch_size=train_cfg["batch_size"],
        gradient_accumulation_steps=train_cfg["grad_accum"],
        bf16=True,
        logging_steps=10,
        evaluation_strategy="steps",
        eval_steps=train_cfg["eval_steps"],
        save_strategy="steps",
        save_steps=train_cfg["eval_steps"],
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_all_loss",
        greater_is_better=False,
        warmup_ratio=0.05,
        lr_scheduler_type="cosine",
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
        tags=wandb_cfg.get("tags", []),
        config=cfg,
    )
    # Flat numeric fields so runs can be grouped/plotted in the wandb UI (e.g. chrF++ vs n_train_pairs).
    wandb.config.update(
        {
            "n_train_pairs": len(train_pairs),
            "n_train_examples": len(train_examples),
            "trainable_params": n_trainable,
            "train_truncated_frac": truncation_fraction,
            "epochs_run": epochs,
            "steps_per_epoch": steps_per_epoch,
            **git_info(),
        },
        allow_val_change=True,
    )
    # Add optional generated-translation metrics during Trainer evaluation.
    callbacks = []
    if train_cfg.get("dev_metric_n", 0):
        callbacks.append(
            DevTranslationMetrics(
                tokenizer,
                data["dev"][: train_cfg["dev_metric_n"]],
                dataset_cfg["directions"],
                train_cfg["max_len"],
            )
        )
    # Train, restore the best checkpoint, and save the adapter weights.
    trainer = Seq2SeqTrainer(
        model=model,
        args=args,
        train_dataset=train_dataset,
        eval_dataset=evaluation_datasets,
        data_collator=DataCollatorForSeq2Seq(tokenizer, model=model),
        callbacks=callbacks,
    )
    trainer.train()
    # Save the selected best adapter weights without the full Trainer state.
    model.save_pretrained(train_cfg["output_dir"])
    wandb.summary["best_step"] = trainer.state.best_global_step
    wandb.summary["best_eval_all_loss"] = trainer.state.best_metric
    wandb.finish()


if __name__ == "__main__":
    main()
