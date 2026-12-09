"""Evaluate on ChrEn test sets (in-domain and out-of-domain), both directions.

  python src/evaluate.py --config configs/cherokee.yaml --run_name zero-shot --zero_shot
  python src/evaluate.py --config configs/cherokee.yaml --run_name oft-full   # loads outputs/oft-full (LoRA or OFT)
Reports chrF++ (primary) and BLEU (sacreBLEU, default 13a tokenization) per (set, direction).
"""

import json
import os
import torch
import wandb
from peft import PeftModel
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from config import load_config
from data import load_chren, make_examples
from metrics import git_info, score


def translate(
    model, tokenizer, inputs, batch_size, num_beams, max_input_len, max_new_tokens
):
    # Sort only for batching efficiency, then put hypotheses back in original
    # order so each output still aligns with its reference sentence.
    # Group similarly sized inputs together to reduce padding within each batch.
    sorted_indices = sorted(range(len(inputs)), key=lambda i: len(inputs[i]))
    hypotheses = [None] * len(inputs)
    for batch_start in range(0, len(sorted_indices), batch_size):
        batch_indices = sorted_indices[batch_start : batch_start + batch_size]
        encoded_inputs = tokenizer(
            [inputs[i] for i in batch_indices],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_input_len,
        ).to(model.device)
        with torch.no_grad():
            generated_ids = model.generate(
                **encoded_inputs,
                max_new_tokens=max_new_tokens,
                num_beams=num_beams,
            )
        decoded_hypotheses = tokenizer.batch_decode(
            generated_ids, skip_special_tokens=True
        )
        for index, hypothesis in zip(batch_indices, decoded_hypotheses):
            hypotheses[index] = hypothesis
    return hypotheses


def main():
    def add_extra_arguments(parser):
        parser.add_argument("--zero_shot", action="store_true")

    cfg, args = load_config(add_extra_arguments)
    dataset_cfg = cfg["dataset"]
    eval_cfg = cfg["eval"]
    wandb_cfg = cfg["wandb"]
    mode = (
        "zero_shot"
        if args.zero_shot
        else ("full" if cfg["adapter"]["type"] == "full" else "adapter")
    )
    # Zero-shot uses the plain base model: don't record adapter/training settings that were never applied.
    saved_cfg = {
        k: v for k, v in cfg.items() if not (args.zero_shot and k in ("adapter", "train"))
    }
    run = f"{args.run_name}-eval"
    data = load_chren(dataset_cfg["data_dir"], dataset_cfg["version"])

    # Start W&B before loading the model, so the run's runtime covers model
    # loading and translation rather than only the final upload.
    wandb.init(
        project=wandb_cfg["project"],
        entity=wandb_cfg.get("entity"),
        name=run,
        job_type="eval",
        group=wandb_cfg.get("group"),
        tags=wandb_cfg.get("tags", []) + [mode],
        config=saved_cfg,
    )
    if args.zero_shot:
        n_pairs = 0
    elif dataset_cfg["n_train"] is None:
        n_pairs = len(data["train"])
    else:
        n_pairs = min(dataset_cfg["n_train"], len(data["train"]))
    wandb.config.update(
        {"mode": mode, "n_train_pairs": n_pairs, **git_info()}, allow_val_change=True
    )

    # A fully fine-tuned run is a complete checkpoint. Adapter evaluation loads
    # the frozen backbone first and adds LoRA/OFT weights on top.
    tokenizer = AutoTokenizer.from_pretrained(cfg["backbone"])
    model_path = (
        cfg["train"]["output_dir"]
        if not args.zero_shot and cfg["adapter"]["type"] == "full"
        else cfg["backbone"]
    )
    model = AutoModelForSeq2SeqLM.from_pretrained(
        model_path, dtype=torch.bfloat16, device_map="auto"
    )
    if not args.zero_shot and cfg["adapter"]["type"] != "full":
        model = PeftModel.from_pretrained(model, cfg["train"]["output_dir"])
    model.eval()

    # Generate translations for each split and direction.
    results, rows = {}, []
    for split in eval_cfg["sets"]:
        for direction in dataset_cfg["directions"]:
            examples = make_examples(data[split], [direction])
            hypotheses = translate(
                model,
                tokenizer,
                [example["input"] for example in examples],
                eval_cfg["batch_size"],
                eval_cfg["num_beams"],
                eval_cfg["max_input_len"],  # 256, as in the zero-shot run
                eval_cfg["max_new_tokens"],
            )
            key = f"{split}/{direction}"
            results[key] = {
                **score(hypotheses, [example["target"] for example in examples]),
                "n": len(examples),
            }
            print(key, results[key])
            rows += [
                (key, example["source"], example["target"], hypothesis)
                for example, hypothesis in zip(examples, hypotheses)
            ]

    # Save metrics and sentence-level outputs for later analysis.
    os.makedirs("results", exist_ok=True)
    with open(f"results/{run}.json", "w", encoding="utf8") as f:
        json.dump(
            {
                "mode": mode,
                "config": saved_cfg,
                "metrics": results,
                "outputs": [
                    dict(
                        zip(
                            ["set_direction", "source", "reference", "hypothesis"],
                            output_row,
                        )
                    )
                    for output_row in rows
                ],
            },
            f,
            ensure_ascii=False,
            indent=1,
        )

    # Log aggregate metrics and a small qualitative sample to W&B.
    wandb.log(
        {f"{k}/{m}": v for k, r in results.items() for m, v in r.items() if m != "n"}
    )
    table = wandb.Table(columns=["set/direction", "source", "reference", "hypothesis"])
    seen = {}
    # Keep W&B tables small enough to browse while retaining qualitative samples
    # from every evaluation split and translation direction.
    for row in rows:
        split_direction = row[0]
        seen[split_direction] = seen.get(split_direction, 0) + 1
        if seen[split_direction] <= 25:
            table.add_data(*row)
    wandb.log({"examples": table})
    wandb.finish()


if __name__ == "__main__":
    main()
