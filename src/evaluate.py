"""Evaluate on ChrEn test sets (in-domain and out-of-domain), both directions.

  python src/evaluate.py --config configs/cherokee_lora.yaml --run_name zero-shot --zero_shot
  python src/evaluate.py --config configs/cherokee_lora.yaml --run_name n500-s1   # loads outputs/n500-s1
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


def translate(model, tok, inputs, bs, beams, max_new):
    order = sorted(range(len(inputs)), key=lambda i: len(inputs[i]))   # length-sorted batches are faster
    hyps = [None] * len(inputs)
    for s in range(0, len(order), bs):
        idx = order[s:s + bs]
        enc = tok([inputs[i] for i in idx], return_tensors="pt", padding=True,
                  truncation=True, max_length=256).to(model.device)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=max_new, num_beams=beams)
        for i, h in zip(idx, tok.batch_decode(out, skip_special_tokens=True)):
            hyps[i] = h
    return hyps


def main():
    def extra(ap):
        ap.add_argument("--zero_shot", action="store_true")
    cfg, args = load_config(extra)
    d, e, w = cfg["dataset"], cfg["eval"], cfg["wandb"]
    mode = "zero_shot" if args.zero_shot else "adapter"
    # Zero-shot uses the plain base model: don't record LoRA/training settings that were never applied.
    saved_cfg = {k: v for k, v in cfg.items() if not (args.zero_shot and k in ("lora", "train"))}
    run = f"{args.run_name}-eval"

    tok = AutoTokenizer.from_pretrained(cfg["backbone"])
    model = AutoModelForSeq2SeqLM.from_pretrained(cfg["backbone"], torch_dtype=torch.bfloat16, device_map="auto")
    if not args.zero_shot:
        model = PeftModel.from_pretrained(model, cfg["train"]["output_dir"])
    model.eval()

    data = load_chren(d["data_dir"], d["version"])
    results, rows = {}, []
    for split in e["sets"]:
        for direction in d["directions"]:
            ex = make_examples(data[split], [direction])
            hyps = translate(model, tok, [x["input"] for x in ex], e["batch_size"], e["num_beams"], e["max_new_tokens"])
            key = f"{split}/{direction}"
            results[key] = {**score(hyps, [x["target"] for x in ex]), "n": len(ex)}
            print(key, results[key])
            rows += [(key, x["source"], x["target"], h) for x, h in zip(ex, hyps)]

    os.makedirs("results", exist_ok=True)
    with open(f"results/{run}.json", "w", encoding="utf8") as f:
        json.dump({"mode": mode, "config": saved_cfg, "metrics": results,
                   "outputs": [dict(zip(["set_direction", "source", "reference", "hypothesis"], r)) for r in rows]},
                  f, ensure_ascii=False, indent=1)

    # Log to the same wandb project so teammates see baselines next to training runs.
    wandb.init(project=w["project"], entity=w.get("entity"), name=run, job_type="eval",
               group=w.get("group"), tags=w.get("tags", []) + [mode], config=saved_cfg)
    n_pairs = 0 if args.zero_shot else min(d["n_train"] or len(data["train"]), len(data["train"]))
    wandb.config.update({"mode": mode, "n_train_pairs": n_pairs, **git_info()}, allow_val_change=True)
    wandb.log({f"{k}/{m}": v for k, r in results.items() for m, v in r.items() if m != "n"})
    table = wandb.Table(columns=["set/direction", "source", "reference", "hypothesis"])
    seen = {}
    for r in rows:                       # first 25 examples of each (set, direction)
        seen[r[0]] = seen.get(r[0], 0) + 1
        if seen[r[0]] <= 25:
            table.add_data(*r)
    wandb.log({"examples": table})
    wandb.finish()


if __name__ == "__main__":
    main()
