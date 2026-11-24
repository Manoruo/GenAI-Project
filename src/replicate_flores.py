"""Replicate a published MADLAD-400 FLORES-200 result (the course requires replicating one prior result).

  python src/replicate_flores.py --config configs/cherokee.yaml --run_name flores-replication
  python src/replicate_flores.py --config configs/cherokee.yaml --run_name flores-replication \
      --pairs eng_Latn-gla_Latn gla_Latn-eng_Latn eng_Latn-mri_Latn mri_Latn-eng_Latn

Published scores: MADLAD-400 paper (Kudugunta et al., 2023), Table 17, BLEU / chrF.
The paper does not state the FLORES split or decoding settings. We use devtest (the split
FLORES-200 results are usually reported on) and the ChrEn evaluation settings from the config
(beam 4, up to 256 new tokens, batch 8). Scores use sacrebleu defaults: BLEU 13a and chrF
(character n-grams only; chrF++ is reported too, for reference).
"""

import json
import os
import tarfile
import tempfile
import urllib.request

import torch
import wandb
from sacrebleu.metrics import BLEU, CHRF
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from config import load_config
from evaluate import translate
from metrics import git_info

FLORES_URL = "https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz"
# MADLAD target-language tags for the FLORES-200 language codes used here.
MADLAD_TAG = {"eng_Latn": "en", "gla_Latn": "gd", "mri_Latn": "mi"}
# Table 17 of the MADLAD-400 paper, columns MT-10.7B and MT-3B: (BLEU, chrF).
PUBLISHED = {
    "google/madlad400-10b-mt": {
        "eng_Latn-gla_Latn": (21.3, 50.2),
        "gla_Latn-eng_Latn": (37.5, 61.6),
        "eng_Latn-mri_Latn": (19.1, 45.2),
        "mri_Latn-eng_Latn": (21.6, 46.8),
    },
    "google/madlad400-3b-mt": {
        "eng_Latn-gla_Latn": (19.7, 48.0),
        "gla_Latn-eng_Latn": (33.4, 58.9),
        "eng_Latn-mri_Latn": (18.6, 44.1),
        "mri_Latn-eng_Latn": (20.8, 45.2),
    },
}


def load_flores(lang, split, data_dir="data/flores200"):
    """Return the FLORES-200 sentences for one language; downloads the archive on first use."""
    path = os.path.join(data_dir, split, f"{lang}.{split}")
    if not os.path.exists(path):
        os.makedirs(data_dir, exist_ok=True)
        archive = os.path.join(data_dir, "flores200_dataset.tar.gz")
        if not os.path.exists(archive):
            # Download beside the destination and rename only after success.
            fd, tmp_path = tempfile.mkstemp(prefix=".flores.", dir=data_dir)
            os.close(fd)
            try:
                urllib.request.urlretrieve(FLORES_URL, tmp_path)
                os.replace(tmp_path, archive)
            finally:
                if os.path.exists(tmp_path):
                    os.unlink(tmp_path)
        # Extract only the one file needed, by its expected name (no other paths from the archive).
        # The official archive stores names with a leading "./".
        wanted = f"flores200_dataset/{split}/{lang}.{split}"
        with tarfile.open(archive) as tar:
            names = set(tar.getnames())
            name = next((n for n in (f"./{wanted}", wanted) if n in names), None)
            if name is None:
                raise FileNotFoundError(f"{wanted} is not in {archive}")
            member = tar.getmember(name)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with tar.extractfile(member) as src, open(path, "wb") as dst:
                dst.write(src.read())
    lines = open(path, encoding="utf8").read().split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    return [line.rstrip("\r") for line in lines]


def main():
    def add_extra_arguments(parser):
        parser.add_argument("--pairs", nargs="+", default=["eng_Latn-gla_Latn"],
                            help=f"source-target FLORES codes; published scores exist for {sorted(PUBLISHED['google/madlad400-10b-mt'])}")
        parser.add_argument("--split", default="devtest", choices=["dev", "devtest"])
        parser.add_argument("--limit", type=int, default=None, help="first N sentences only (smoke test)")

    cfg, args = load_config(add_extra_arguments)
    eval_cfg, wandb_cfg = cfg["eval"], cfg["wandb"]
    published = PUBLISHED.get(cfg["backbone"], {})
    for pair in args.pairs:
        source, target = pair.split("-")
        if source not in MADLAD_TAG or target not in MADLAD_TAG:
            raise ValueError(f"{pair}: add the MADLAD tag for these languages to MADLAD_TAG")

    run = args.run_name
    saved_cfg = {k: v for k, v in cfg.items() if k not in ("adapter", "train", "dataset")}
    wandb.init(
        project=wandb_cfg["project"],
        entity=wandb_cfg.get("entity"),
        name=run,
        job_type="replication",
        group=wandb_cfg.get("group"),
        tags=wandb_cfg.get("tags", []) + ["flores-replication"],
        config={**saved_cfg, "pairs": args.pairs, "split": args.split, "limit": args.limit, **git_info()},
    )

    tokenizer = AutoTokenizer.from_pretrained(cfg["backbone"])
    model = AutoModelForSeq2SeqLM.from_pretrained(
        cfg["backbone"], dtype=torch.bfloat16, device_map="auto"
    )
    model.eval()

    results, rows = {}, []
    for pair in args.pairs:
        source, target = pair.split("-")
        sources = load_flores(source, args.split)[: args.limit]
        references = load_flores(target, args.split)[: args.limit]
        inputs = [f"<2{MADLAD_TAG[target]}> {sentence}" for sentence in sources]
        hypotheses = translate(
            model, tokenizer, inputs, eval_cfg["batch_size"], eval_cfg["num_beams"],
            eval_cfg["max_input_len"], eval_cfg["max_new_tokens"],
        )
        bleu, chrf, chrfpp = BLEU(), CHRF(), CHRF(word_order=2)
        ours = {
            "BLEU": bleu.corpus_score(hypotheses, [references]).score,
            "chrF": chrf.corpus_score(hypotheses, [references]).score,
            "chrF++": chrfpp.corpus_score(hypotheses, [references]).score,
            "n": len(references),
        }
        if pair in published:
            ours["published_BLEU"], ours["published_chrF"] = published[pair]
            ours["delta_BLEU"] = ours["BLEU"] - published[pair][0]
            ours["delta_chrF"] = ours["chrF"] - published[pair][1]
        ours["signatures"] = {"BLEU": str(bleu.get_signature()), "chrF": str(chrf.get_signature())}
        results[pair] = ours
        print(pair, {k: (round(v, 2) if isinstance(v, float) else v) for k, v in ours.items() if k != "signatures"})
        rows += [(pair, s, r, h) for s, r, h in zip(sources, references, hypotheses)]

    os.makedirs("results", exist_ok=True)
    with open(f"results/{run}.json", "w", encoding="utf8") as f:
        json.dump(
            {
                "backbone": cfg["backbone"],
                "split": args.split,
                "metrics": results,
                "outputs": [dict(zip(["pair", "source", "reference", "hypothesis"], row)) for row in rows],
            },
            f, ensure_ascii=False, indent=1,
        )
    wandb.log({f"{pair}/{m}": v for pair, r in results.items() for m, v in r.items()
               if isinstance(v, (int, float))})
    wandb.finish()


if __name__ == "__main__":
    main()
