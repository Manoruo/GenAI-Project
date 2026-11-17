"""Config loading with command-line overrides, e.g. --set dataset.n_train=500 lora.r=64."""
import argparse
import yaml

ATTN = ["q", "k", "v", "o"]          # T5-style attention projections (MADLAD)
FFN = ["wi_0", "wi_1", "wo"]         # T5 v1.1 gated feed-forward


def _set(cfg, dotted, value):
    keys = dotted.split(".")
    for k in keys[:-1]:
        cfg = cfg.setdefault(k, {})
    cfg[keys[-1]] = value


def load_config(extra_args=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--run_name", required=True,
                    help="name of this run; the adapter is saved to / loaded from outputs/<run_name>")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                    help="override config values, e.g. dataset.n_train=500 seed=1 lora.r=64")
    if extra_args:
        extra_args(ap)
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    for item in args.set:
        key, val = item.split("=", 1)
        _set(cfg, key, yaml.safe_load(val))   # yaml parses ints/floats/null/lists

    cfg["wandb"]["run_name"] = args.run_name
    cfg["train"]["output_dir"] = f"outputs/{args.run_name}"
    cfg["lora"]["target_modules"] = ATTN + (FFN if cfg["lora"]["target"] == "attn_ffn" else [])
    return cfg, args
