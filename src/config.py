"""Config loading with command-line overrides, e.g. --set dataset.n_train=500 lora.r=64."""

import argparse
import os
import yaml

ATTN = ["q", "k", "v", "o"]  # T5-style attention projections (MADLAD)
FFN = ["wi_0", "wi_1", "wo"]  # T5 v1.1 gated feed-forward


def _set_nested(cfg, dotted_key, value):
    # Turn an override such as "lora.r=64" into nested dictionary updates.
    keys = dotted_key.split(".")
    for key in keys[:-1]:
        cfg = cfg.setdefault(key, {})
    cfg[keys[-1]] = value


def load_config(extra_args=None):
    # Both training and evaluation use this loader so they resolve run-specific
    # paths and command-line overrides in exactly the same way.
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument(
        "--run_name",
        required=True,
        help="name of this run; the adapter is saved to / loaded from outputs/<run_name>",
    )
    parser.add_argument(
        "--set",
        nargs="*",
        default=[],
        metavar="KEY=VALUE",
        help="override config values, e.g. dataset.n_train=500 seed=1 lora.r=64",
    )
    if extra_args:
        extra_args(parser)
    # Parse the config path, run name, and optional overrides.
    args = parser.parse_args()
    with open(args.config, encoding="utf8") as f:
        cfg = yaml.safe_load(f)

    # Apply command-line overrides such as dataset.n_train=500.
    for override in args.set:
        dotted_key, raw_value = override.split("=", 1)
        _set_nested(cfg, dotted_key, yaml.safe_load(raw_value))

    # Add run-specific paths and validate experiment settings.
    cfg["wandb"]["run_name"] = args.run_name
    # Adapters are stored under a run-specific directory, preventing different
    # experiments from accidentally sharing checkpoints.
    cfg["train"]["output_dir"] = f"outputs/{args.run_name}"
    if not args.run_name or os.path.basename(args.run_name) != args.run_name:
        raise ValueError(
            "run_name must be a non-empty directory name without path separators"
        )
    if cfg["lora"]["target"] not in ("attn", "attn_ffn"):
        raise ValueError("lora.target must be 'attn' or 'attn_ffn'")
    n_train = cfg["dataset"].get("n_train")
    if n_train is not None and (not isinstance(n_train, int) or n_train < 0):
        raise ValueError("dataset.n_train must be a non-negative integer or null")
    directions = cfg["dataset"].get("directions", [])
    if not directions or any(
        direction not in ("en-chr", "chr-en") for direction in directions
    ):
        raise ValueError(
            "dataset.directions must contain only 'en-chr' and/or 'chr-en'"
        )
    # Translate the experiment-level target choice into the actual MADLAD module
    # names expected by PEFT.
    cfg["lora"]["target_modules"] = ATTN + (
        FFN if cfg["lora"]["target"] == "attn_ffn" else []
    )
    return cfg, args
