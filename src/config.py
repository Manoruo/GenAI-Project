"""Config loading with command-line overrides, e.g. --set adapter.type=oft dataset.n_train=1164."""

import argparse
import os
import yaml

TRAINING_METHODS = ("lora", "oft", "full")
# T5-style module names in MADLAD: attention q, k, v, o; gated feed-forward wi_0, wi_1, wo.
T5_MODULES = {"q", "k", "v", "o", "wi_0", "wi_1", "wo"}


def _set_nested(cfg, dotted_key, value):
    # Turn an override such as "adapter.lora_r=16" into nested dictionary updates.
    keys = dotted_key.split(".")
    for key in keys[:-1]:
        cfg = cfg.setdefault(key, {})
    cfg[keys[-1]] = value


def load_config(extra_args=None):
    # Training, evaluation, and replication use this loader so they resolve
    # run-specific paths and command-line overrides in exactly the same way.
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
        help="override config values, e.g. adapter.type=oft dataset.n_train=1164 seed=1",
    )
    if extra_args:
        extra_args(parser)
    # Parse the config path, run name, and optional overrides.
    args = parser.parse_args()
    with open(args.config, encoding="utf8") as f:
        cfg = yaml.safe_load(f)

    # Apply command-line overrides such as dataset.n_train=1164.
    for override in args.set:
        dotted_key, raw_value = override.split("=", 1)
        _set_nested(cfg, dotted_key, yaml.safe_load(raw_value))

    # Add run-specific paths and validate experiment settings.
    if not args.run_name or os.path.basename(args.run_name) != args.run_name:
        raise ValueError(
            "run_name must be a non-empty directory name without path separators"
        )
    cfg["wandb"]["run_name"] = args.run_name
    # Adapters are stored under a run-specific directory, preventing different
    # experiments from accidentally sharing checkpoints.
    cfg["train"]["output_dir"] = f"outputs/{args.run_name}"

    adapter = cfg["adapter"]
    if adapter["type"] not in TRAINING_METHODS:
        raise ValueError(f"adapter.type must be one of {TRAINING_METHODS}")
    modules = adapter.get("target_modules") or []
    # Full fine-tuning updates the backbone directly and therefore has no target modules.
    if adapter["type"] != "full" and (not modules or set(modules) - T5_MODULES):
        raise ValueError(
            "adapter.target_modules must be a non-empty subset of "
            f"{sorted(T5_MODULES)}"
        )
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
    return cfg, args
