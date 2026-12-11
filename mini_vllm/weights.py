"""Strict loading of a local Transformers checkpoint, with optional exact aliases."""

import json
from pathlib import Path
import re

from safetensors import safe_open


def _exact_renames(model_dir, aliases):
    root = Path(model_dir)
    index = root / "model.safetensors.index.json"
    if index.exists():
        names = set(json.loads(index.read_text(encoding="utf-8"))["weight_map"])
    else:
        with safe_open(root / "model.safetensors", framework="pt") as snapshot:
            names = set(snapshot.keys())

    missing = aliases.keys() - names
    if missing:
        raise ValueError(f"missing checkpoint keys in weight_aliases: {sorted(missing)}")
    targets = {}
    for name in sorted(names):
        target = aliases.get(name, name)
        if target in targets:
            raise ValueError(f"{targets[target]} and {name} both map to {target}")
        if target != name and target in aliases:
            raise ValueError(f"chained weight aliases are unsupported: {name} -> {target}")
        targets[target] = name
    return {f"^{re.escape(name)}$": target for name, target in aliases.items()}


def load_weights(model_class, model_dir, config, device=None, aliases=None):
    options = {}
    if device is not None:
        options["device_map"] = {"": device}
    if aliases:
        options["key_mapping"] = _exact_renames(model_dir, aliases)
    model, report = model_class.from_pretrained(
        model_dir, config=config, dtype="auto", local_files_only=True,
        # Collect named shape errors; reject the provisional model below.
        output_loading_info=True, ignore_mismatched_sizes=True, **options,
    )
    problems = [f"{field}: {sorted(items)}" for field, items in report.items() if items]
    if problems:
        raise ValueError("checkpoint does not match model: " + "; ".join(problems))
    return model.eval()
