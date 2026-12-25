#!/usr/bin/env python3

"""
The project's single settings file, args.yaml (codebase root), and how a
script reads its section from it.

args.yaml has three parts:
    selected_model   the model family cache_data.py and probe.py run: one of
                     MODEL_FAMILIES, or a list of them (run in turn).
    common sections  COMMON_SECTIONS (preprocess_physion, cache_data, probe):
                     the settings every model shares.
    model sections   one per family (DiT, videomae, vjepa1). Each holds the
                     sections only that family has (DiT: inference, recon,
                     get_activations, seed_probe; encoders: model,
                     get_activations) and, under a common section's name,
                     the settings that differ from the common one.

section(name, family) is the common section `name` deep-merged with
<family>.<name> (family values win; nested mappings merge key by key).
"""

import copy
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import yaml


ARGS_PATH = Path(__file__).resolve().with_name("args.yaml")

SELECTED_MODEL_KEY = "selected_model"
MODEL_FAMILIES = ("DiT", "videomae", "vjepa1")
COMMON_SECTIONS = ("preprocess_physion", "cache_data", "probe")


def load_args(path: Union[str, Path] = ARGS_PATH) -> Dict[str, Any]:
    """args.yaml as a mapping."""
    with open(path, "r", encoding="utf-8") as file:
        data = yaml.safe_load(file)

    if data is None:
        return {}

    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a YAML mapping.")

    return data


def resolve_family(name: Any) -> str:
    """The MODEL_FAMILIES entry matching name, case-insensitively."""
    for family in MODEL_FAMILIES:
        if str(name).strip().lower() == family.lower():
            return family

    raise ValueError(f"{SELECTED_MODEL_KEY} must name one of {MODEL_FAMILIES}, got {name!r}.")


def selected_models(
    path: Union[str, Path] = ARGS_PATH, args: Optional[Dict[str, Any]] = None
) -> List[str]:
    """The families selected_model names, deduplicated, in the given order."""
    args = load_args(path) if args is None else args
    value = args.get(SELECTED_MODEL_KEY)

    if not value:
        raise ValueError(f"Set {SELECTED_MODEL_KEY} in {path} to one of {MODEL_FAMILIES}.")

    values = value if isinstance(value, (list, tuple)) else [value]

    return list(dict.fromkeys(resolve_family(name) for name in values))


def deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """A copy of base with override's keys on top; nested mappings merge."""
    merged = copy.deepcopy(base)

    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)

    return merged


def section(
    name: str,
    family: Optional[str] = None,
    path: Union[str, Path] = ARGS_PATH,
    args: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Settings of section name for a model family: the common section (only
    for COMMON_SECTIONS) deep-merged with <family>.<name>. Without family,
    just the common section.
    """
    args = load_args(path) if args is None else args
    common = args.get(name) if name in COMMON_SECTIONS else None
    settings = dict(common or {})

    if family is not None:
        family = resolve_family(family)
        family_args = args.get(family) or {}

        if not isinstance(family_args, dict):
            raise ValueError(f"{family} in {path} must be a mapping of sections.")

        settings = deep_merge(settings, family_args.get(name) or {})

    return settings
