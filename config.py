#!/usr/bin/env python3

"""
The project's single settings file, args.yaml (codebase root), and how a
script reads its section from it.

args.yaml has three parts:
    selected_model   the models cache_data.py and probe.py run: one name or
                     a list (run in turn), each a family of MODEL_FAMILIES
                     (DiT, videomae, vjepa1) or a DiT model of DIT_MODELS
                     (CogVideoX-2b, Video-repa-2b), any case. A DiT model
                     selects the DiT family with that model; DiT itself
                     selects every DiT model.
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
DIT_FAMILY = "DiT"
MODEL_FAMILIES = (DIT_FAMILY, "videomae", "vjepa1")
COMMON_SECTIONS = ("preprocess_physion", "cache_data", "probe")

# The DiT models (models.DiTs.utils loads them). VideoREPA-2b is CogVideoX-2b
# with a fine-tuned transformer.
COGVIDEOX_2B = "CogVideoX-2b"
VIDEO_REPA_2B = "Video-repa-2b"
DIT_MODELS = (COGVIDEOX_2B, VIDEO_REPA_2B)

# Key of the DiT noise modes (probe.data, DiT.cache_data); mode is the older
# name, still read when noise_modes is absent.
NOISE_MODES_KEY = "noise_modes"
LEGACY_MODE_KEY = "mode"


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

    raise ValueError(f"{name!r} is not a model family; choose from {MODEL_FAMILIES}.")


def resolve_dit_model(name: Any) -> str:
    """The DIT_MODELS entry matching name, case-insensitively."""
    for model in DIT_MODELS:
        if str(name).strip().lower() == model.lower():
            return model

    raise ValueError(f"DiT model must be one of {DIT_MODELS}, got {name!r}.")


def selected_runs(
    path: Union[str, Path] = ARGS_PATH, args: Optional[Dict[str, Any]] = None
) -> Dict[str, List[str]]:
    """
    {family: its DiT models ([] for an encoder)} of selected_model, families
    in the order first named. Each entry is a family or a DiT model; DiT
    itself selects every DIT_MODELS entry. Duplicates are dropped.
    """
    args = load_args(path) if args is None else args
    value = args.get(SELECTED_MODEL_KEY)
    choices = [*MODEL_FAMILIES, *DIT_MODELS]

    if not value:
        raise ValueError(f"Set {SELECTED_MODEL_KEY} in {path} to one of {choices} or a list.")

    runs: Dict[str, List[str]] = {}

    for name in value if isinstance(value, (list, tuple)) else [value]:
        try:
            family, models = resolve_family(name), None
        except ValueError:
            try:
                family, models = DIT_FAMILY, [resolve_dit_model(name)]
            except ValueError:
                raise ValueError(
                    f"{SELECTED_MODEL_KEY} entries must be one of {choices} (any case), "
                    f"got {name!r}."
                ) from None

        if family == DIT_FAMILY and models is None:
            models = list(DIT_MODELS)

        selected = runs.setdefault(family, [])
        selected.extend(model for model in models or [] if model not in selected)

    return runs


def selected_models(
    path: Union[str, Path] = ARGS_PATH, args: Optional[Dict[str, Any]] = None
) -> List[str]:
    """The families selected_model names, deduplicated, in the given order."""
    return list(selected_runs(path, args))


def selected_dit_models(
    path: Union[str, Path] = ARGS_PATH, args: Optional[Dict[str, Any]] = None
) -> List[str]:
    """The DiT models selected_model names, in order ([] without DiT)."""
    return selected_runs(path, args).get(DIT_FAMILY, [])


def noise_modes(settings: Dict[str, Any]) -> Any:
    """
    Pop the DiT noise modes from a settings mapping: noise_modes, else the
    older mode key (both removed). None when neither is set.
    """
    modes = settings.pop(NOISE_MODES_KEY, None)
    legacy = settings.pop(LEGACY_MODE_KEY, None)

    return legacy if modes is None else modes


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
