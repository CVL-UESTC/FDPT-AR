"""Checkpoint helpers shared by GigaTok FD training and sampling."""

from __future__ import annotations

from collections import OrderedDict
from typing import Any

import torch


def trusted_torch_load(path: str) -> Any:
    """Load a user-selected local checkpoint across PyTorch 2.x versions."""
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def _strip_common_prefixes(state: dict[str, torch.Tensor]) -> OrderedDict:
    prefixes = ("module.", "_orig_mod.")
    result = OrderedDict()
    for key, value in state.items():
        changed = True
        while changed:
            changed = False
            for prefix in prefixes:
                if key.startswith(prefix):
                    key = key[len(prefix):]
                    changed = True
        result[key] = value
    return result


def extract_gpt_state(checkpoint: Any, weight_key: str = "auto") -> OrderedDict:
    """Extract a GPT state dict from released, DDP, FSDP, or FD checkpoints."""
    if weight_key != "auto":
        if not isinstance(checkpoint, dict) or weight_key not in checkpoint:
            raise KeyError(f"Checkpoint has no requested GPT weight key '{weight_key}'")
        state = checkpoint[weight_key]
    elif isinstance(checkpoint, dict):
        state = None
        for key in ("model", "module", "state_dict"):
            value = checkpoint.get(key)
            if isinstance(value, dict):
                state = value
                break
        if state is None and all(torch.is_tensor(value) for value in checkpoint.values()):
            state = checkpoint
        if state is None:
            raise KeyError("Could not find GPT weights under model/module/state_dict")
    else:
        raise TypeError(f"Unsupported GPT checkpoint type: {type(checkpoint)!r}")
    return _strip_common_prefixes(state)


def extract_tokenizer_state(checkpoint: Any, weight_key: str = "auto") -> OrderedDict:
    """Extract tokenizer weights, preferring the released EMA weights."""
    if weight_key != "auto":
        if not isinstance(checkpoint, dict) or weight_key not in checkpoint:
            raise KeyError(f"Checkpoint has no requested tokenizer weight key '{weight_key}'")
        state = checkpoint[weight_key]
    elif isinstance(checkpoint, dict):
        state = None
        for key in ("ema", "model", "state_dict", "module"):
            value = checkpoint.get(key)
            if isinstance(value, dict):
                state = value
                break
        if state is None and all(torch.is_tensor(value) for value in checkpoint.values()):
            state = checkpoint
        if state is None:
            raise KeyError("Could not find tokenizer weights under ema/model/state_dict/module")
    else:
        raise TypeError(f"Unsupported tokenizer checkpoint type: {type(checkpoint)!r}")
    return _strip_common_prefixes(state)


def load_state_strict(module: torch.nn.Module, state: dict, label: str) -> None:
    """Load weights strictly and report a concise, actionable mismatch."""
    try:
        module.load_state_dict(state, strict=True)
    except RuntimeError as error:
        raise RuntimeError(
            f"{label} checkpoint does not match the selected architecture flags/config. "
            "Check --gpt-model, --rope, --adaLN, --simple-adaLN, --qk-norm, "
            "and --tok-config. Original error:\n"
            f"{error}"
        ) from error
