# Copyright 2025 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Model zoo factory, freeze-spec, compatibility, and checkpoint utilities."""

import logging
from collections.abc import Mapping
from pathlib import Path

import torch
from torch import nn

from openhydronet.model.datautils.validate_samples import (
    normalize_nan_handling_method,
    validate_model_nan_handling,
)
from openhydronet.model.modelzoo.basemodel import (
    BaseModel,
    validate_local_static_attributes_support,
)
from openhydronet.model.modelzoo.handoff_forecast_lstm import (
    HandoffForecastLSTM,
)
from openhydronet.model.modelzoo.mean_embedding_forecast_lstm import (
    MeanEmbeddingForecastLSTM,
)
from openhydronet.model.utils import safe_torch_load
from openhydronet.model.utils.config import Config

__all__ = [
    'MODEL_REGISTRY',
    'BaseModel',
    'HandoffForecastLSTM',
    'MeanEmbeddingForecastLSTM',
    'apply_finetune_freeze_spec',
    'get_model',
    'get_model_class',
    'load_model_weights',
    'validate_local_static_attributes_support',
    'validate_model_config_compatibility',
]

LOGGER = logging.getLogger(__name__)

MODEL_REGISTRY: dict[str, type[BaseModel]] = {
    'handoff_forecast_lstm': HandoffForecastLSTM,
    'mean_embedding_forecast_lstm': MeanEmbeddingForecastLSTM,
}

_DYNAMIC_FORCING_EMBEDDING_GROUPS: frozenset[str] = frozenset(
    {
        'hindcast_embeddings_fc',
        'forecast_embeddings_fc',
        'shared_embeddings_fc',
    }
)


def get_model_class(model_or_cfg: str | Config) -> type[BaseModel]:
    """Resolve a model name or ``Config`` to its ``BaseModel`` subclass.

    Parameters
    ----------
    model_or_cfg : str | Config
        Name of the model architecture (case-insensitive) or run configuration.

    Returns
    -------
    type[BaseModel]
        The registered ``BaseModel`` subclass.
    """
    model_name = (
        model_or_cfg.model
        if isinstance(model_or_cfg, Config)
        else model_or_cfg
    )
    key = model_name.strip().lower()
    model_cls = MODEL_REGISTRY.get(key)
    if model_cls is None:
        raise NotImplementedError(
            f'Unknown model {model_name!r}. Supported models: '
            f'{sorted(MODEL_REGISTRY)}.'
        )
    return model_cls


def get_model(cfg: Config) -> nn.Module:
    """Get model object, depending on the run configuration.

    Parameters
    ----------
    cfg : Config
        The run configuration.

    Returns
    -------
    nn.Module
        A new model instance of the type specified in the config.
    """
    model_cls = get_model_class(cfg)
    validate_local_static_attributes_support(cfg, model_cls)
    model = model_cls(cfg=cfg)

    if cfg.compile:
        return torch.compile(model, mode='max-autotune')
    return model


def validate_model_config_compatibility(
    cfg: Config, model_or_cls: object | None = None
) -> None:
    """Validate that ``model_or_cls`` supports configured statics & NaNs."""
    needs_nan_check = normalize_nan_handling_method(
        cfg.nan_handling_method
    ) not in (None, 'none')
    if model_or_cls is None:
        if not cfg.local_static_attributes and not needs_nan_check:
            return
        model_or_cls = get_model_class(cfg)
    validate_local_static_attributes_support(cfg, model_or_cls)
    if needs_nan_check:
        validate_model_nan_handling(model_or_cls, cfg.nan_handling_method)


def _unfreeze_module(
    group_obj: nn.Module,
    module_group: str,
    module_parts: object,
) -> list[str]:
    """Validate and unfreeze a single module or product-embedding group."""
    if isinstance(module_parts, bool):
        if module_parts:
            group_obj.requires_grad_(requires_grad=True)
            return [module_group]
        return []
    if not isinstance(group_obj, nn.ModuleDict):
        raise ValueError(  # noqa: TRY004
            f'Invalid value {module_parts!r} for {module_group!r} in '
            f"'finetune_modules': {module_group!r} is a single module, so "
            f'set it to true/false (or list {module_group!r} directly '
            'when using list syntax).'
        )
    if isinstance(module_parts, str):
        parts_list = [module_parts]
    elif isinstance(module_parts, (list, tuple)) and all(
        isinstance(p, str) for p in module_parts
    ):
        parts_list = list(module_parts)
    else:
        raise ValueError(
            f'Invalid value {module_parts!r} for product-embedding group '
            f"{module_group!r} in 'finetune_modules': expected true/false, "
            f'a product name, or a list of product names '
            f'(available: {list(group_obj.keys())}).'
        )
    unfrozen: list[str] = []
    for part in parts_list:
        if part not in group_obj:
            raise KeyError(
                f"Submodule '{part}' not found in '{module_group}'. "
                f'Available keys: {list(group_obj.keys())}'
            )
        group_obj[part].requires_grad_(requires_grad=True)
        unfrozen.append(f'{module_group}.{part}')
    return unfrozen


def apply_finetune_freeze_spec(
    model: nn.Module,
    finetune_modules: str | list[str] | tuple[str, ...] | Mapping[str, object],
    *,
    unknown_exc: type[Exception] = ValueError,
) -> list[str]:
    """Freeze all weights except those selected by ``finetune_modules``.

    Unwraps ``torch.compile`` wrappers (``_orig_mod``), enforces that every
    freshly initialized dynamic embedding is unfrozen and at least one
    parameter remains trainable, and returns the ordered list of unfrozen
    module/submodule names.
    """
    target_model = getattr(model, '_orig_mod', model)
    target_model.requires_grad_(requires_grad=False)

    available_modules = set(target_model.module_parts)
    if isinstance(finetune_modules, str):
        module_specs: dict[str, object] = {finetune_modules: True}
    elif isinstance(finetune_modules, (list, tuple)):
        module_specs = dict.fromkeys(finetune_modules, True)
    elif isinstance(finetune_modules, Mapping):
        module_specs = dict(finetune_modules)
    else:
        raise ValueError(  # noqa: TRY004
            'Unsupported finetune_modules type: '
            f'{type(finetune_modules).__name__}'
        )

    unresolved_modules = [
        module_group
        for module_group in module_specs
        if module_group not in available_modules
    ]
    if unresolved_modules:
        raise unknown_exc(
            "Unresolved module name(s) in 'finetune_modules': "
            f'{unresolved_modules}. Available modules: '
            f'{sorted(available_modules)}'
        )

    unfrozen: list[str] = []
    for module_group, module_parts in module_specs.items():
        group_obj = getattr(target_model, module_group)
        unfrozen.extend(_unfreeze_module(group_obj, module_group, module_parts))

    newly_init = getattr(target_model, 'newly_initialized_embeddings', set())
    for module_group, product_key in sorted(newly_init):
        group_obj = getattr(target_model, module_group, None)
        if isinstance(group_obj, nn.ModuleDict) and product_key in group_obj:
            submodule = group_obj[product_key]
            if not any(p.requires_grad for p in submodule.parameters()):
                raise ValueError(
                    f"Embedding '{module_group}.{product_key}' is not in "
                    'the base checkpoint and was freshly initialized, so '
                    'it must be unfrozen. Add '
                    f"'{module_group}: [{product_key}]' (or "
                    f"'{module_group}: true') to 'finetune_modules'."
                )

    if not any(p.requires_grad for p in target_model.parameters()):
        raise ValueError(
            "'finetune_modules' left no trainable parameters; at least "
            'one module or submodule must be unfrozen.'
        )

    return list(dict.fromkeys(unfrozen))


def _key_embedding_pair(
    key: str, dynamic_modules: frozenset[str]
) -> tuple[str, str] | None:
    """Return ``(module_group, product_key)`` if ``key`` belongs to one."""
    group, sep, rest = key.partition('.')
    if not sep or group not in dynamic_modules:
        return None
    product, sep2, _ = rest.partition('.')
    if not sep2:
        return None
    return group, product


def _validate_no_prefix_migration(
    ckpt_pairs: set[tuple[str, str]],
    newly_init_pairs: set[tuple[str, str]],
) -> None:
    """Raise ValueError if a checkpoint forcing product migrated groups."""
    ckpt_groups_by_prod: dict[str, set[str]] = {}
    for grp, prod in ckpt_pairs:
        if grp in _DYNAMIC_FORCING_EMBEDDING_GROUPS:
            ckpt_groups_by_prod.setdefault(prod, set()).add(grp)
    for new_grp, prod in sorted(newly_init_pairs):
        if new_grp not in _DYNAMIC_FORCING_EMBEDDING_GROUPS:
            continue
        old_groups = sorted(ckpt_groups_by_prod.get(prod, set()) - {new_grp})
        if old_groups:
            raise ValueError(
                f"Product '{prod}' moved from '{old_groups[0]}' in checkpoint "
                f"to '{new_grp}' in the target model; migrating a pretrained "
                'product between hindcast-only, forecast-only, and shared '
                f"embedding groups is not supported. Keep '{prod}' in the "
                'same hindcast_inputs/forecast_inputs section as '
                'base_run_dir/config.yml.'
            )


def load_model_weights(
    model: nn.Module,
    checkpoint_path: Path | str,
    device: torch.device | str,
    *,
    allow_new_embeddings: bool = False,
) -> tuple[set[tuple[str, str]], set[tuple[str, str]]]:
    """Load a model state_dict safely while stripping ``_orig_mod.`` prefixes.

    Uses :func:`~openhydronet.model.utils.safe_torch_load` so TorchScript
    archives (CVE-2025-32434) are rejected before loading with
    ``weights_only=True``.

    Parameters
    ----------
    model : nn.Module
        Target model instance (compiled or uncompiled) to load weights into.
    checkpoint_path : Path | str
        Filesystem path to the saved ``state_dict`` checkpoint file.
    device : torch.device | str
        Target device for ``safe_torch_load(..., map_location=device)``.
    allow_new_embeddings : bool, optional
        If True (used during fine-tuning), allows newly added product keys in
        the model's ``dynamic_embedding_modules`` to remain at their initial
        weights and ignores dropped product embedding keys, while enforcing
        strict matching on all shared core modules.

    Returns
    -------
    tuple[set[tuple[str, str]], set[tuple[str, str]]]
        Sets of ``(module_group, product_key)`` pairs that were newly
        initialized in the target model and dropped from the checkpoint,
        respectively.
    """
    state_dict = safe_torch_load(checkpoint_path, map_location=device)
    state_dict = {
        k.removeprefix('_orig_mod.'): v for k, v in state_dict.items()
    }
    target_model = getattr(model, '_orig_mod', model)
    if not allow_new_embeddings:
        target_model.load_state_dict(state_dict)
        if isinstance(target_model, BaseModel):
            target_model.newly_initialized_embeddings = set()
        return set(), set()

    dynamic_modules = frozenset(
        getattr(target_model, 'dynamic_embedding_modules', ())
    )
    ckpt_pairs = {
        pair
        for k in state_dict
        if (pair := _key_embedding_pair(k, dynamic_modules)) is not None
    }
    model_pairs = {
        pair
        for k in target_model.state_dict()
        if (pair := _key_embedding_pair(k, dynamic_modules)) is not None
    }
    newly_init_pairs = model_pairs - ckpt_pairs
    dropped_pairs = ckpt_pairs - model_pairs

    _validate_no_prefix_migration(ckpt_pairs, newly_init_pairs)

    filtered_state_dict = {
        k: v
        for k, v in state_dict.items()
        if _key_embedding_pair(k, dynamic_modules) not in dropped_pairs
    }
    incompatible = target_model.load_state_dict(
        filtered_state_dict, strict=False
    )
    bad_missing = [
        k
        for k in incompatible.missing_keys
        if _key_embedding_pair(k, dynamic_modules) not in newly_init_pairs
    ]
    if bad_missing or incompatible.unexpected_keys:
        cls_name = target_model.__class__.__name__
        raise RuntimeError(
            f'Error(s) in loading state_dict for {cls_name}:\n'
            f'  Missing keys: {bad_missing}\n'
            f'  Unexpected keys: {incompatible.unexpected_keys}\n'
            'Verify that hidden_size, embedding hiddens, and retained '
            'product bands match base_run_dir/config.yml.'
        )

    if newly_init_pairs:
        LOGGER.info(
            'Newly initialized dynamic embedding modules '
            '(not in checkpoint): %s',
            [f'{grp}.{prod}' for grp, prod in sorted(newly_init_pairs)],
        )
    if dropped_pairs:
        LOGGER.info(
            'Dropped checkpoint dynamic embedding modules '
            '(not in target model): %s',
            [f'{grp}.{prod}' for grp, prod in sorted(dropped_pairs)],
        )

    if isinstance(target_model, BaseModel):
        target_model.newly_initialized_embeddings = set(newly_init_pairs)
    return newly_init_pairs, dropped_pairs
