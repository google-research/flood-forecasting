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

"""Unit tests for openhydronet.model.training helpers and BaseTrainer."""

import logging
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
import torch.nn as nn

from openhydronet.model.modelzoo import (
    apply_finetune_freeze_spec,
    validate_model_config_compatibility,
)
from openhydronet.model.training import (
    create_lr_scheduler,
    get_loss_obj,
    get_optimizer,
    get_regularization_obj,
)
from openhydronet.model.utils import resolve_device
from openhydronet.model.utils.config import Config
from openhydronet.model.training.basetrainer import (
    BaseTrainer,
    _check_nonzero_target_std,
)
from openhydronet.model.training.loss import (
    MaskedCMALLoss,
    MaskedMSELoss,
    MaskedNSELoss,
    MaskedRMSELoss,
)

pytestmark = pytest.mark.unit


def test_get_optimizer_all_types(make_minimal_config):
    model = nn.Linear(5, 2)
    optimizers = [
        'adam',
        'adamw',
        'sgd',
        'asgd',
        'rmsprop',
        'adagrad',
        'adadelta',
        'adamax',
    ]
    for opt_name in optimizers:
        cfg = make_minimal_config(
            {'optimizer': opt_name, 'initial_learning_rate': 0.001}
        )
        opt = get_optimizer(model, cfg)
        assert isinstance(opt, torch.optim.Optimizer)

    # Unsupported optimizer
    cfg_invalid = make_minimal_config(
        {'optimizer': 'invalid_optimizer', 'initial_learning_rate': 0.001}
    )
    with pytest.raises(NotImplementedError, match='not implemented'):
        get_optimizer(model, cfg_invalid)


def test_get_loss_obj(make_minimal_config):
    loss_types = {
        'mse': MaskedMSELoss,
        'rmse': MaskedRMSELoss,
        'nse': MaskedNSELoss,
        'cmalloss': MaskedCMALLoss,
        'cmal': MaskedCMALLoss,
    }
    for loss_name, expected_class in loss_types.items():
        cfg = make_minimal_config(
            {
                'loss': loss_name,
                'predict_last_n': 1,
                'target_variables': ['streamflow'],
                'target_loss_weights': None,
                'n_distributions': 3,
            }
        )
        loss_obj = get_loss_obj(cfg)
        assert isinstance(loss_obj, expected_class)

    # Unsupported loss
    cfg_invalid = make_minimal_config({'loss': 'invalid_loss'})
    with pytest.raises(NotImplementedError, match='not implemented'):
        get_loss_obj(cfg_invalid)


def test_get_regularization_obj(make_minimal_config):
    cfg = make_minimal_config(
        {'regularization': ['forecast_overlap', ('forecast_overlap', 0.5)]}
    )
    reg_objs = get_regularization_obj(cfg)
    assert len(reg_objs) == 2
    assert reg_objs[0].name == 'forecast_overlap'
    assert reg_objs[0].weight == 1.0
    assert reg_objs[1].name == 'forecast_overlap'
    assert reg_objs[1].weight == 0.5

    # Unsupported regularization
    cfg_invalid = make_minimal_config({'regularization': ['invalid_reg']})
    with pytest.raises(NotImplementedError, match='not implemented'):
        get_regularization_obj(cfg_invalid)


def test_check_nonzero_target_std_raises_for_zero_std() -> None:
    """A zero target std is rejected, naming the target."""
    with pytest.raises(ValueError, match=r"non-zero std for targets: \['q'\]"):
        _check_nonzero_target_std(['q', 'swe'], [0.0, 2.0])


def test_check_nonzero_target_std_accepts_nonzero_std() -> None:
    """Non-zero target stds pass."""
    _check_nonzero_target_std(['q', 'swe'], [1.5, 2.0])


class _TinyModel(nn.Module):
    """Model with a plain part, a per-product ModuleDict, and a head."""

    module_parts = ('encoder', 'embeddings', 'head')

    def __init__(self) -> None:
        super().__init__()
        self.encoder = nn.Linear(2, 2)
        self.embeddings = nn.ModuleDict(
            {'era5': nn.Linear(2, 2), 'cpc': nn.Linear(2, 2)}
        )
        self.head = nn.Linear(2, 1)


class _CompiledWrapper(nn.Module):
    """Stand-in for torch.compile's OptimizedModule (`_orig_mod` only)."""

    def __init__(self, inner: nn.Module) -> None:
        super().__init__()
        self._orig_mod = inner


def _make_freeze_trainer(
    model: nn.Module, finetune_modules: list | dict
) -> BaseTrainer:
    trainer = object.__new__(BaseTrainer)
    trainer.cfg = SimpleNamespace(finetune_modules=finetune_modules)
    trainer.model = model
    return trainer


def _trainable_names(model: nn.Module) -> set[str]:
    return {
        name for name, param in model.named_parameters() if param.requires_grad
    }


def test_freeze_model_parts_unwraps_compiled_model() -> None:
    """Parts are resolved on `_orig_mod`, so compiled models freeze right."""
    inner = _TinyModel()
    trainer = _make_freeze_trainer(
        _CompiledWrapper(inner), {'embeddings': ['cpc'], 'head': True}
    )

    trainer._freeze_model_parts()  # noqa: SLF001

    assert _trainable_names(inner) == {
        'embeddings.cpc.weight',
        'embeddings.cpc.bias',
        'head.weight',
        'head.bias',
    }


def test_freeze_model_parts_list_unfreezes_whole_parts() -> None:
    """A plain list unfreezes every parameter of each listed part."""
    model = _TinyModel()
    trainer = _make_freeze_trainer(model, ['embeddings'])

    trainer._freeze_model_parts()  # noqa: SLF001

    assert _trainable_names(model) == {
        'embeddings.era5.weight',
        'embeddings.era5.bias',
        'embeddings.cpc.weight',
        'embeddings.cpc.bias',
    }


@pytest.mark.parametrize(
    'finetune_modules',
    [['head', 'decoder'], {'head': True, 'decoder': True}],
)
def test_freeze_model_parts_raises_on_unknown_module(
    finetune_modules: list | dict,
) -> None:
    """Unknown names in `finetune_modules` raise instead of being skipped."""
    model = _TinyModel()
    trainer = _make_freeze_trainer(_CompiledWrapper(model), finetune_modules)

    with pytest.raises(
        ValueError,
        match=(
            r"Unresolved module name\(s\) in 'finetune_modules': "
            r"\['decoder'\]\. "
            r"Available modules: \['embeddings', 'encoder', 'head'\]"
        ),
    ):
        trainer._freeze_model_parts()  # noqa: SLF001
    # Nothing is unfrozen when the configuration is rejected.
    assert _trainable_names(model) == set()


@pytest.mark.parametrize(
    ('finetune_modules', 'expected_error', 'match'),
    [
        (
            {'embeddings': ['nonexistent']},
            KeyError,
            r"Submodule 'nonexistent' not found in 'embeddings'",
        ),
        (
            {'head': ['nonexistent_part']},
            ValueError,
            r"Invalid value .* for 'head' in 'finetune_modules': 'head' is a single module",
        ),
        (
            {'encoder': 0},
            ValueError,
            r"Invalid value .* for 'encoder' in 'finetune_modules': 'encoder' is a single module",
        ),
        (
            {'head': 'sub'},
            ValueError,
            r"Invalid value .* for 'head' in 'finetune_modules': 'head' is a single module",
        ),
        (
            {'embeddings': 123},
            ValueError,
            r"Invalid value .* for product-embedding group 'embeddings'",
        ),
        (
            {'embeddings': None},
            ValueError,
            r"Invalid value .* for product-embedding group 'embeddings'",
        ),
        (
            {'embeddings': [123]},
            ValueError,
            r"Invalid value .* for product-embedding group 'embeddings'",
        ),
        ({'head': False}, ValueError, r'left no trainable parameters'),
    ],
)
def test_freeze_model_parts_validates_dict_values_and_non_empty_trainable(
    finetune_modules: dict, expected_error: type[Exception], match: str
) -> None:
    """Reject invalid finetune_modules dict values and all-frozen configs."""
    trainer = _make_freeze_trainer(_TinyModel(), finetune_modules)
    with pytest.raises(expected_error, match=match):
        trainer._freeze_model_parts()  # noqa: SLF001


@pytest.mark.parametrize('is_finetuning', [True, False])
def test_restore_model_weights_forwards_finetuning_flag_and_rejects_changes(
    tmp_path: Path, *, is_finetuning: bool
) -> None:
    """Resume forwards allow_new_embeddings and rejects added/dropped embeddings."""
    base_run_dir = tmp_path / 'base_run'
    base_run_dir.mkdir()
    (base_run_dir / 'model_epoch999.pt').touch()
    (base_run_dir / 'model_epoch1000.pt').touch()

    trainer = object.__new__(BaseTrainer)
    trainer.cfg = SimpleNamespace(
        continue_from_epoch=None,
        base_run_dir=base_run_dir,
        run_dir=base_run_dir,
        is_continue_training=True,
        is_finetuning=is_finetuning,
    )
    trainer.device = torch.device('cpu')
    trainer._load_model_weights = MagicMock(return_value=(set(), set()))  # noqa: SLF001

    # Numeric epoch sort picks epoch 1000 over 999 and matches optimizer filename.
    assert trainer._get_start_epoch_number() == 1000  # noqa: SLF001
    ep, w_path, opt_path = trainer._resolve_resume_checkpoint()  # noqa: SLF001
    assert (ep, w_path.name, opt_path.name) == (
        1000,
        'model_epoch1000.pt',
        'optimizer_state_epoch1000.pt',
    )

    trainer._restore_model_weights()  # noqa: SLF001
    trainer._load_model_weights.assert_called_once_with(  # noqa: SLF001
        base_run_dir / 'model_epoch1000.pt',
        allow_new_embeddings=is_finetuning,
    )

    if is_finetuning:
        trainer._load_model_weights = MagicMock(  # noqa: SLF001
            return_value=({('hindcast_embeddings_fc', 'daymet')}, set())
        )
        with pytest.raises(
            ValueError,
            match=(
                r'Cannot add or remove product embeddings.*'
                r'Added: \[hindcast_embeddings_fc\.daymet\]\.'
            ),
        ) as exc_info:
            trainer._restore_model_weights()  # noqa: SLF001
        assert 'Removed' not in str(exc_info.value)


def test_empty_checkpoint_dir_raises_clean_file_not_found(tmp_path: Path) -> None:
    """Missing model_epoch*.pt raises FileNotFoundError on resume and finetune."""
    empty_dir = tmp_path / 'empty_run'
    empty_dir.mkdir()
    trainer = object.__new__(BaseTrainer)
    trainer.cfg = SimpleNamespace(
        continue_from_epoch=None,
        checkpoint_path=None,
        base_run_dir=empty_dir,
        run_dir=empty_dir,
        is_continue_training=True,
        is_finetuning=True,
    )
    with pytest.raises(FileNotFoundError, match=r"No 'model_epoch\*\.pt'"):
        trainer._get_start_epoch_number()  # noqa: SLF001
    with pytest.raises(FileNotFoundError, match=r"No 'model_epoch\*\.pt'"):
        trainer._load_initial_weights()  # noqa: SLF001


def test_validate_n_random_basins_minus_one_keeps_all_val_basins_without_warning(
    make_minimal_config, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """validate_n_random_basins=-1 stays -1 even when val has more basins than train."""
    two_train_basins = tmp_path / 'train_two.txt'
    two_train_basins.write_text('basin_01\nbasin_02\n', encoding='utf-8')
    cfg = make_minimal_config(
        {
            'train_basin_file': two_train_basins,
            'validate_every': 1,
            'validate_n_random_basins': -1,
        }
    )
    assert cfg.validate_n_random_basins == -1
    trainer = BaseTrainer(cfg)
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        trainer.initialize_training()
    assert trainer.cfg.number_of_basins == 2
    assert trainer.cfg.validate_n_random_basins == -1
    assert len(trainer.validator.basins) == 5
    assert 'validate_n_random_basins' not in caplog.text


def test_training_epochs_shuffle_differently_with_validate_every_one(
    make_minimal_config, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Validation every epoch must not reset training RNG and replay epochs."""
    cfg = make_minimal_config(
        {
            'epochs': 3,
            'batch_size': 4,
            'max_updates_per_epoch': 1,
            'validate_every': 1,
            'validate_n_random_basins': -1,
            'metrics': ['NSE'],
            'seed': 42,
        }
    )
    trainer = BaseTrainer(cfg)
    trainer.initialize_training()

    seen_batches: list[list[int]] = []
    orig_get_batch = trainer.loader.dataset.get_batch

    def _capture_batch(indices):
        seen_batches.append([int(i) for i in indices])
        return orig_get_batch(indices)

    monkeypatch.setattr(trainer.loader.dataset, 'get_batch', _capture_batch)
    trainer.train_and_validate()

    assert len(seen_batches) == 3
    assert len(seen_batches[1]) == 4
    assert seen_batches[1] != seen_batches[2]


def test_apply_finetune_freeze_spec_returns_unfrozen_and_custom_exc() -> None:
    """apply_finetune_freeze_spec returns unfrozen names and custom exc."""
    model = _TinyModel()
    unfrozen = apply_finetune_freeze_spec(
        model, {'embeddings': ['cpc'], 'head': True}
    )
    assert unfrozen == ['embeddings.cpc', 'head']
    with pytest.raises(KeyError, match=r'Unresolved module name\(s\)'):
        apply_finetune_freeze_spec(model, ['decoder'], unknown_exc=KeyError)


def test_create_lr_scheduler_strategies_and_defaults() -> None:
    """create_lr_scheduler handles ConstantLR, StepLR, ReduceLROnPlateau."""
    param = nn.Parameter(torch.zeros(1))
    opt = torch.optim.SGD([param], lr=0.1)

    sched_const, step_const = create_lr_scheduler(
        opt, Config({'learning_rate_strategy': 'ConstantLR'})
    )
    assert isinstance(sched_const, torch.optim.lr_scheduler.ConstantLR)
    step_const(1.0)
    assert sched_const.get_last_lr() == [0.1]

    sched_step, step_step = create_lr_scheduler(
        opt, Config({'learning_rate_strategy': 'StepLR'})
    )
    assert isinstance(sched_step, torch.optim.lr_scheduler.StepLR)
    assert sched_step.step_size == 10
    assert sched_step.gamma == 0.5
    opt.step()
    step_step(1.0)

    sched_plat, step_plat = create_lr_scheduler(
        opt, Config({'learning_rate_strategy': 'ReduceLROnPlateau'})
    )
    assert isinstance(sched_plat, torch.optim.lr_scheduler.ReduceLROnPlateau)
    assert sched_plat.patience == 5
    assert sched_plat.factor == 0.5
    assert sched_plat.min_lrs == [1e-6]
    step_plat(1.0)

    with pytest.raises(ValueError, match='learning_rate_strategy unsupported'):
        create_lr_scheduler(
            opt, Config({'learning_rate_strategy': 'CosineAnnealingLR'})
        )

    with pytest.raises(ValueError, match='learning_rate_epochs_drop'):
        create_lr_scheduler(
            opt,
            Config(
                {
                    'learning_rate_strategy': 'StepLR',
                    'learning_rate_epochs_drop': -2,
                }
            ),
        )
    with pytest.raises(ValueError, match='learning_rate_epochs_drop'):
        create_lr_scheduler(
            opt,
            Config(
                {
                    'learning_rate_strategy': 'ReduceLROnPlateau',
                    'learning_rate_epochs_drop': -1,
                }
            ),
        )
    with pytest.raises(ValueError, match='patience'):
        create_lr_scheduler(
            opt,
            Config({'learning_rate_strategy': 'ReduceLROnPlateau'}),
            default_patience=-1,
        )
    # YAML `learning_rate_epochs_drop: null` passes default_patience=None.
    sched_null, _ = create_lr_scheduler(
        opt,
        Config(
            {
                'learning_rate_strategy': 'ReduceLROnPlateau',
                'learning_rate_epochs_drop': None,
            }
        ),
        default_patience=None,
    )
    assert isinstance(sched_null, torch.optim.lr_scheduler.ReduceLROnPlateau)
    assert sched_null.patience == 5


def test_resolve_device_and_config_period_dates_and_model_compat() -> None:
    """Promoted resolve_device, get_period_dates, and compat helpers work."""
    assert resolve_device('cpu') == torch.device('cpu')
    cfg = Config(
        {
            'model': 'handoff_forecast_lstm',
            'train_start_date': '01/01/2020',
            'train_end_date': '10/01/2020',
            'local_static_attributes': ['elev'],
        }
    )
    starts, ends = cfg.get_period_dates('train')
    assert len(starts) == 1
    assert len(ends) == 1
    assert starts[0] < ends[0]
    with pytest.raises(ValueError, match='Unknown period'):
        cfg.get_period_dates('unknown')
    with pytest.raises(ValueError, match='local_static_attributes'):
        validate_model_config_compatibility(cfg)
