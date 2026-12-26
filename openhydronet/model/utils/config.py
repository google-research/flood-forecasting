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

import difflib
import enum
import logging
import math
import numbers
import random
import re
import string
from collections import OrderedDict
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, TypeVar

import pandas as pd
import pydantic
import pydantic.dataclasses
from ruamel.yaml import YAML

if TYPE_CHECKING:
    # Only for typing; imported lazily at runtime to avoid an import cycle
    # (AssimilationConfig subclasses Config).
    from openhydronet.model.utils.assimilationconfig import AssimilationConfig

T = TypeVar('T')
U = TypeVar('U')

VALID_STATE_FORMATS: tuple[str, ...] = ('npz', 'csv')
_PATH_KEY_SUFFIXES: tuple[str, ...] = ('_dir', '_path', '_file', '_files')
_REMOVED_V1_CONFIG_HINTS: dict[str, str] = {
    'use_frequencies': (
        'Multi-frequency mode was removed in v2 (daily resolution only).'
    ),
    'no_loss_frequencies': (
        'Multi-frequency mode was removed in v2 (daily resolution only).'
    ),
    'mc_dropout': (
        'MC-Dropout sampling was removed in v2; use CMAL or deterministic '
        'heads instead.'
    ),
}


def _normalize_state_format(val: str) -> str:
    if not isinstance(val, str):
        raise TypeError(
            f'save_state_format must be a string in {VALID_STATE_FORMATS}, '
            f'got {type(val).__name__}.'
        )
    normalized = val.strip().lower()
    if normalized not in VALID_STATE_FORMATS:
        raise ValueError(
            f'Unsupported save_state_format {val!r}. '
            f'Must be one of {VALID_STATE_FORMATS}.'
        )
    return normalized


def validate_dropout_probability(value: object, name: str) -> float:
    """Validate that a dropout probability is a finite number in ``[0, 1]``."""
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValueError(
            f'{name} must be a number in [0.0, 1.0], got {value!r}.'
        )
    prob = float(value)
    if not math.isfinite(prob) or not 0.0 <= prob <= 1.0:
        raise ValueError(f'{name} must be in [0.0, 1.0], got {value!r}.')
    return prob


@enum.unique
class WeightInitOpt(str, enum.Enum):
    """Opts for the weight_init_opts flag."""

    LSTM_IH_XAVIER = 'lstm-ih-xavier'
    LSTM_HH_ORTHOGONAL = 'lstm-hh-orthogonal'
    FC_XAVIER = 'fc-xavier'


@enum.unique
class TesterSamplesReduction(str, enum.Enum):
    """Opts for sample reduction in tester."""

    MEAN = 'mean'
    MEDIAN = 'median'


@pydantic.dataclasses.dataclass(frozen=True, kw_only=True)
class EmbeddingSpec:
    hiddens: list[int]
    type: str
    activation: list[str]
    dropout: float


@pydantic.dataclasses.dataclass(frozen=True, kw_only=True)
class Cache:
    enabled: bool = False
    byte_limit: int = 2 * 10**9  # in bytes


class Config(object):
    """Read run configuration from the specified path or dictionary and parse it into a configuration object.

    During parsing, config keys that contain 'dir', 'file', or 'path' will be converted to pathlib.Path instances.
    Configuration keys ending with '_date' will be parsed to pd.Timestamps. The expected format is DD/MM/YYYY.

    Parameters
    ----------
    yml_path_or_dict : Path | dict
        Either a path to the config file or a dictionary of configuration values.
    dev_mode : bool, optional
        If dev_mode is off, the config creation will fail if there are unrecognized keys in the passed config
        specification. dev_mode can be activated either through this parameter or by setting ``dev_mode: True``
        in `yml_path_or_dict`.

    Raises
    ------
    ValueError
        If the passed configuration specification is neither a Path nor a dict or if `dev_mode` is off (default) and
        the config file or dict contain unrecognized keys.
    """

    # Configuration flags and informational metadata accepted by key validation
    # even though they are not exposed as Config properties.
    _metadata_keys = ['package_version', 'commit_hash', 'dev_mode']

    def __init__(self, yml_path_or_dict: Path | dict, dev_mode: bool = False):
        if isinstance(yml_path_or_dict, Path):
            self._cfg = Config._read_and_parse_config(yml_path=yml_path_or_dict)
        elif isinstance(yml_path_or_dict, dict):
            self._cfg = Config._parse_config(yml_path_or_dict)
        else:
            raise ValueError(
                f'Cannot create a config from input of type {type(yml_path_or_dict)}.'
            )

        if not (self._cfg.get('dev_mode', False) or dev_mode):
            Config._check_cfg_keys(self._cfg)

        if 'save_state_format' in self._cfg:
            self._cfg['save_state_format'] = self.save_state_format

        # Adjust experiment name
        if 'experiment_name' in self._cfg and self._cfg['experiment_name']:
            # 1. Replace curly-bracketed entries safely
            new_name = self._format_experiment_name(
                self._cfg['experiment_name']
            )
            # 2. Remove curly brackets and control/path-unsafe characters so
            # experiment_name can be safely used as a folder name and log tag.
            new_name = re.sub(r'[\x00-\x1f\x7f]', '', new_name)
            new_name = re.sub('{', '(', new_name)
            new_name = re.sub('}', ')', new_name)
            new_name = re.sub('"', "'", new_name)
            new_name = re.sub('[<>:"/\\\\|?*]', '_', new_name)
            new_name = re.sub(' ', '', new_name)

            self._cfg['experiment_name'] = new_name

    _SAFE_FORMAT_SPEC_RE = re.compile(r'^[0-9a-zA-Z._%+-]{0,24}$')
    _FORMAT_SPEC_NUM_RE = re.compile(r'\d+')
    _MAX_FORMAT_SPEC_WIDTH = 64

    def _format_experiment_name(self, template: str) -> str:
        """Substitute top-level config keys without attribute/item traversal."""
        raw_name = self._cfg['experiment_name']
        parts: list[str] = []
        for literal_text, field_name, format_spec, conversion in (
            string.Formatter().parse(template)
        ):
            parts.append(literal_text)
            if field_name is None:
                continue
            if conversion is not None:
                raise ValueError(
                    f'Invalid placeholder {{{field_name}!{conversion}}} in '
                    f'experiment_name {raw_name!r}: format conversion flags '
                    '(!r, !s, !a) are not allowed.'
                )
            if not field_name.isidentifier():
                raise ValueError(
                    f'Invalid placeholder {{{field_name}}} in '
                    f'experiment_name {raw_name!r}: only plain top-level '
                    'config key names (e.g. {batch_size}) are allowed.'
                )
            if '{' in format_spec or '}' in format_spec:
                raise ValueError(
                    'Nested format specifiers are not allowed in '
                    f'experiment_name {raw_name!r}.'
                )
            if format_spec and (
                not self._SAFE_FORMAT_SPEC_RE.fullmatch(format_spec)
                or any(
                    int(num) > self._MAX_FORMAT_SPEC_WIDTH
                    for num in self._FORMAT_SPEC_NUM_RE.findall(format_spec)
                )
            ):
                raise ValueError(
                    f'Invalid or overly wide format specifier {format_spec!r} '
                    f'in experiment_name {raw_name!r}.'
                )
            spec = format_spec
            if field_name == 'random_name' and field_name not in self._cfg:
                val = create_random_name()
            elif field_name not in self._cfg:
                raise KeyError(
                    f'Experiment name is {raw_name} '
                    f"but {{'{field_name}'}} was not found in config."
                )
            else:
                val = self._cfg[field_name]
                if field_name.endswith('_date'):
                    fmt = spec or '%Y-%m-%d'
                    if isinstance(val, list):
                        valid = [
                            elem.strftime(fmt)
                            for elem in val
                            if pd.notna(elem)
                        ]
                        val = '_'.join(valid) if valid else str(val)
                    elif pd.notna(val):
                        val = val.strftime(fmt)
                    else:
                        val = str(val)
                    spec = ''
            parts.append(format(val, spec))
        return ''.join(parts)

    def as_dict(self) -> dict:
        """Return run configuration as dictionary.

        Returns
        -------
        dict
            The run configuration, as defined in the .yml file.
        """
        return self._cfg

    def dump_config(self, folder: Path, filename: str = 'config.yml'):
        """Save the run configuration as a .yml file to disk.

        Parameters
        ----------
        folder : Path
            Folder in which the configuration will be stored.
        filename : str, optional
            Name of the file that will be stored. Default: 'config.yml'.

        Raises
        ------
        FileExistsError
            If the specified folder already contains a file named `filename`.
        """
        yml_path = folder / filename
        yml_path = yml_path.expanduser()
        if not yml_path.exists():
            with yml_path.open('w') as fp:
                temp_cfg = {}
                for key, val in self._cfg.items():
                    if key.endswith(_PATH_KEY_SUFFIXES):
                        if isinstance(val, list):
                            temp_cfg[key] = [str(elem) for elem in val]
                        else:
                            temp_cfg[key] = str(val)
                    elif key.endswith('_date'):
                        if isinstance(val, list):
                            temp_cfg[key] = [
                                elem.strftime(format='%d/%m/%Y')
                                if pd.notna(elem)
                                else None
                                for elem in val
                            ]
                        elif pd.notna(val):
                            temp_cfg[key] = val.strftime(format='%d/%m/%Y')
                        else:
                            temp_cfg[key] = None
                    else:
                        temp_cfg[key] = val

                yaml = YAML()
                yaml.dump(dict(OrderedDict(sorted(temp_cfg.items()))), fp)
        else:
            raise FileExistsError(yml_path)

    def update_config(
        self, yml_path_or_dict: Path | dict, dev_mode: bool = False
    ):
        """Update config arguments.

        Useful e.g. in the context of fine-tuning or when continuing to train from a checkpoint to adapt for example the
        learning rate, train basin files or anything else.

        Parameters
        ----------
        yml_path_or_dict : Path | dict
            Either a path to the new config file or a dictionary of configuration values. Each argument specified in
            this file will overwrite the existing config argument.
        dev_mode : bool, optional
            If dev_mode is off, the config creation will fail if there are unrecognized keys in the passed config
            specification. dev_mode can be activated either through this parameter or by setting ``dev_mode: True``
            in `yml_path_or_dict`.

        Raises
        ------
        ValueError
            If the passed configuration specification is neither a Path nor a dict, or if `dev_mode` is off (default)
            and the config file or dict contain unrecognized keys.
        """
        new_config = Config(yml_path_or_dict, dev_mode=dev_mode)

        self._cfg.update(new_config.as_dict())

    def _get_value_verbose(
        self, key: str
    ) -> float | int | str | list | dict | Path | pd.Timestamp:
        """Use this function internally to return attributes of the config that are mandatory"""
        if key not in self._cfg.keys():
            raise ValueError(f'{key} is not specified in the config (.yml).')
        elif self._cfg[key] is None:
            raise ValueError(f"{key} is mandatory but 'None' in the config.")
        else:
            return self._cfg[key]

    @staticmethod
    def _as_default_list(value: T | list[T] | None) -> list[T]:
        if value is None:
            return []
        if isinstance(value, list):
            return value
        return [value]

    @staticmethod
    def _as_default_dict(value: T | dict[U, T] | None) -> dict[U, T]:
        if value is None:
            return {}
        if isinstance(value, dict):
            return value
        raise RuntimeError(
            f'Incompatible type {type(value)}. Expected `dict` or `None`.'
        )

    @staticmethod
    def _check_cfg_keys(cfg: dict):
        """Checks the config for unknown keys."""
        property_names = [
            p for p in dir(Config) if isinstance(getattr(Config, p), property)
        ]
        known_keys = sorted(set(property_names) | set(Config._metadata_keys))
        unknown_keys = [k for k in cfg if k not in known_keys]
        if unknown_keys:
            hints: list[str] = []
            for key in unknown_keys:
                if key in _REMOVED_V1_CONFIG_HINTS:
                    hints.append(f'{key}: {_REMOVED_V1_CONFIG_HINTS[key]}')
                else:
                    matches = difflib.get_close_matches(
                        str(key), known_keys, n=3, cutoff=0.6
                    )
                    if matches:
                        hints.append(f'{key}: did you mean {matches}?')
            hint_suffix = f" ({'; '.join(hints)})" if hints else ''
            raise ValueError(
                f'{unknown_keys} are not recognized config keys.{hint_suffix}'
            )

    @staticmethod
    def _parse_config(cfg: dict) -> dict:
        for key, val in cfg.items():
            # convert all path strings to Path objects
            if key.endswith(_PATH_KEY_SUFFIXES):
                if (val is not None) and (val != 'None'):
                    if isinstance(val, list):
                        cfg[key] = [
                            Path(element).expanduser() for element in val
                        ]
                    else:
                        cfg[key] = Path(val).expanduser()
                else:
                    cfg[key] = None

            # convert dates to pandas Timestamps
            elif key.endswith('_date'):
                if isinstance(val, list):
                    cfg[key] = [
                        pd.to_datetime(elem, format='%d/%m/%Y') for elem in val
                    ]
                else:
                    cfg[key] = pd.to_datetime(val, format='%d/%m/%Y')

            else:
                pass

        # Allow separate data directories to be defined for different types of data.
        if 'data_dir' in cfg and 'statics_data_dir' not in cfg:
            cfg['statics_data_dir'] = cfg['data_dir']
        if 'data_dir' in cfg and 'dynamics_data_dir' not in cfg:
            cfg['dynamics_data_dir'] = cfg['data_dir']
        if 'data_dir' in cfg and 'targets_data_dir' not in cfg:
            cfg['targets_data_dir'] = cfg['data_dir']

        # Add more config parsing if necessary
        return cfg

    @staticmethod
    def _read_and_parse_config(yml_path: Path):
        if yml_path.exists():
            with yml_path.open('r') as fp:
                yaml = YAML(typ='safe')
                cfg = yaml.load(fp) or {}
        else:
            raise FileNotFoundError(yml_path)
        cfg = Config._parse_config(cfg)

        return cfg

    @property
    def detect_anomaly(self) -> bool:
        return self._cfg.get('detect_anomaly', False)

    @property
    def cache(self) -> Cache:
        data = self._cfg.get('cache', {})
        return pydantic.TypeAdapter(Cache).validate_python(data)

    @property
    def lazy_load(self) -> bool:
        return self._cfg.get('lazy_load', False)

    @lazy_load.setter
    def lazy_load(self, value: bool):
        self._cfg['lazy_load'] = value

    @property
    def print_warnings_once(self) -> bool:
        return self._cfg.get('print_warnings_once', False)

    @property
    def tester_skip_obs_all_nan(self) -> bool:
        return self._cfg.get('tester_skip_obs_all_nan', False)

    @tester_skip_obs_all_nan.setter
    def tester_skip_obs_all_nan(self, value: bool):
        self._cfg['tester_skip_obs_all_nan'] = value

    @property
    def inference_mode(self) -> bool:
        return self._cfg.get('inference_mode', True)

    @inference_mode.setter
    def inference_mode(self, value: bool):
        self._cfg['inference_mode'] = value

    @property
    def logging_level(self) -> int:
        level = self._cfg.get('logging_level', 'INFO').upper()
        match level:
            case 'DEBUG':
                return logging.DEBUG
            case 'INFO':
                return logging.INFO
            case 'WARN':
                return logging.WARN
            case 'WARNING':
                return logging.WARNING
            case 'ERROR':
                return logging.ERROR
            case 'CRITICAL':
                return logging.CRITICAL
            case _:
                raise ValueError(f'Invalid logging_level: {level}')

    @property
    def allow_subsequent_nan_losses(self) -> int:
        return self._cfg.get('allow_subsequent_nan_losses', 0)

    @property
    def assimilate(self) -> bool:
        """Whether to run data assimilation before each forecast."""
        return self._cfg.get('assimilate', False)

    @assimilate.setter
    def assimilate(self, flag: bool) -> None:
        self._cfg['assimilate'] = bool(flag)

    @property
    def assimilation_config(self) -> 'AssimilationConfig | None':
        """The parsed and validated ``assimilation_config``, or None.

        The returned object is a :py:class:`Config` built from this run config
        overlaid with the nested dict, so it inherits all run-config keys. It
        is rebuilt (and thereby validated) on every access, so it always
        reflects the current config; read it once if it is needed repeatedly.
        """
        da_cfg = self._cfg.get('assimilation_config', None)
        if da_cfg is None:
            return None
        # Imported here to avoid a cycle: AssimilationConfig subclasses Config.
        from openhydronet.model.utils.assimilationconfig import (  # noqa: PLC0415
            AssimilationConfig,
        )

        return AssimilationConfig(da_cfg, parent_cfg=self._cfg)

    @property
    def base_run_dir(self) -> Path:
        return self._get_value_verbose('base_run_dir')

    @base_run_dir.setter
    def base_run_dir(self, folder: Path):
        self._cfg['base_run_dir'] = folder

    @property
    def batch_size(self) -> int:
        return self._get_value_verbose('batch_size')

    @property
    def checkpoint_path(self) -> Path:
        return self._cfg.get('checkpoint_path', None)

    @property
    def clip_gradient_norm(self) -> float:
        return self._cfg.get('clip_gradient_norm', None)

    @property
    def clip_targets_to_zero(self) -> list[str]:
        return self._as_default_list(self._cfg.get('clip_targets_to_zero', []))

    @property
    def continue_from_epoch(self) -> int:
        return self._cfg.get('continue_from_epoch', None)

    @property
    def log_loss_every_nth_update(self) -> int:
        return self._cfg.get('log_loss_every_nth_update', 1)

    @property
    def custom_normalization(self) -> dict:
        return self._as_default_dict(self._cfg.get('custom_normalization', {}))

    @property
    def data_dir(self) -> Path | None:
        return self._cfg.get('data_dir', None)

    @property
    def dataset(self) -> str:
        return self._get_value_verbose('dataset')

    @property
    def device(self) -> str:
        return self._cfg.get('device', None)

    @device.setter
    def device(self, device: str):
        if device == 'cpu' or device.startswith('cuda:') or device == 'mps':
            self._cfg['device'] = device
        else:
            raise ValueError(
                "'device' must be either 'cpu', 'mps', or 'cuda:X', with 'X' being the GPU ID."
            )

    @property
    def dynamics_embedding(self) -> EmbeddingSpec | None:
        return self._get_embedding_spec(self._cfg.get('dynamics_embedding'))

    @property
    def epochs(self) -> int:
        return self._get_value_verbose('epochs')

    @property
    def experiment_name(self) -> str:
        if self._cfg.get('experiment_name', None) is None:
            return 'run'
        else:
            return self._cfg['experiment_name']

    @property
    def finetune_modules(
        self,
    ) -> list[str] | dict[str, str | list[str] | bool]:
        """Return modules configured for fine-tuning."""
        finetune_modules = self._cfg.get('finetune_modules', [])
        if finetune_modules is None:
            return []
        elif isinstance(finetune_modules, str):
            return [finetune_modules]
        elif isinstance(finetune_modules, dict) or isinstance(
            finetune_modules, list
        ):
            return finetune_modules
        else:
            raise ValueError(
                f"Unknown data type {type(finetune_modules)} for 'finetune_modules' argument."
            )

    @property
    def forecast_hidden_size(self) -> int:
        return self._cfg.get('forecast_hidden_size', self.hidden_size)

    @property
    def forecast_inputs(
        self,
    ) -> list[str] | list[list[str]] | dict[str, list[str]]:
        return self._get_value_verbose('forecast_inputs')

    @property
    def forecast_overlap(self) -> int:
        return self._cfg.get('forecast_overlap', None)

    @property
    def dynamics_data_dir(self) -> Path | list[Path]:
        """Return directory or list of directories for dynamic forcings."""
        for key in ['dynamics_data_path', 'dynamics_data_dir', 'data_dir']:
            if key in self._cfg and self._cfg[key]:
                return self._cfg[key]
        return self._get_value_verbose('dynamics_data_dir')

    @property
    def save_git_diff(self) -> bool:
        return self._cfg.get('save_git_diff', False)

    @property
    def state_handoff_network(self) -> EmbeddingSpec | None:
        return self._get_embedding_spec(self._cfg.get('state_handoff_network'))

    @property
    def head(self) -> str:
        return self._get_value_verbose('head')

    @property
    def hindcast_inputs(
        self,
    ) -> list[str] | list[list[str]] | dict[str, list[str]]:
        return self._get_value_verbose('hindcast_inputs')

    @property
    def hidden_size(self) -> int:
        return self._get_value_verbose('hidden_size')

    @property
    def hindcast_hidden_size(self) -> int:
        return self._cfg.get('hindcast_hidden_size', self.hidden_size)

    @property
    def img_log_dir(self) -> Path:
        return self._cfg.get('img_log_dir', None)

    @img_log_dir.setter
    def img_log_dir(self, folder: Path):
        self._cfg['img_log_dir'] = folder

    @property
    def initial_forget_bias(self) -> float:
        return self._cfg.get('initial_forget_bias', None)

    @property
    def weight_init_opts(self) -> set[WeightInitOpt]:
        res = set(self._as_default_list(self._cfg.get('weight_init_opts', [])))
        valid = sorted(e.value for e in WeightInitOpt)
        bad_keys = sorted(res.difference(valid))
        if bad_keys:
            raise ValueError(
                f'Unsupported weight_init_opts: {bad_keys}. '
                f'Valid options: {valid}.'
            )
        return res

    @property
    def tester_sample_reduction(self) -> TesterSamplesReduction:
        return self._cfg.get(
            'tester_sample_reduction', TesterSamplesReduction.MEAN
        )

    @property
    def is_continue_training(self) -> bool:
        return self._cfg.get('is_continue_training', False)

    @is_continue_training.setter
    def is_continue_training(self, flag: bool):
        self._cfg['is_continue_training'] = flag

    @property
    def is_finetuning(self) -> bool:
        return self._cfg.get('is_finetuning', False)

    @is_finetuning.setter
    def is_finetuning(self, flag: bool):
        self._cfg['is_finetuning'] = flag

    @property
    def lead_time(self) -> int:
        return self._cfg.get('lead_time', 0)

    @property
    def learning_rate_strategy(self) -> str:
        return self._cfg.get('learning_rate_strategy', 'ConstantLR')

    @property
    def initial_learning_rate(self) -> float:
        return self._get_value_verbose('initial_learning_rate')

    @property
    def learning_rate_drop_factor(self) -> float:
        return self._cfg.get('learning_rate_drop_factor', 0.1)

    @property
    def learning_rate_epochs_drop(self) -> int:
        return self._cfg.get('learning_rate_epochs_drop', 0)

    @property
    def load_as_csv(self) -> bool:
        return self._cfg.get('load_as_csv', False)

    @property
    def log_interval(self) -> int:
        return self._cfg.get('log_interval', 10)

    @property
    def log_n_figures(self) -> int:
        if (self._cfg.get('log_n_figures', None) is None) or (
            self._cfg['log_n_figures'] < 1
        ):
            return 0
        else:
            return self._cfg['log_n_figures']

    @property
    def log_tensorboard(self) -> bool:
        return self._cfg.get('log_tensorboard', True)

    @property
    def loss(self) -> str:
        return self._get_value_verbose('loss')

    @loss.setter
    def loss(self, loss: str):
        self._cfg['loss'] = loss

    @property
    def max_updates_per_epoch(self) -> int:
        return max(0, self._cfg.get('max_updates_per_epoch', 0) or 0)

    @property
    def metrics(self) -> str | list[str] | dict[str, str | list[str]]:
        """Metric specification used during validation and evaluation."""
        return self._cfg.get('metrics', [])

    @metrics.setter
    def metrics(
        self, metrics: str | list[str] | dict[str, str | list[str]]
    ) -> None:
        self._cfg['metrics'] = metrics

    @property
    def model(self) -> str:
        return self._get_value_verbose('model')

    @property
    def n_distributions(self) -> int:
        return self._get_value_verbose('n_distributions')

    @property
    def n_samples(self) -> int:
        return self._get_value_verbose('n_samples')

    @property
    def nan_handling_method(self) -> str:
        method = self._cfg.get('nan_handling_method', None)
        if not method:
            return None
        return method

    @property
    def nan_handling_pos_encoding_size(self) -> int:
        return self._cfg.get('nan_handling_pos_encoding_size', 0)

    @property
    def nan_sequence_probability(self) -> float | dict[str, float]:
        """Probability of dropping a full feature group sequence in training."""
        return self._parse_dropout_probability('nan_sequence_probability')

    @property
    def nan_streak_probability(self) -> float | dict[str, float]:
        """Probability of dropping a contiguous feature streak in training."""
        return self._parse_dropout_probability('nan_streak_probability')

    def _parse_dropout_probability(self, key: str) -> float | dict[str, float]:
        value = self._cfg.get(key, 0.0)
        if value is None:
            return 0.0
        if isinstance(value, dict):
            parsed: dict[str, float] = {}
            for group, prob in value.items():
                if not isinstance(group, str) or not group:
                    raise ValueError(
                        f'{key} keys must be non-empty feature group names, '
                        f'got {group!r}.'
                    )
                parsed[group] = validate_dropout_probability(
                    prob, f'{key}[{group!r}]'
                )
            return parsed
        return validate_dropout_probability(value, key)

    @property
    def negative_sample_handling(self) -> str | None:
        """Method to handle negative point prediction samples ('none', 'clip', or 'truncate').

        Setting ``negative_sample_handling: 'none'`` (or omitting it / ``None``) leaves
        CMAL draws and summary statistics completely unclipped. When
        ``negative_sample_handling: 'clip'`` is configured, clamping at physical zero
        (``normalized_zero``) is applied inside ``model.sample()`` (``sample_cmal`` and
        ``sample_cmal_deterministic``). Therefore, during evaluation
        (``BaseTester.evaluate``), evaluation metrics (``NSE``, ``KGE``, etc.) are
        computed after clipping and sample reduction (``tester_sample_reduction``),
        whereas losses (``cmalloss``) are computed on the raw distribution parameters
        before sampling or clipping.
        """
        return self._cfg.get('negative_sample_handling', None)

    @property
    def negative_sample_max_retries(self) -> int:
        return self._get_value_verbose('negative_sample_max_retries')

    @property
    def num_workers(self) -> int:
        return self._cfg.get('num_workers', 0)

    @property
    def number_of_basins(self) -> int:
        return self._get_value_verbose('number_of_basins')

    @number_of_basins.setter
    def number_of_basins(self, num_basins: int):
        self._cfg['number_of_basins'] = num_basins

    @property
    def optimizer(self) -> str:
        return self._get_value_verbose('optimizer')

    @property
    def output_activation(self) -> str:
        return self._cfg.get('output_activation', 'linear')

    @property
    def output_dropout(self) -> float:
        return self._cfg.get('output_dropout', 0.0)

    @property
    def use_swap_memory(self) -> bool | None:
        return self._cfg.get('use_swap_memory', None)

    @property
    def experimental_load_target_features_parallel_processes(self) -> int:
        """Return num processes to load target features' netCDFs in parallel."""
        value = self._cfg.get(
            'experimental_load_target_features_parallel_processes'
        )
        return max(1, value or 1)

    @property
    def predict_last_n(self) -> int:
        return self._get_value_verbose('predict_last_n')

    @property
    def regularization(self) -> list[str | tuple[str, float]]:
        return self._as_default_list(self._cfg.get('regularization', []))

    @property
    def run_dir(self) -> Path:
        return self._cfg.get('run_dir', None)

    @run_dir.setter
    def run_dir(self, folder: Path):
        self._cfg['run_dir'] = folder

    @property
    def save_validation_results(self) -> bool:
        return self._cfg.get('save_validation_results', False)

    @property
    def save_weights_every(self) -> int:
        return self._cfg.get('save_weights_every', 1)

    @property
    def seed(self) -> int:
        return self._cfg.get('seed', None)

    @property
    def statics_data_dir(self) -> Path | list[Path]:
        """Return directory or list of directories for static attributes."""
        for key in ['statics_data_path', 'statics_data_dir', 'data_dir']:
            if key in self._cfg and self._cfg[key]:
                return self._cfg[key]
        return self._get_value_verbose('statics_data_dir')

    @property
    def statics_data_path(self) -> Path | list[Path]:
        return self.statics_data_dir

    @property
    def targets_data_dir(self) -> Path:
        for key in ['targets_data_path', 'targets_data_dir', 'data_dir']:
            if key in self._cfg and self._cfg[key]:
                return self._cfg[key]
        return self._get_value_verbose('targets_data_dir')

    @property
    def targets_data_path(self) -> Path:
        return self.targets_data_dir

    @property
    def dynamics_data_path(self) -> Path | list[Path]:
        return self.dynamics_data_dir

    @seed.setter
    def seed(self, seed: int):
        if self._cfg.get('seed', None) is None:
            self._cfg['seed'] = seed
        else:
            raise RuntimeError(
                "Seed was already specified and can't be replaced"
            )

    @property
    def seq_length(self) -> int:
        return self._get_value_verbose('seq_length')

    @seq_length.setter
    def seq_length(self, val: int) -> None:
        self._cfg['seq_length'] = val

    @property
    def static_attributes(self) -> list[str]:
        return self._as_default_list(self._cfg['static_attributes'])

    @property
    def local_static_attributes(self) -> list[str] | dict[str, list[str]]:
        """Return optional local static catchment attributes or grouped attributes."""
        val = self._cfg.get('local_static_attributes', [])
        if isinstance(val, dict):
            return val
        return self._as_default_list(val)

    @property
    def statics_embedding(self) -> EmbeddingSpec | None:
        return self._get_embedding_spec(self._cfg.get('statics_embedding'))

    @property
    def hindcast_embedding(self) -> EmbeddingSpec | None:
        return self._get_embedding_spec(self._cfg.get('hindcast_embedding'))

    @property
    def forecast_embedding(self) -> EmbeddingSpec | None:
        return self._get_embedding_spec(self._cfg.get('forecast_embedding'))

    @property
    def target_loss_weights(self) -> list[float]:
        return self._cfg.get('target_loss_weights', None)

    @property
    def target_noise_std(self) -> float:
        if (self._cfg.get('target_noise_std', None) is None) or (
            self._cfg['target_noise_std'] == 0
        ):
            return None
        else:
            return self._cfg['target_noise_std']

    @property
    def target_variables(self) -> list[str]:
        return self._cfg['target_variables']

    @property
    def union_mapping(self) -> dict[str, str] | None:
        return self._cfg.get('union_mapping', None)

    @property
    def test_basin_file(self) -> Path:
        return self._get_value_verbose('test_basin_file')

    @property
    def test_end_date(self) -> list[pd.Timestamp]:
        return self._as_default_list(self._get_value_verbose('test_end_date'))

    @property
    def test_start_date(self) -> list[pd.Timestamp]:
        return self._as_default_list(self._get_value_verbose('test_start_date'))

    @property
    def timestep_counter(self) -> bool:
        return self._cfg.get('timestep_counter', False)

    @property
    def train_basin_file(self) -> Path:
        return self._get_value_verbose('train_basin_file')

    @property
    def train_dir(self) -> Path:
        return self._cfg.get('train_dir', None)

    @train_dir.setter
    def train_dir(self, folder: Path):
        self._cfg['train_dir'] = folder

    @property
    def hot_start_path(self) -> Path | None:
        val = self._cfg.get('hot_start_path', None)
        return Path(val).expanduser() if val else None

    @hot_start_path.setter
    def hot_start_path(self, path: str | Path | None) -> None:
        self._cfg['hot_start_path'] = Path(path).expanduser() if path else None

    @property
    def save_state(self) -> bool:
        return bool(self._cfg.get('save_state', False))

    @save_state.setter
    def save_state(self, val: bool) -> None:
        self._cfg['save_state'] = bool(val)

    @property
    def save_state_format(self) -> str:
        """File format used when saving hot-start LSTM states."""
        val = self._cfg.get('save_state_format', 'npz')
        if val is None:
            return 'npz'
        return _normalize_state_format(val)

    @save_state_format.setter
    def save_state_format(self, val: str | None) -> None:
        self._cfg['save_state_format'] = (
            'npz' if val is None else _normalize_state_format(val)
        )

    @property
    def train_end_date(self) -> list[pd.Timestamp]:
        return self._as_default_list(self._get_value_verbose('train_end_date'))

    @property
    def train_start_date(self) -> list[pd.Timestamp]:
        return self._as_default_list(
            self._get_value_verbose('train_start_date')
        )

    @property
    def validate_every(self) -> int:
        if (self._cfg.get('validate_every', None) is None) or (
            self._cfg['validate_every'] < 1
        ):
            return None
        else:
            return self._cfg['validate_every']

    @property
    def allzero_samples_are_invalid(self) -> bool:
        return self._cfg.get('allzero_samples_are_invalid', False)

    @property
    def validate_n_random_basins(self) -> int:
        val = self._cfg.get('validate_n_random_basins', None)
        if val is None or val == 0:
            return 0
        if isinstance(val, bool) or not isinstance(val, int) or val < -1:
            raise ValueError(
                'validate_n_random_basins must be -1 (all basins), 0 '
                f'(disabled), or a positive integer, got {val!r}.'
            )
        return val

    @validate_n_random_basins.setter
    def validate_n_random_basins(self, n_basins: int):
        self._cfg['validate_n_random_basins'] = n_basins

    @property
    def validation_basin_file(self) -> Path:
        return self._get_value_verbose('validation_basin_file')

    @property
    def validation_end_date(self) -> list[pd.Timestamp]:
        return self._as_default_list(
            self._get_value_verbose('validation_end_date')
        )

    @property
    def validation_start_date(self) -> list[pd.Timestamp]:
        return self._as_default_list(
            self._get_value_verbose('validation_start_date')
        )

    def get_period_dates(
        self, period: str
    ) -> tuple[list[pd.Timestamp], list[pd.Timestamp]]:
        """Return validated ``(start_dates, end_dates)`` for ``period``."""
        if period == 'train':
            start_dates, end_dates = self.train_start_date, self.train_end_date
        elif period == 'validation':
            start_dates, end_dates = (
                self.validation_start_date,
                self.validation_end_date,
            )
        elif period == 'test':
            start_dates, end_dates = self.test_start_date, self.test_end_date
        else:
            raise ValueError(f'Unknown period {period}')
        if len(start_dates) != len(end_dates):
            raise ValueError(
                f'Start and end date lists for period {period} must have the '
                'same length.'
            )
        if any(
            start >= end
            for start, end in zip(start_dates, end_dates, strict=True)
        ):
            raise ValueError(
                f'Start dates {start_dates} must be strictly before matched '
                f'end dates {end_dates}.'
            )
        return start_dates, end_dates

    @property
    def verbose(self) -> int:
        """Defines level of verbosity.

        0: Only log info messages, don't show progress bars
        1: Log info messages and show progress bars

        Returns
        -------
        int
            Level of verbosity.
        """
        return self._cfg.get('verbose', 1)

    @property
    def compile(self) -> bool:
        return self._cfg.get('compile', True)

    def _get_embedding_spec(
        self, embedding_spec: dict | None
    ) -> EmbeddingSpec | None:
        if embedding_spec is None:
            return None
        hiddens = self._as_default_list(embedding_spec.get('hiddens', []))
        activation = embedding_spec.get('activation', 'tanh')
        if isinstance(activation, list):
            if len(activation) != len(hiddens):
                raise ValueError(
                    f'Embedding activation list length ({len(activation)}) '
                    f'must match hiddens length ({len(hiddens)}).'
                )
        else:
            activation = [activation] * len(hiddens)
        return EmbeddingSpec(
            type=embedding_spec.get('type', 'fc'),
            hiddens=hiddens,
            activation=activation,
            dropout=embedding_spec.get('dropout', 0.0),
        )


def create_random_name():
    adjectives = (
        'white',
        'black',
        'green',
        'golden',
        'modern',
        'lazy',
        'great',
        'meandering',
        'nervous',
        'demanding',
        'relaxed',
        'dashing',
        'clever',
        'brave',
        'charming',
    )
    nouns = (
        'mississippi',
        'amazon',
        'nile',
        'yangtze',
        'yellow',
        'congo',
        'mekong',
        'otter',
        'frog',
        'trout',
        'beaver',
        'eel',
        'catfish',
        'salmon',
    )

    rng = random.Random(
        datetime.now().timestamp()
    )  # use system time as random seed
    return rng.choice(adjectives) + '-' + rng.choice(nouns)
