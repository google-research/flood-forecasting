Modelzoo
========

This section provides an overview of the forecasting models available in the library.

Model Heads
-----------
The head of the model is used on top of the model class and relates the outputs of the model to the predicted variable.

Regression
^^^^^^^^^^
:py:class:`openhydronet.model.modelzoo.head.Regression` provides a single layer *regression* head, that includes different activation options for the output.

CMAL & CMAL Deterministic
^^^^^^^^^^^^^^^^^^^^^^^^^
:py:class:`openhydronet.model.modelzoo.head.CMAL` implements a *Countable Mixture of Asymmetric Laplacians* head -- a mixture density network with asymmetric Laplace distributions as components. Setting ``head: cmal`` draws ``n_samples`` Monte Carlo realizations during evaluation, whereas ``head: cmal_deterministic`` uses the same CMAL parameters to produce 10 deterministic summary points (the analytical mixture mean at index ``0`` followed by quantiles ``0.1`` through ``0.9`` via :py:mod:`openhydronet.model.utils.cmal_deterministic`).

Model Classes
-------------

BaseModel
^^^^^^^^^
Abstract base class from which all models derive. Do not use this class for model training.

.. _handoff-forecast-lstm:

Handoff-Forecast-LSTM
^^^^^^^^^^^^^^^^^^^^^
:py:class:`openhydronet.model.modelzoo.handoff_forecast_lstm.HandoffForecastLSTM` is a forecasting model
that uses a state-handoff to transition from a hindcast sequence (LSTM)
model to a forecast sequence (LSTM) model. The hindcast model is run from the past up to present
(the issue time of the forecast) and then passes the cell state and hidden state of the LSTM into
a (nonlinear) handoff network, which is then used to initialize the cell state and hidden state of a
new LSTM that rolls out over the forecast period.

This is a former production model that was previously used for the `Google FloodHub <https://sites.research.google/floods/>`__. 
It is described in detail in [Nearing2024]_.

This model does not support missing-input feature dropout (``supports_missing_inputs = False``) or data assimilation (its ``supported_assimilation_components`` is empty).

.. _mean-embedding-forecast-lstm:

Mean-Embedding-Forecast-LSTM
^^^^^^^^^^^^^^^^^^^^^^^^^^^^
:py:class:`openhydronet.model.modelzoo.mean_embedding_forecast_lstm.MeanEmbeddingForecastLSTM` is a forecasting
model that uses separate embedding networks for hindcast and forecast inputs. It aggregates these inputs
using masked means before passing them into respective LSTMs for the hindcast and forecast periods.

This replicates the 2025 generation of `Google FloodHub <https://sites.research.google/floods/>`__ (a former operational model superseded by a newer release).
It is described in detail in [Gauch2025]_.

**Missing-input dropout.** Because dynamic inputs are aggregated through masked mean embeddings, this model sets ``supports_missing_inputs = True`` and can be trained with ``nan_sequence_probability`` and ``nan_streak_probability`` (:py:mod:`openhydronet.model.training.input_dropout`).

**Local-input fine-tuning.** When fine-tuning a pre-trained global checkpoint, this model supports attaching both new local dynamic products (in ``hindcast_inputs`` / ``forecast_inputs``) and optional local static attribute groups (in ``local_static_attributes``). Newly added dynamic product embeddings and zero-initialized ``local_static_embeddings_fc`` networks—added as a residual to the pre-trained ``static_embedding_fc`` output so epoch-0 predictions match the base checkpoint exactly—are initialized automatically on top of the checkpoint weights, while ``finetune_modules`` controls which product embeddings or core submodules are unfrozen. See ``pretrained-models/Pretrained-Models-README.md`` for an end-to-end example.

**Data assimilation.** This is the only model that supports gradient-based data assimilation
(:py:mod:`openhydronet.model.evaluation.assimilation`). At evaluation/inference time with
``--assimilate``, the embeddings listed in ``supported_assimilation_components`` --
``static_embedding``, ``hindcast_embedding`` and ``forecast_embedding`` -- are optimized per forecast
issue date so that the model output matches recent observations in an assimilation window, with a
background term pulling them towards their unassimilated values; the model weights are unchanged.
Dynamic embeddings are overridden after the masked mean, i.e. where each LSTM consumes them, and
overrides never cover the forecast horizon. See the ``assimilation_config`` block in :doc:`config`.

Fine-Tuning a Pre-Trained Model
-------------------------------

OpenHydroNet ships two ready-to-use fine-tuning configurations in ``example-configs/`` that build on the pre-trained global ``MeanEmbeddingForecastLSTM`` checkpoint (``pretrained-models/google-floodhub-settings-110-epochs``):

1. Target Fine-Tuning (``example-configs/finetune-target-config.yml``)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Use target fine-tuning when you have local streamflow observations and want to adapt the model's static attribute interpreter and output head while keeping the global weather embeddings and LSTM backbone frozen.

1. Copy ``example-configs/finetune-target-config.yml`` and update ``dynamics_data_dir``, ``targets_data_dir``, ``statics_data_dir``, and the basin list paths (always override data paths explicitly so fine-tuning does not inherit paths stored in ``base_run_dir/config.yml``). If you omit ``ERA5_LAND`` from ``dynamics_data_dir``, also set ``union_mapping: {}`` to clear the gap-fill mapping inherited from ``base_run_dir/config.yml``.
2. Keep ``finetune_modules`` focused on ``static_embedding_fc`` and ``head`` with a smaller learning rate (for example ``initial_learning_rate: 0.0005``).
3. Launch fine-tuning and evaluate the adapted checkpoint:

.. code-block:: bash

   openhydronet-run finetune --config-file example-configs/finetune-target-config.yml
   openhydronet-run evaluate --run-dir ./runs/finetune-target-example_<DDMM_HHMMSS>

2. Local-Input Fine-Tuning (``example-configs/finetune-input-config.yml``)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Use local-input fine-tuning when you want to add new regional weather forcings (such as Daymet, local radar, or regional NWP forecasts) or optional local static attributes to a pre-trained ``MeanEmbeddingForecastLSTM`` without re-scaling or overwriting the global product embeddings.

1. Organize each new local dynamic product under ``<local_dyn>/<PRODUCT_UPPER>/timeseries.zarr`` (for example ``/path/to/local_dyn/DAYMET/timeseries.zarr``) and pass both the global MultiMet store and your local directory as a list in ``dynamics_data_dir``. If you omit ``ERA5_LAND`` from ``dynamics_data_dir``, also set ``union_mapping: {}`` to clear the gap-fill mapping inherited from ``base_run_dir/config.yml``.
2. Set ``nan_handling_method: masked_mean`` and append the new products to ``hindcast_inputs`` and/or ``forecast_inputs`` (unused base products are dropped cleanly, and missing dates or basins are masked automatically).
3. List only the newly added product embeddings under ``finetune_modules`` (and optionally add ``local_static_attributes`` with ``local_static_embeddings_fc`` — zero-initialized as a residual onto ``static_embedding_fc`` so epoch-0 predictions match the base checkpoint — or uncomment ``static_embedding_fc`` / ``head`` to adapt them jointly):

.. code-block:: yaml

   finetune_modules:
     hindcast_embeddings_fc:
       - daymet
     forecast_embeddings_fc:
       - gefs_reforecast
     # local_static_embeddings_fc: true
     # static_embedding_fc: true
     # head: true

4. Launch local-input fine-tuning:

.. code-block:: bash

   openhydronet-run finetune --config-file example-configs/finetune-input-config.yml

See ``pretrained-models/Pretrained-Models-README.md`` for full checkpoint details and additional fine-tuning tips.

Implementing a new model
^^^^^^^^^^^^^^^^^^^^^^^^
The listing below shows the skeleton of a template model you can use to start implementing your own model.

**Crucial Steps:**

1.  **Inherit from BaseModel:** Your class must inherit from :py:class:`openhydronet.model.modelzoo.basemodel.BaseModel`.
2.  **Define module_parts:** You must define a list called ``module_parts`` containing the names of the sub-modules (e.g., LSTMs, Linear layers) in your class. This is required for the fine-tuning logic to know which parts of the model to freeze or unfreeze.
3.  **Register the Model:** Once implemented, you must modify :py:func:`openhydronet.model.modelzoo.get_model` to instantiate your class when its name is found in the config.
4.  **(Optional) Missing-input support:** If your model can consume dynamic input tensors containing ``NaN`` values (for example via masked mean embeddings), set ``supports_missing_inputs = True`` on the class so :py:class:`~openhydronet.model.training.basetrainer.BaseTrainer` allows training with ``nan_sequence_probability`` / ``nan_streak_probability`` (see :py:mod:`openhydronet.model.training.input_dropout`). :py:class:`~openhydronet.model.training.input_dropout.InputDropout` guarantees that every timestep with at least one valid group before dropout retains at least one valid group afterward in each active pool (hindcast, forecast overlap/horizon, and shared groups in the horizon when forecast-only groups exist); timesteps already all-``NaN`` in the source data remain ``NaN``.
5.  **(Optional) Data assimilation hooks:** A model only supports data assimilation if it implements the
    hooks the engine in :py:mod:`openhydronet.model.evaluation.assimilation` relies on (see
    :py:class:`openhydronet.model.modelzoo.basemodel.BaseModel` and
    :py:class:`~openhydronet.model.modelzoo.mean_embedding_forecast_lstm.MeanEmbeddingForecastLSTM` for a reference):

    - ``supported_assimilation_components``: class attribute with the names of the internal tensors that may be
      overridden (empty by default, which disables DA for the model).
    - ``validate_assimilation_components(names)``: raises ``ValueError`` for unsupported names (inherited from
      ``BaseModel``; usually no override is needed).
    - ``forward(data, return_embeddings=True)``: additionally returns the supported components in the output dict.
    - ``forward(data, assimilation_overrides={name: tensor}, assimilation_slice=(start, end))``: uses the given
      tensors instead of the internal components; time-varying components (``[B, T, ...]``) are passed for the
      window ``[start, end)`` of the model's time axis only, static components (``[B, ...]``) as a whole.
    - ``point_prediction(outputs)``: reduces the model outputs to a single ``[B, T, n_targets]`` tensor (delegates
      to the head by default).

.. code-block:: python

    import torch

    from openhydronet.model.modelzoo.basemodel import BaseModel


    class TemplateModel(BaseModel):

        # The `module_parts` variable is a list of all of the different model components.
        # You must construct and name these components. This is necessary in order to freeze
        # and unfreeze individual components for fine tuning.
        module_parts = [...]

        def __init__(self, cfg: dict):
            """Initialize the model

            Each model receives as only input the config dictionary. From this, the entire model can be implemented.

            Each Model inherits from the BaseModel, which implements some universal functionality. The basemodel also
            defines the output_size, which can be used here as a given attribute (self.output_size)

            Parameters
            ----------
            cfg : dict
                Configuration of the run, read from the config file with some additional keys (such as number of basins).
            """
            super(TemplateModel, self).__init__(cfg=cfg)

            ###########################
            # Create model parts here #
            ###########################

        def forward(self, data: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
            """Forward pass through the model
          
            Parameters
            ----------
            - 'x_d_hindcast': Hindcast dynamic inputs 
              Shape: [batch, seq_length, features]
            - 'x_d_forecast': Forecast dynamic inputs 
              Shape: [batch, lead_time, features]
            - 'x_s': Static inputs 
              Shape: [batch, features]
            
            Returns
            -------
            dict[str, torch.Tensor]
                The dictionary must contain the key 'y_hat' with predictions.
                Shape: [batch, seq_length, num_targets]
            """

            ###############################
            # Implement forward pass here #
            ###############################
            
            # Example forward pass (remove when you add your own modeling logic)
            hindcast = data['x_d_hindcast']
            forecast = data['x_d_forecast']
            statics = data['x_s']
            
            # ... implement your forecasting logic here ...
            
            # Example placeholder output (remove when you add your own modeling logic)
            batch_size, seq_len, _ = hindcast.shape
            output = torch.zeros(batch_size, seq_len, self.output_size)

            return {'y_hat': output}

References
^^^^^^^^^^

.. [Nearing2024] Nearing, Grey, et al. "`Global prediction of extreme floods in ungauged watersheds <https://www.nature.com/articles/s41586-024-07145-1>`_." Nature (2024).

.. [Gauch2025] Gauch, Martin, et al. "`How to deal with missing input data <https://hess.copernicus.org/articles/29/6221/2025/>`_." Hydrology and Earth System Sciences (2025).
