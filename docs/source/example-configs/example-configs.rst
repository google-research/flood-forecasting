Example Configuration Files
===========================

The ``example-configs/`` directory contains reference configuration files in YAML format. These files define the experimental setups for different model architectures and datasets used in Google's former operational forecasting systems.

Overview
~~~~~~~~

The configurations provided here serve two primary purposes:

* **Former Operational Replication:** Replicating the exact or near-exact settings used by former Google FloodHub operational models.
* **Benchmarking:** Providing stable baselines for model development and evaluation on standard datasets like CAMELS-US.

Configuration Files
~~~~~~~~~~~~~~~~~~~
.. list-table::
   :widths: 30 20 50
   :header-rows: 1

   * - File Name
     - Model Architecture
     - Description

   * - ``floodhub-settings-config.yml``
     - :mod:`~openhydronet.model.modelzoo.mean_embedding_forecast_lstm`
     - Near-identical replication of the 2025 FloodHub generation (former operational model, superseded by a newer release).

   * - ``handoff-forecast-lstm-config.yml``
     - :mod:`~openhydronet.model.modelzoo.handoff_forecast_lstm`
     - Configuration for the former (2024 generation) operational model described in the Nature (2024) paper.

   * - ``camels-multimet-mean-embedding-forecast-lstm-config.yml``
     - :mod:`~openhydronet.model.modelzoo.mean_embedding_forecast_lstm`
     - Optimized for benchmarking on the CAMELS-US (531 basins) dataset. Used as a core development reference.

   * - ``camels-multimet-mean-embedding-forecast-lstm-assimilation-config.yml``
     - :mod:`~openhydronet.model.modelzoo.mean_embedding_forecast_lstm`
     - CAMELS-US Mean-Embedding benchmark configuration extended with a commented ``assimilation_config`` block for evaluation-time gradient-based data assimilation.

   * - ``camels-multimet-handoff-forecast-lstm-config.yml``
     - :mod:`~openhydronet.model.modelzoo.handoff_forecast_lstm`
     - Benchmarking configuration for the State Handoff model tailored for the CAMELS-US (531 basins) dataset.

   * - ``template_hot_start_config.yml``
     - :mod:`~openhydronet.model.modelzoo.handoff_forecast_lstm`
     - Template configuration for hot-start inference (``seq_length: 0``, ``batch_size: 1``, ``hot_start_path`` / ``save_state`` / ``save_state_format``).

   * - ``finetune-target-config.yml``
     - :mod:`~openhydronet.model.modelzoo.mean_embedding_forecast_lstm`
     - Target fine-tuning configuration adapting a pre-trained global checkpoint (``base_run_dir``) to local streamflow observations by updating only ``static_embedding_fc`` and ``head``.

   * - ``finetune-input-config.yml``
     - :mod:`~openhydronet.model.modelzoo.mean_embedding_forecast_lstm`
     - Local-input fine-tuning configuration attaching new local weather products (e.g., ``daymet``, ``gefs_reforecast``) to a pre-trained global checkpoint under ``nan_handling_method: masked_mean`` while keeping pre-trained global product embeddings frozen.


Former Operational Models
~~~~~~~~~~~~~~~~~~~~~~~~~

FloodHub 2025 (Mean Embeddings)
-------------------------------

The ``floodhub-settings-config.yml`` file defines the 2025 FloodHub generation settings (a former operational model superseded by a newer release). It utilizes the :mod:`~openhydronet.model.modelzoo.mean_embedding_forecast_lstm` model, which handles multiple meteorological products by averaging their latent representations.

FloodHub 2024 (State Handoff)
-----------------------------

The ``handoff-forecast-lstm-config.yml`` file provides the settings for the previous operational generation. It focuses on transferring internal LSTM states (hidden and cell states) from a hindcast period to a forecast period via the :mod:`~openhydronet.model.modelzoo.handoff_forecast_lstm` architecture.

Benchmarking & Development
~~~~~~~~~~~~~~~~~~~~~~~~~~

The configurations prefixed with ``camels-multimet-`` are specifically designed for testing on the CAMELS-US dataset. These CAMELS experiments are used internally by the Google team to verify that system updates do not degrade model performance.

Fine-Tuning
~~~~~~~~~~~

The two ``finetune-*.yml`` configurations adapt the shipped pre-trained global checkpoint (``pretrained-models/google-floodhub-settings-110-epochs``) using ``openhydronet-run finetune``:

* ``finetune-target-config.yml`` performs **target fine-tuning** on local streamflow observations by unfreezing only ``static_embedding_fc`` and ``head`` while keeping all weather embeddings and LSTM weights frozen.
* ``finetune-input-config.yml`` performs **local-input fine-tuning** by supplying both the global MultiMet store and a local Zarr product directory in ``dynamics_data_dir``, adding new local weather products (such as ``daymet`` and ``gefs_reforecast``) under ``nan_handling_method: masked_mean``, and training only the new product embeddings (with ``static_embedding_fc`` and ``head`` optionally uncommentable). See :doc:`../usage/models` for a step-by-step walkthrough.
