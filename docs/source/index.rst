.. OpenHydroNet documentation master file, created by
   sphinx-quickstart on Mon Aug 17 14:00:15 2020.
   You can adapt this file completely to your liking, but it should at least
   contain the root `toctree` directive.

Welcome to OpenHydroNet's documentation!
===========================================

This is the documentation for the OpenHydroNet Python package.
The source code is available on `GitHub <https://github.com/google-research/flood-forecasting/>`_.

On this documentation page, you'll find a :doc:`quickstart guide <usage/quickstart>` with step-by-step instructions on installation, required datasets, and command-line usage, and a :doc:`v1 to v2 migration guide <usage/migration>` if you are upgrading from v1.
There is also a :doc:`tutorial <tutorial/tutorial>` that walks you through training your first model.
The :doc:`modelzoo <usage/models>` lists the models available in this repository.
The :doc:`configuration reference <usage/config>` documents all config arguments, including the ``assimilation_config`` block for data assimilation, which corrects forecasts of a trained Mean-Embedding-Forecast-LSTM with recent streamflow observations at evaluation time.
The :doc:`catchment delineation guide <usage/catchment_delineation>` explains how to extract watershed boundary polygons directly from DEM flow direction grids.
If you are working with your own watersheds, the :doc:`static attribute extractor guide <usage/static_extractor>` shows how to create Caravan-compatible static attribute tables from watershed boundary files, while the :doc:`gridded weather archives guide <usage/gridded_archives>` and :doc:`MultiMet forcing extractor guide <usage/multimet_extractor>` cover building daily gridded precipitation archives and extracting basin-averaged meteorological time series.
The :doc:`return period calculator guide <usage/return_periods>` explains how to compute USGS Bulletin 17C flood frequency curves, low-outlier thresholds, return-period discharge quantiles, and causal flood-event forecast evaluation metrics.
The :doc:`Models-as-a-Service (MaaS) flood forecast fetcher guide <usage/maas>` explains how to query, align, and compare operational river forecasts across Google FloodHub, Copernicus GloFAS v4, and GEOGLOWS ECMWF v2.
The :doc:`canonical benchmark suite guide <usage/benchmarks>` explains how to run the repository-only verification benchmarks (``python -m benchmarks.<module>``) against reference datasets.
The :doc:`interactive web UI guide <usage/frontend>` explains how to run the repository-only local web application (``python -m frontend.server``).
Finally, the :doc:`API docs <api/openhydronet>` show in-depth information on all modules, classes, and functions within OpenHydroNet.

You might also be interested in our `team's webpage <https://sites.research.google/gr/floodforecasting/>`_.

.. toctree::
   :maxdepth: 2
   :caption: Contents:

   usage/quickstart
   usage/migration
   usage/catchment_delineation
   usage/static_extractor
   usage/gridded_archives
   usage/multimet_extractor
   usage/return_periods
   usage/maas
   usage/benchmarks
   usage/frontend
   usage/models
   tutorial/tutorial
   usage/config
   api/modules
   example-configs/example-configs
