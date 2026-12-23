"""The Code view of a data pipeline: the pipeline as a script for its framework.

- ``writer``: ``CodeWriter``, a framework's code for the steps it runs, and helpers for writing it.
- ``python`` / ``pandas``: the writers of the built-in frameworks. A plugin framework brings its own
  (``frameworks.DataFramework.code``).
- ``script``: ``write_script``, which puts the steps in run order and shows the steps the framework does not run
  (sources, image steps, splits, outputs) as comments.
"""
