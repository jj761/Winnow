"""Winnow shared core.

Everything in this package is used by BOTH the offline ML code (`winnow_ml`) and the
online services (recsvc, featurizer, ingest). That is the point of the package: one
definition of features, text normalization, re-ranking and interleaving, so offline
evaluation and live serving cannot drift apart.
"""

__version__ = "0.1.0"
