"""Shared helpers.

`load(name)` returns the module to test: normally mlscratch/<name>.py, but if
the environment variable DRILL_FILE points to a practice file (set by
drill.py), that file is tested instead.

`implemented(fn)` turns NotImplementedError into a skip, so the suite stays
green until you write each algorithm.
"""
import importlib
import importlib.util
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def load(name):
    drill = os.environ.get("DRILL_FILE")
    if drill and os.environ.get("DRILL_ALGO") == name:
        spec = importlib.util.spec_from_file_location(f"drill_{name}", drill,
                                                      submodule_search_locations=None)
        mod = importlib.util.module_from_spec(spec)
        mod.__package__ = "mlscratch"  # lets `from .decision_tree import ...` work
        spec.loader.exec_module(mod)
        return mod
    return importlib.import_module(f"mlscratch.{name}")


def implemented(call, *args, **kwargs):
    try:
        return call(*args, **kwargs)
    except NotImplementedError:
        pytest.skip("not implemented yet")


@pytest.fixture
def rng():
    return np.random.default_rng(0)
