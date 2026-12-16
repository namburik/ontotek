"""Offline test harness: no OpenMetadata, Postgres, Cube or Ollama needed.

server.py builds its ontology snapshot at import time via
loader.ontology_loader.build_ontology, which needs live services and env vars.
A stub loader module is registered in sys.modules *before* server is
imported, so the tests control exactly what the store loads.
"""
import os
import sys
import types

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "app"))
sys.path.insert(0, ROOT)

os.environ.setdefault("ONTOLOGY_TTL_SECONDS", "0")  # no lazy reloads mid-test
# The synthetic ontologies use made-up tables; test_policy.py covers the real file.
os.environ["ONTOTEK_POLICY_PATH"] = os.path.join(ROOT, "tests", "policy.yaml")

import pytest  # noqa: E402

import fixtures  # noqa: E402

_stub = types.ModuleType("loader.ontology_loader")
_stub.current = fixtures.small_ontology()
_stub.fail = False
_stub.existing_values = set()


def _build_ontology():
    if _stub.fail:
        raise RuntimeError("OpenMetadata unreachable")
    return _stub.current


def _value_exists(service, schema, table, column, value, is_array=False):
    return value in _stub.existing_values


_stub.build_ontology = _build_ontology
_stub.value_exists = _value_exists
_loader_pkg = types.ModuleType("loader")
_loader_pkg.ontology_loader = _stub
sys.modules["loader"] = _loader_pkg
sys.modules["loader.ontology_loader"] = _stub

import server  # noqa: E402


@pytest.fixture
def loader_stub():
    return _stub


@pytest.fixture
def use_ontology(loader_stub):
    """use_ontology(raw) -> the refreshed snapshot; restores the small one after."""
    def _use(raw):
        loader_stub.current = raw
        return server.refresh_ontology()

    yield _use
    loader_stub.fail = False
    loader_stub.existing_values = set()
    loader_stub.current = fixtures.small_ontology()
    server.refresh_ontology()
