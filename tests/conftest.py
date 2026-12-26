"""Shared test isolation for stateful project registries."""

from pathlib import Path

import pytest


@pytest.fixture(scope="session", autouse=True)
def isolate_evaluation_set_registry(tmp_path_factory):
    """Keep synthetic test cohorts out of the product evaluation registry."""
    from src import evaluation_sets

    original_path = evaluation_sets.REGISTRY_PATH
    test_root = tmp_path_factory.mktemp("customer-ranking-test-registry")
    evaluation_sets.REGISTRY_PATH = Path(test_root) / "outputs" / "metrics" / "evaluation_set_registry.json"
    try:
        yield evaluation_sets.REGISTRY_PATH
    finally:
        evaluation_sets.REGISTRY_PATH = original_path
