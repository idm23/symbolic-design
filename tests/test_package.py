"""The package installs and imports."""

import importlib
from importlib.metadata import version


def test_package_imports() -> None:
    """The package resolves from the environment it was installed into."""
    assert importlib.import_module("symbolic_design").__name__ == "symbolic_design"


def test_distribution_is_installed() -> None:
    """The distribution is installed under its published name."""
    assert version("symbolic-design") == "0.1.0"
