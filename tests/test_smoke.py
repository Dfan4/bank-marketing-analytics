"""Pruebas iniciales para verificar la configuración del proyecto."""

from bank_marketing import __version__
from bank_marketing.config import (
    FIGURES_DIR,
    PROCESSED_DATA_DIR,
    PROJECT_ROOT,
    RAW_DATA_DIR,
)


def test_package_version_is_defined() -> None:
    assert isinstance(__version__, str)
    assert __version__ != ""


def test_project_directories_exist() -> None:
    assert PROJECT_ROOT.is_dir()
    assert RAW_DATA_DIR.is_dir()
    assert PROCESSED_DATA_DIR.is_dir()
    assert FIGURES_DIR.is_dir()
