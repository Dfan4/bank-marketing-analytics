"""Configuración centralizada y rutas base del proyecto."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
RAW_DATA_FILENAME = "bank-additional-full.csv"
RAW_DATA_FILE = RAW_DATA_DIR / RAW_DATA_FILENAME
RAW_CSV_SEPARATOR = ";"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
