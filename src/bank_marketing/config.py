"""Configuración centralizada y rutas base del proyecto."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ENV_FILE = PROJECT_ROOT / ".env"

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
RAW_DATA_FILENAME = "bank-additional-full.csv"
RAW_DATA_FILE = RAW_DATA_DIR / RAW_DATA_FILENAME
RAW_CSV_SEPARATOR = ";"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

SQL_DIR = PROJECT_ROOT / "sql"
SCHEMA_SQL_FILE = SQL_DIR / "schema.sql"
BUSINESS_QUERIES_SQL_FILE = SQL_DIR / "business_queries.sql"
BI_VIEWS_SQL_FILE = SQL_DIR / "bi_views.sql"

FIGURE_EX_ANTE_CHANNEL_FATIGUE = "01_ex_ante_channel_and_fatigue.png"
FIGURE_EX_ANTE_MACRO_RISK = "02_ex_ante_macro_and_risk.png"
FIGURE_EX_POST_DURATION_COST = "03_ex_post_call_duration_cost.png"
FIGURE_EX_ANTE_SEGMENTATION = "04_ex_ante_customer_segmentation.png"
FIGURE_EX_ANTE_PCA = "05_ex_ante_pca_projection.png"
