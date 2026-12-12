"""Central configuration: paths, constants and random seed used by every module."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
FIG_DIR = ROOT / "reports" / "figures"
TABLE_DIR = ROOT / "reports" / "tables"
MODEL_DIR = ROOT / "models"

SLIDES_DIR = ROOT / "slides"

for _d in (RAW_DIR, PROCESSED_DIR, FIG_DIR, TABLE_DIR, MODEL_DIR, SLIDES_DIR):
    _d.mkdir(parents=True, exist_ok=True)

TRAIN_FILE = RAW_DIR / "application_train.csv"
TEST_FILE = RAW_DIR / "application_test.csv"
DESC_FILE = RAW_DIR / "HomeCredit_columns_description.csv"

# Shapes given in the project brief (Dataset Files & Scale table)
EXPECTED_SHAPES = {
    "application_train.csv": (307_511, 122),
    "application_test.csv": (48_744, 121),
}

TARGET = "TARGET"
ID_COL = "SK_ID_CURR"
RANDOM_STATE = 42

# Split proportions: 70 % train, 15 % validation, 15 % held-out test
VAL_SIZE = 0.15
TEST_SIZE = 0.15

# Columns with more missing values than this (measured on the TRAIN split only) are dropped
MISSING_DROP_THRESHOLD = 0.60

# Sentinel used by Home Credit for "not employed / pensioner"
DAYS_EMPLOYED_SENTINEL = 365243

# Amount columns that get Winsorization + log1p
AMOUNT_COLS = ["AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_ANNUITY", "AMT_GOODS_PRICE"]

# High-cardinality categoricals -> in-fold target encoding (+ frequency encoding)
HIGH_CARD_COLS = ["ORGANIZATION_TYPE", "OCCUPATION_TYPE"]

N_FOLDS = 5
