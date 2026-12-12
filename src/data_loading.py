"""Data acquisition: load the raw CSVs and verify their shapes against the project brief."""
import pandas as pd

from . import config


def _to_object(df: pd.DataFrame) -> pd.DataFrame:
    """pandas >= 3 reads text as the new 'str' dtype; scikit-learn is happiest with plain object."""
    for c in df.columns:
        if not pd.api.types.is_numeric_dtype(df[c]):
            df[c] = df[c].astype(object)
    return df


def load_raw():
    """Return (train, test) raw DataFrames."""
    train = _to_object(pd.read_csv(config.TRAIN_FILE))
    test = _to_object(pd.read_csv(config.TEST_FILE))
    return train, test


def load_description():
    """The data dictionary is NOT UTF-8 encoded (byte 0x85); it must be read as latin-1."""
    return pd.read_csv(config.DESC_FILE, encoding="latin-1", index_col=0)


def verify_shapes(train: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    """Compare the shapes we actually received with the brief's table."""
    rows = []
    for name, df in (("application_train.csv", train), ("application_test.csv", test)):
        exp = config.EXPECTED_SHAPES[name]
        rows.append({
            "file": name,
            "expected_rows": exp[0], "received_rows": df.shape[0],
            "expected_cols": exp[1], "received_cols": df.shape[1],
            "match": df.shape == exp,
        })
    return pd.DataFrame(rows)
