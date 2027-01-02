"""Tabular file loading shared by the Streamlit app and the experiment."""

from __future__ import annotations

import io
import os

import pandas as pd

SUPPORTED_FILE_TYPES = ["csv", "xlsx", "xls", "json", "parquet"]

# The first rule whose source columns exist wins, so a file carrying both
# English and Chinese columns gets a single derived revenue column.
REVENUE_RULES = (
    ("Revenue", ("Quantity", "Price")),
    ("销售额", ("数量", "单价")),
)


def _read_csv(raw: bytes) -> pd.DataFrame:
    """Read CSV text saved by Excel, which is often GB18030 rather than UTF-8."""
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return pd.read_csv(io.BytesIO(raw), encoding="utf-16")
    last_error: UnicodeDecodeError | None = None
    for encoding in ("utf-8-sig", "gb18030"):
        try:
            return pd.read_csv(io.BytesIO(raw), encoding=encoding)
        except UnicodeDecodeError as exc:
            last_error = exc
    raise ValueError("CSV 文件编码无法识别，请另存为 UTF-8 或 GB18030 后重新上传。") from last_error


def derive_revenue(df: pd.DataFrame) -> pd.DataFrame:
    """Derive a revenue column from quantity x price when no revenue column exists."""
    for target, (quantity, price) in REVENUE_RULES:
        if target not in df.columns and {quantity, price}.issubset(df.columns):
            df[target] = pd.to_numeric(df[quantity], errors="coerce") * pd.to_numeric(df[price], errors="coerce")
            break
    return df


def read_data(raw: bytes, filename: str) -> pd.DataFrame:
    """Load a supported tabular file based on its filename extension."""
    suffix = os.path.splitext(filename)[1].lower()
    readers = {
        ".xlsx": pd.read_excel,
        ".xls": pd.read_excel,
        ".json": pd.read_json,
        ".parquet": pd.read_parquet,
    }
    if suffix != ".csv" and suffix not in readers:
        supported = ", ".join(SUPPORTED_FILE_TYPES)
        raise ValueError(f"不支持的文件类型：{suffix or '无扩展名'}。支持：{supported}")
    source = io.BytesIO(raw)
    if suffix in {".xlsx", ".xls"}:
        sheets = pd.read_excel(source, sheet_name=None)
        df = pd.concat(sheets.values(), ignore_index=True)
    elif suffix == ".csv":
        df = _read_csv(raw)
    else:
        df = readers[suffix](source)
    return derive_revenue(df)
