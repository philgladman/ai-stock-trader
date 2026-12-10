"""Read cached daily Parquet data with an optional exclusive session cutoff."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


def read_daily_table(path: Path, cut_before: date | str | pd.Timestamp | None = None) -> pa.Table:
    if cut_before is None:
        return pq.read_table(path)
    schema = pq.read_schema(path)
    index_columns = (schema.pandas_metadata or {}).get("index_columns", [])
    if len(index_columns) != 1 or not isinstance(index_columns[0], str):
        raise ValueError("bounded Parquet reads require a stored date index")
    index = index_columns[0]
    index_type = schema.field(index).type
    cut = pd.Timestamp(cut_before).tz_localize(None).normalize()
    if pa.types.is_timestamp(index_type):
        if index_type.tz is not None:
            cut = cut.tz_localize("America/New_York").tz_convert(index_type.tz)
        boundary: date = cut.to_pydatetime()
    elif pa.types.is_date(index_type):
        boundary = cut.date()
    else:
        raise ValueError("bounded Parquet reads require a date or timestamp index")
    return pq.read_table(path, filters=[(index, "<", boundary)])
