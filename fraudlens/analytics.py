"""Run the named DuckDB queries in sql/analytics.sql against a transactions DataFrame."""

from __future__ import annotations

import re

import duckdb
import pandas as pd

from . import config as C


def named_queries() -> dict[str, str]:
    text = (C.SQL_DIR / "analytics.sql").read_text(encoding="utf-8")
    parts = re.split(r"^-- name: (\w+)\s*$", text, flags=re.M)
    return {parts[i]: parts[i + 1].strip().rstrip(";") for i in range(1, len(parts), 2)}


def run(transactions: pd.DataFrame) -> dict[str, pd.DataFrame]:
    con = duckdb.connect()
    con.register("transactions", transactions)
    out = {name: con.execute(sql).df() for name, sql in named_queries().items()}
    con.close()
    return out
