"""
InsightStream — Polars data processor.
Handles CSV/Parquet with lazy evaluation, Smart Summary for LLM, and aggregation for visualization.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import polars as pl


def load_dataset(path: str | Path) -> pl.LazyFrame:
    """Load CSV or Parquet as a LazyFrame for memory-efficient processing up to ~1GB."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pl.scan_csv(path, infer_schema_length=10_000)
    if suffix in (".parquet", ".pq"):
        return pl.scan_parquet(path)
    raise ValueError(f"Unsupported format: {suffix}. Use .csv or .parquet.")


def collect_for_ui(lf: pl.LazyFrame, max_rows: int | None = 100_000) -> pl.DataFrame:
    """Materialize a LazyFrame with an optional row limit to avoid browser lag."""
    if max_rows is not None:
        lf = lf.head(max_rows)
    return lf.collect()


def get_smart_summary(path: str | Path) -> dict[str, Any]:
    """
    Extract a Smart Summary for the LLM: column names, dtypes, 3 sample rows, null counts.
    Does NOT send the full dataset — only schema and minimal samples.
    """
    lf = load_dataset(path)
    # Collect only what we need: schema + small sample + null counts
    df_sample = lf.head(5).collect()

    schema = {c: str(d) for c, d in zip(df_sample.columns, df_sample.dtypes)}
    sample_rows = df_sample.head(3).to_dicts()
    # Null counts: run a lightweight aggregation on the lazy frame
    null_exprs = [pl.col(c).is_null().sum().alias(c) for c in df_sample.columns]
    null_counts = lf.select(null_exprs).collect().row(0)
    null_map = dict(zip(df_sample.columns, null_counts))

    row_count = lf.select(pl.len()).collect().item()

    return {
        "column_names": list(schema.keys()),
        "data_types": schema,
        "sample_rows": sample_rows,
        "null_counts": null_map,
        "total_rows": row_count,
    }


def smart_summary_to_text(summary: dict[str, Any]) -> str:
    """Format Smart Summary as text for the LLM prompt."""
    lines = [
        "## Schema",
        f"Columns: {', '.join(summary['column_names'])}",
        "Types: " + json.dumps(summary["data_types"], indent=2),
        "",
        "## Null counts per column",
        json.dumps(summary["null_counts"], indent=2),
        "",
        f"Total rows: {summary['total_rows']}",
        "",
        "## Sample rows (first 3)",
    ]
    for i, row in enumerate(summary["sample_rows"], 1):
        lines.append(f"Row {i}: {row}")
    return "\n".join(lines)


def get_aggregated_for_chart(
    df: pl.DataFrame,
    x: str | None,
    y: str | None,
    agg: str = "count",
    max_groups: int = 500,
) -> pl.DataFrame:
    """
    Group and aggregate before passing to Plotly to prevent browser lag.
    Handles nulls by dropping nulls in key columns or filling for numeric.
    """
    if df.is_empty():
        return df

    # Work on a copy; handle nulls for key columns
    out = df.clone()
    for col in [c for c in (x, y) if c and c in out.columns]:
        if out[col].dtype in (pl.Float64, pl.Float32, pl.Int64, pl.Int32, pl.UInt32):
            out = out.with_columns(pl.col(col).fill_null(0))
        else:
            out = out.filter(pl.col(col).is_not_null())

    if x and x not in out.columns:
        return pl.DataFrame()
    if y and y not in out.columns:
        return pl.DataFrame()

    if not x and not y:
        return out.head(max_groups)

    if x and y and x != y:
        agg_expr = _agg_expr(y, agg)
        grouped = out.group_by(x).agg(agg_expr).sort("value", descending=True)
        return grouped.head(max_groups)
    if x:
        grouped = out.group_by(x).agg(pl.len().alias("count")).sort("count", descending=True)
        return grouped.head(max_groups)

    return out.head(max_groups)


def _agg_expr(col: str, op: str) -> pl.Expr:
    if op == "sum":
        return pl.col(col).sum().alias("value")
    if op == "avg":
        return pl.col(col).mean().alias("value")
    if op == "count":
        return pl.len().alias("value")
    return pl.col(col).sum().alias("value")


def compute_metric(df: pl.DataFrame, column: str, op: str) -> float | int:
    """Compute a single metric (sum, avg, count) for a column, with null-safe behavior."""
    if column not in df.columns:
        return 0
    if op == "sum":
        return df[column].fill_null(0).sum()
    if op == "avg":
        return float(df[column].drop_nulls().mean()) if df[column].drop_nulls().len() else 0
    if op == "count":
        return df.height
    return 0
