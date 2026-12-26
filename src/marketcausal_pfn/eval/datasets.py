"""DuckDB / Polars loaders for real public marketing validation datasets."""

from __future__ import annotations

from pathlib import Path

import duckdb
import polars as pl


def _duckdb_to_polars(con: duckdb.DuckDBPyConnection, query: str) -> pl.DataFrame:
    """Execute a DuckDB SQL query and return a Polars DataFrame without extra arrow deps."""
    cur = con.execute(query)
    cols = [d[0] for d in cur.description]
    rows = cur.fetchall()
    if not rows:
        return pl.DataFrame({c: [] for c in cols})
    return pl.DataFrame(rows, schema=cols, orient="row")


def load_dominicks_category(
    movement_csv: str | Path,
    upc_col: str = "UPC",
    store_col: str = "STORE",
    week_col: str = "WEEK",
    units_col: str = "MOVE",
    price_col: str = "PRICE",
    sale_col: str = "SALE",
    min_weeks: int = 104,
    top_upcs: int | None = None,
    promo_agg: str = "any",
) -> pl.DataFrame:
    """Aggregate Dominick's Finer Foods movement CSV into a Store x Week panel using DuckDB.

    Args:
        top_upcs: If set (e.g. 1 or 5), restrict to the top-K highest-volume UPCs in the
            category so brand-level promo signals are not diluted by dozens of tail SKUs.
        promo_agg: ``"any"`` (MAX binary indicator, default for backward compatibility) or
            ``"share"`` (AVG continuous fraction of active UPCs on deal in [0, 1]).

    Maps Dominick's SALE codes:
      - 'B' -> bonus buy (`deal_B`)
      - 'C' -> coupon (`deal_C`)
      - 'S' -> in-store display / price reduction (`deal_S`)
    """
    path = Path(movement_csv).resolve()
    if not path.exists():
        raise FileNotFoundError(
            f"Dominick's movement file not found: {path}. "
            "Download weekly scanner CSVs from the Chicago Booth Kilts Center."
        )
    agg_fn = "AVG" if promo_agg == "share" else "MAX"
    con = duckdb.connect()
    try:
        if top_upcs is not None and int(top_upcs) > 0:
            upc_cte = f"""
                top_sku AS (
                    SELECT {upc_col} AS upc_id
                    FROM read_csv_auto('{path.as_posix()}')
                    WHERE {units_col} > 0 AND {price_col} > 0
                    GROUP BY {upc_col}
                    ORDER BY SUM(CAST({units_col} AS DOUBLE)) DESC
                    LIMIT {int(top_upcs)}
                ),
                filtered AS (
                    SELECT r.*
                    FROM read_csv_auto('{path.as_posix()}') r
                    INNER JOIN top_sku t ON r.{upc_col} = t.upc_id
                    WHERE r.{units_col} >= 0 AND r.{price_col} > 0
                ),
            """
            src_tbl = "filtered"
        else:
            upc_cte = ""
            src_tbl = f"read_csv_auto('{path.as_posix()}')"

        where_clause = "" if upc_cte else f"WHERE {units_col} >= 0 AND {price_col} > 0"
        query = f"""
            WITH {upc_cte}
            agg AS (
                SELECT
                    {store_col} AS store_id,
                    {week_col} AS week_id,
                    SUM(CAST({units_col} AS DOUBLE)) AS units,
                    SUM(CAST({units_col} AS DOUBLE) * CAST({price_col} AS DOUBLE))
                        / NULLIF(SUM(CAST({units_col} AS DOUBLE)), 0) AS avg_price,
                    {agg_fn}(CASE WHEN UPPER(COALESCE({sale_col}, '')) = 'B' THEN 1.0 ELSE 0.0 END) AS deal_B,
                    {agg_fn}(CASE WHEN UPPER(COALESCE({sale_col}, '')) = 'C' THEN 1.0 ELSE 0.0 END) AS deal_C,
                    {agg_fn}(CASE WHEN UPPER(COALESCE({sale_col}, '')) = 'S' THEN 1.0 ELSE 0.0 END) AS deal_S,
                    COUNT(DISTINCT {upc_col}) AS active_upcs
                FROM {src_tbl}
                {where_clause}
                GROUP BY {store_col}, {week_col}
            ),
            valid_stores AS (
                SELECT store_id
                FROM agg
                GROUP BY store_id
                HAVING COUNT(*) >= {int(min_weeks)}
            )
            SELECT agg.*
            FROM agg
            INNER JOIN valid_stores USING (store_id)
            ORDER BY store_id, week_id
        """
        return _duckdb_to_polars(con, query)
    finally:
        con.close()


def load_dunnhumby_weekly(
    transaction_csv: str | Path,
    causal_csv: str | Path | None = None,
) -> pl.DataFrame:
    """Aggregate Dunnhumby 'The Complete Journey' transactions to weekly totals."""
    tx_path = Path(transaction_csv).resolve()
    if not tx_path.exists():
        raise FileNotFoundError(f"Dunnhumby transaction file not found: {tx_path}")
    con = duckdb.connect()
    try:
        base_sql = f"""
            SELECT
                WEEK_NO AS week_id,
                SUM(SALES_VALUE) AS sales,
                SUM(QUANTITY) AS units,
                SUM(ABS(RETAIL_DISC)) AS retail_disc,
                SUM(ABS(COUPON_DISC)) AS coupon_disc,
                SUM(ABS(COUPON_MATCH_DISC)) AS coupon_match_disc,
                COUNT(DISTINCT household_key) AS active_households
            FROM read_csv_auto('{tx_path.as_posix()}')
            GROUP BY WEEK_NO
            ORDER BY WEEK_NO
        """
        df = _duckdb_to_polars(con, base_sql)
        if causal_csv is not None:
            causal_path = Path(causal_csv).resolve()
            if causal_path.exists():
                causal_sql = f"""
                    SELECT
                        WEEK_NO AS week_id,
                        AVG(CASE WHEN display != '0' THEN 1.0 ELSE 0.0 END) AS display_share,
                        AVG(CASE WHEN mailer != '0' THEN 1.0 ELSE 0.0 END) AS mailer_share
                    FROM read_csv_auto('{causal_path.as_posix()}')
                    GROUP BY WEEK_NO
                    ORDER BY WEEK_NO
                """
                causal_df = _duckdb_to_polars(con, causal_sql)
                df = df.join(causal_df, on="week_id", how="left").fill_null(0.0)
        return df
    finally:
        con.close()


def load_hillstrom(csv_path: str | Path | None = None, target: str = "visit") -> pl.DataFrame:
    """Load the Hillstrom MineThatData Email RCT dataset.

    If `csv_path` is omitted, tries `sklift.datasets.fetch_hillstrom` (optional dependency).
    """
    if csv_path is not None:
        path = Path(csv_path).resolve()
        if not path.exists():
            raise FileNotFoundError(f"Hillstrom CSV not found: {path}")
        return pl.read_csv(path)

    try:
        from sklift.datasets import fetch_hillstrom  # type: ignore[import-untyped]
    except ImportError as exc:
        raise ImportError(
            "Install optional baseline dependencies (`pip install 'marketcausal-pfn[baseline]'`) "
            "or pass a local Hillstrom CSV path."
        ) from exc

    bunch = fetch_hillstrom(target_col=target)
    df = pl.from_pandas(bunch.data)
    df = df.with_columns(
        pl.Series("treatment", bunch.treatment.to_numpy()),
        pl.Series(target, bunch.target.to_numpy()),
    )
    return df


def load_criteo_uplift_slice(
    csv_path: str | Path,
    sample_size: int = 500_000,
    seed: int = 42,
) -> pl.DataFrame:
    """Load a reproducible stratified slice of Criteo Uplift v2 via DuckDB."""
    path = Path(csv_path).resolve()
    if not path.exists():
        raise FileNotFoundError(f"Criteo Uplift CSV not found: {path}")
    con = duckdb.connect()
    try:
        sql = f"""
            SELECT *
            FROM read_csv_auto('{path.as_posix()}')
            USING SAMPLE reservoir({int(sample_size)} ROWS) REPEATABLE ({int(seed)})
        """
        return _duckdb_to_polars(con, sql)
    finally:
        con.close()


def load_mmm_stan_proxy(csv_path: str | Path) -> pl.DataFrame:
    """Load the sibylhe/mmm_stan semi-synthetic 10+ channel proxy dataset."""
    path = Path(csv_path).resolve()
    if not path.exists():
        raise FileNotFoundError(f"mmm_stan CSV not found: {path}")
    return pl.read_csv(path)
