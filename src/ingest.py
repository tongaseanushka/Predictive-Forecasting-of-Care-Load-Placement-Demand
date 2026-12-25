"""Ingest, validate, and calendar-align UAC daily program CSV data."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import load_config, resolve_path


NUMERIC_COLS = ["cbp_intake", "cbp_load", "transfers", "hhs_load", "discharges"]
STOCK_COLS = ["cbp_load", "hhs_load"]
FLOW_COLS = ["cbp_intake", "transfers", "discharges"]


@dataclass(frozen=True)
class IngestResult:
    """Container holding reported data, calendar-aligned frame, and quality report."""

    reported: pd.DataFrame
    aligned: pd.DataFrame
    quality_report: dict[str, Any]


def load_and_validate_raw(
    csv_path: Path | str,
    column_mapping: dict[str, str],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Read raw CSV as strings, validate schema and constraints, and return sorted reported rows.

    Raises ValueError with an actionable message on schema mismatches, duplicate dates,
    unparseable numbers/dates, negative integers, or discharges exceeding HHS load.
    Rows where transfers exceed CBP load are flagged without altering values.
    """
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Raw CSV not found at {path}. Place the source file under data/raw/ before running."
        )

    # Read all columns as strings so trailing blank rows do not coerce integers into floats.
    raw = pd.read_csv(path, dtype=str, keep_default_na=True)
    total_rows = int(len(raw))

    expected_cols = list(column_mapping.keys())
    actual_cols = list(raw.columns)
    if actual_cols != expected_cols:
        raise ValueError(
            "CSV schema mismatch. "
            f"Expected columns {expected_cols}, got {actual_cols}. "
            "Update data.column_mapping in config.yaml or check the raw CSV header."
        )

    blank_mask = raw.isna().all(axis=1)
    blank_rows = int(blank_mask.sum())
    df = raw.loc[~blank_mask].copy()
    reported_rows = int(len(df))

    if reported_rows == 0:
        raise ValueError(f"Raw CSV at {path} contains no non-blank data rows.")

    df = df.rename(columns=column_mapping)

    # Fail loudly if any non-blank row has missing cells in required columns.
    null_counts = df.isna().sum()
    cols_with_nulls = {col: int(cnt) for col, cnt in null_counts.items() if cnt > 0}
    if cols_with_nulls:
        raise ValueError(
            f"Non-blank rows contain missing values in columns {cols_with_nulls}. "
            "Inspect partial rows in the source CSV."
        )

    # Parse dates cleanly.
    try:
        df["date"] = pd.to_datetime(df["date"].str.strip(), format="mixed")
    except Exception as exc:
        raise ValueError(
            f"Failed to parse dates in column 'Date': {exc}. Expected readable date strings."
        ) from exc

    # Check unique dates before sorting.
    dup_mask = df["date"].duplicated(keep=False)
    if dup_mask.any():
        dup_dates = sorted(df.loc[dup_mask, "date"].dt.strftime("%Y-%m-%d").unique().tolist())
        raise ValueError(
            f"Duplicate dates detected in raw CSV: {dup_dates[:10]}. "
            "Deduplicate source records before ingestion."
        )

    # Parse comma-formatted non-negative integers.
    for col in NUMERIC_COLS:
        cleaned = df[col].astype(str).str.strip().str.replace(",", "", regex=False)
        parsed = pd.to_numeric(cleaned, errors="coerce")
        if parsed.isna().any():
            bad_vals = df.loc[parsed.isna(), col].head(5).tolist()
            raise ValueError(
                f"Column '{col}' contains non-numeric values {bad_vals}. "
                "Verify formatting and commas in the raw CSV."
            )
        if not np.all(np.floor(parsed) == parsed):
            raise ValueError(
                f"Column '{col}' must contain whole integers, found fractional values."
            )
        df[col] = parsed.astype("int64")
        if (df[col] < 0).any():
            neg_dates = df.loc[df[col] < 0, "date"].dt.strftime("%Y-%m-%d").tolist()
            raise ValueError(
                f"Column '{col}' contains negative values on dates {neg_dates[:5]}. "
                "Counts of children must be non-negative."
            )

    # Sort ascending by date.
    df = df.sort_values("date").reset_index(drop=True)

    # Check discharges <= hhs_load.
    bad_discharge = df["discharges"] > df["hhs_load"]
    if bad_discharge.any():
        bad_dates = df.loc[bad_discharge, "date"].dt.strftime("%Y-%m-%d").tolist()
        raise ValueError(
            f"Discharges exceed HHS care load on dates {bad_dates[:5]}. "
            "Check source records for data entry errors."
        )

    # Flag (do not alter) transfers > cbp_load.
    df["flag_transfers_gt_cbp_load"] = df["transfers"] > df["cbp_load"]

    ingest_stats: dict[str, Any] = {
        "total_raw_rows": total_rows,
        "blank_rows": blank_rows,
        "reported_rows": reported_rows,
        "duplicate_dates": 0,
        "negative_value_rows": 0,
        "discharges_gt_hhs_load_rows": 0,
        "transfers_gt_cbp_load_count": int(df["flag_transfers_gt_cbp_load"].sum()),
        "transfers_gt_cbp_load_by_year": {
            str(int(yr)): int(cnt)
            for yr, cnt in df.loc[df["flag_transfers_gt_cbp_load"], "date"]
            .dt.year.value_counts()
            .sort_index()
            .items()
        },
        "transfers_gt_cbp_load_sample_dates": (
            df.loc[df["flag_transfers_gt_cbp_load"], "date"]
            .dt.strftime("%Y-%m-%d")
            .head(10)
            .tolist()
        ),
    }
    return df, ingest_stats


def align_calendar(reported_df: pd.DataFrame) -> pd.DataFrame:
    """Reindex reported rows onto a complete daily calendar without filling flows.

    - Raw stock and flow columns remain NaN on unreported days.
    - Adds `is_reported` boolean indicator.
    - Adds causally forward-filled stock columns (`cbp_load_ffill`, `hhs_load_ffill`)
      to support lag features without backfill or interpolation.
    - Adds `days_since_report` (0 on reported days, incrementing by 1 on unreported days).
    """
    if reported_df.empty:
        raise ValueError("Cannot align an empty dataframe.")

    full_dates = pd.date_range(
        start=reported_df["date"].min(),
        end=reported_df["date"].max(),
        freq="D",
    )
    df = reported_df.set_index("date").reindex(full_dates)
    df.index.name = "date"

    df["is_reported"] = df["hhs_load"].notna()
    df["flag_transfers_gt_cbp_load"] = df["flag_transfers_gt_cbp_load"].fillna(False).astype(bool)

    # Keep nullable integer dtype for raw reported values so unreported days stay NA.
    for col in NUMERIC_COLS:
        df[col] = df[col].astype("Int64")

    # Causally forward-filled stock copies for lag computation (never backfilled).
    for col in STOCK_COLS:
        df[f"{col}_ffill"] = df[col].ffill().astype("float64")

    # Net flow observed on reported days only (NaN on unreported days).
    df["net_flow"] = (df["transfers"] - df["discharges"]).astype("Int64")

    # Compute calendar days elapsed since the latest reported date (inclusive of today=0).
    last_report_dates = df.index.to_series().where(df["is_reported"]).ffill()
    df["days_since_report"] = (df.index.to_series() - last_report_dates).dt.days.astype("int64")

    return df.reset_index()


def build_quality_report(
    reported_df: pd.DataFrame,
    aligned_df: pd.DataFrame,
    ingest_stats: dict[str, Any],
    flow_tolerance: int = 5,
) -> dict[str, Any]:
    """Summarize reporting cadence, gaps, flags, and flow-to-census reconciliation."""
    start_date = reported_df["date"].min()
    end_date = reported_df["date"].max()
    calendar_days = int(len(aligned_df))
    reported_days = int(aligned_df["is_reported"].sum())
    missing_days = calendar_days - reported_days

    dow_counts = {
        str(day): int(cnt)
        for day, cnt in reported_df["date"].dt.day_name().value_counts().items()
    }

    gap_days = reported_df["date"].diff().dt.days.dropna().astype(int)
    gap_dist = {str(int(k)): int(v) for k, v in gap_days.value_counts().sort_index().items()}

    # Consecutive-day flow vs census reconciliation check.
    rep = reported_df.sort_values("date").copy()
    rep["prev_date"] = rep["date"].shift(1)
    rep["prev_hhs"] = rep["hhs_load"].shift(1)
    consec = rep[(rep["date"] - rep["prev_date"]).dt.days == 1].copy()
    consec["census_delta"] = consec["hhs_load"] - consec["prev_hhs"]
    consec["net_flow"] = consec["transfers"] - consec["discharges"]
    consec["discrepancy"] = consec["census_delta"] - consec["net_flow"]
    consec["within_tol"] = consec["discrepancy"].abs() <= flow_tolerance

    reconciliation_by_year: dict[str, Any] = {}
    for year, grp in consec.groupby(consec["date"].dt.year):
        reconciliation_by_year[str(int(year))] = {
            "consecutive_pairs": int(len(grp)),
            "within_tolerance_count": int(grp["within_tol"].sum()),
            "within_tolerance_share": round(float(grp["within_tol"].mean()), 4),
            "mean_abs_discrepancy": round(float(grp["discrepancy"].abs().mean()), 2),
            "median_abs_discrepancy": round(float(grp["discrepancy"].abs().median()), 2),
        }

    hhs_summary_by_year: dict[str, Any] = {}
    for year, grp in rep.groupby(rep["date"].dt.year):
        hhs_summary_by_year[str(int(year))] = {
            "reported_days": int(len(grp)),
            "min": int(grp["hhs_load"].min()),
            "mean": round(float(grp["hhs_load"].mean()), 1),
            "max": int(grp["hhs_load"].max()),
        }

    return {
        **ingest_stats,
        "date_range": {
            "start": start_date.strftime("%Y-%m-%d"),
            "end": end_date.strftime("%Y-%m-%d"),
            "calendar_days": calendar_days,
            "reported_days": reported_days,
            "missing_days": missing_days,
            "reporting_coverage_pct": round(100.0 * reported_days / calendar_days, 2),
        },
        "day_of_week_counts": dow_counts,
        "inter_report_gap_days_distribution": gap_dist,
        "hhs_load_overall": {
            "min": int(rep["hhs_load"].min()),
            "max": int(rep["hhs_load"].max()),
            "last": int(rep["hhs_load"].iloc[-1]),
        },
        "hhs_load_by_year": hhs_summary_by_year,
        "flow_reconciliation": {
            "tolerance_children": int(flow_tolerance),
            "total_consecutive_pairs": int(len(consec)),
            "overall_within_tolerance_share": round(float(consec["within_tol"].mean()), 4),
            "by_year": reconciliation_by_year,
        },
    }


def run_ingest(config_path: Path | str | None = None, write_outputs: bool = True) -> IngestResult:
    """Execute full ingestion, validation, calendar alignment, and quality reporting."""
    config = load_config(config_path)
    raw_csv = resolve_path(config["paths"]["raw_csv"])
    processed_dir = resolve_path(config["paths"]["processed_dir"])
    column_mapping: dict[str, str] = config["data"]["column_mapping"]
    flow_tol = int(config["data"].get("flow_reconciliation_tolerance", 5))

    reported, ingest_stats = load_and_validate_raw(raw_csv, column_mapping)
    aligned = align_calendar(reported)
    report = build_quality_report(reported, aligned, ingest_stats, flow_tolerance=flow_tol)

    if write_outputs:
        processed_dir.mkdir(parents=True, exist_ok=True)
        aligned_out = aligned.copy()
        aligned_out["date"] = aligned_out["date"].dt.strftime("%Y-%m-%d")
        aligned_out.to_csv(processed_dir / "clean.csv", index=False)

        with (processed_dir / "data_quality_report.json").open("w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2)

    return IngestResult(reported=reported, aligned=aligned, quality_report=report)


def get_interpolated_eda_series(aligned_df: pd.DataFrame, column: str = "hhs_load") -> pd.Series:
    """Return a time-interpolated daily series strictly for EDA and STL decomposition.

    Never use this output in modeling features or scoring (rules.md rule 7 & 8).
    """
    if column not in aligned_df.columns:
        raise ValueError(f"Column '{column}' not found in aligned dataframe.")
    s = aligned_df.set_index("date")[column].astype("float64")
    s.index = pd.to_datetime(s.index)
    return s.interpolate(method="time")


if __name__ == "__main__":
    result = run_ingest(write_outputs=True)
    print(json.dumps(result.quality_report, indent=2))
