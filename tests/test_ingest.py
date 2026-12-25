"""Tests for Phase 1 data ingestion, validation, and calendar alignment."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.config import load_config, resolve_path
from src.ingest import align_calendar, load_and_validate_raw, run_ingest


def _default_mapping() -> dict[str, str]:
    return load_config()["data"]["column_mapping"]


def _write_csv(path: Path, lines: list[str]) -> Path:
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_parse_commas_blank_rows_and_descending_order(tmp_path: Path) -> None:
    """Parsing handles comma-formatted numbers, blank rows, and descending dates."""
    csv_file = _write_csv(
        tmp_path / "sample.csv",
        [
            "Date,Children apprehended and placed in CBP custody*,Children in CBP custody,"
            "Children transferred out of CBP custody,Children in HHS Care,Children discharged from HHS Care",
            '"December 21, 2025",6,18,11,"2,484",14',
            '"December 18, 2025",11,50,6,"2,472",16',
            ",,,,,",
            ",,,,,",
        ],
    )
    df, stats = load_and_validate_raw(csv_file, _default_mapping())

    assert stats["total_raw_rows"] == 4
    assert stats["blank_rows"] == 2
    assert stats["reported_rows"] == 2
    assert df["date"].dt.strftime("%Y-%m-%d").tolist() == ["2025-12-18", "2025-12-21"]
    assert df["hhs_load"].tolist() == [2472, 2484]
    assert not df["flag_transfers_gt_cbp_load"].any()


def test_schema_change_fails_loudly(tmp_path: Path) -> None:
    """Renamed or missing columns raise ValueError loudly."""
    csv_file = _write_csv(
        tmp_path / "bad_schema.csv",
        [
            "Date,WrongCol,Children in CBP custody,Children transferred out of CBP custody,"
            "Children in HHS Care,Children discharged from HHS Care",
            '"December 21, 2025",6,18,11,"2,484",14',
        ],
    )
    with pytest.raises(ValueError, match="CSV schema mismatch"):
        load_and_validate_raw(csv_file, _default_mapping())


def test_validation_rules_and_transfer_flag(tmp_path: Path) -> None:
    """Duplicates, negatives, and discharges > hhs_load fail; transfers > cbp_load is flagged only."""
    mapping = _default_mapping()

    # Duplicate date
    dup_csv = _write_csv(
        tmp_path / "dup.csv",
        [
            ",".join(mapping.keys()),
            '"December 21, 2025",6,18,11,"2,484",14',
            '"December 21, 2025",6,18,11,"2,484",14',
        ],
    )
    with pytest.raises(ValueError, match="Duplicate dates"):
        load_and_validate_raw(dup_csv, mapping)

    # Discharges > hhs_load
    bad_dis_csv = _write_csv(
        tmp_path / "dis.csv",
        [
            ",".join(mapping.keys()),
            '"December 21, 2025",6,18,11,"10",14',
        ],
    )
    with pytest.raises(ValueError, match="Discharges exceed HHS care load"):
        load_and_validate_raw(bad_dis_csv, mapping)

    # transfers > cbp_load is flagged without altering values
    flag_csv = _write_csv(
        tmp_path / "flag.csv",
        [
            ",".join(mapping.keys()),
            '"December 21, 2025",6,10,25,"2,484",14',
        ],
    )
    df, stats = load_and_validate_raw(flag_csv, mapping)
    assert stats["transfers_gt_cbp_load_count"] == 1
    assert bool(df.loc[0, "flag_transfers_gt_cbp_load"]) is True
    assert int(df.loc[0, "transfers"]) == 25
    assert int(df.loc[0, "cbp_load"]) == 10


def test_calendar_alignment_does_not_fill_flows(tmp_path: Path) -> None:
    """Unreported days keep flows/raw stocks as NA, forward-fill stock copies causally, track gaps."""
    mapping = _default_mapping()
    csv_file = _write_csv(
        tmp_path / "gaps.csv",
        [
            ",".join(mapping.keys()),
            '"December 21, 2025",6,18,11,"2,484",14',
            '"December 18, 2025",11,50,6,"2,472",16',
        ],
    )
    reported, _ = load_and_validate_raw(csv_file, mapping)
    aligned = align_calendar(reported)

    assert len(aligned) == 4  # Dec 18, 19, 20, 21
    assert aligned["is_reported"].tolist() == [True, False, False, True]
    assert aligned["days_since_report"].tolist() == [0, 1, 2, 0]

    # Unreported days stay NA for raw values and flows
    assert pd.isna(aligned.loc[1, "transfers"])
    assert pd.isna(aligned.loc[1, "discharges"])
    assert pd.isna(aligned.loc[1, "hhs_load"])

    # Causal forward-fill on stock helper columns
    assert aligned["hhs_load_ffill"].tolist() == [2472.0, 2472.0, 2472.0, 2484.0]
    assert aligned["cbp_load_ffill"].tolist() == [50.0, 50.0, 50.0, 18.0]


def test_real_dataset_ingest_matches_exit_criteria() -> None:
    """Real raw CSV produces 720 reported rows from 2023-01-12 to 2025-12-21."""
    config = load_config()
    raw_path = resolve_path(config["paths"]["raw_csv"])
    if not raw_path.exists():
        pytest.skip("Raw CSV not present.")

    res = run_ingest(write_outputs=False)
    rep = res.reported
    aligned = res.aligned
    qr = res.quality_report

    assert len(rep) == 720
    assert qr["blank_rows"] == 450
    assert qr["total_raw_rows"] == 1170
    assert qr["date_range"]["start"] == "2023-01-12"
    assert qr["date_range"]["end"] == "2025-12-21"
    assert qr["date_range"]["calendar_days"] == 1075
    assert qr["date_range"]["missing_days"] == 355
    assert qr["transfers_gt_cbp_load_count"] == 86
    assert len(aligned) == 1075
