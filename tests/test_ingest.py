"""Automated tests for VoltPredict Phase 1 data ingestion and validation."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from src.ingest import (
    clean_and_validate_data,
    download_raw_data,
    load_raw_data,
    run_ingestion,
)


def _make_sample_hourly_df(hours: int = 10, start: str = "2020-01-01T00:00:00Z") -> pd.DataFrame:
    """Build a small, clean hourly DataFrame for unit testing."""
    timestamps = pd.date_range(start=start, periods=hours, freq="1h", tz="UTC")
    return pd.DataFrame(
        {
            "timestamp": timestamps.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "load_mw": [45000.0 + i * 500.0 for i in range(hours)],
        }
    )


def test_clean_valid_hourly_data_passes_unchanged() -> None:
    """Clean hourly input should pass validation with zero anomalies."""
    raw_df = _make_sample_hourly_df(hours=6)

    clean_df, report = clean_and_validate_data(raw_df, source_name="UnitTest")

    assert len(clean_df) == 6
    assert list(clean_df.columns) == ["timestamp", "load_mw"]
    assert report.validation_passed is True
    assert report.all_intervals_exactly_1h is True
    assert report.invalid_timestamps_removed == 0
    assert report.duplicate_timestamps_removed == 0
    assert report.negative_readings_detected == 0
    assert report.interior_missing_values_imputed == 0
    assert report.min_load_mw == pytest.approx(45000.0)
    assert report.max_load_mw == pytest.approx(47500.0)


def test_parses_timestamps_drops_invalid_and_sorts_chronologically() -> None:
    """Malformed timestamps should be dropped and rows sorted chronologically in UTC."""
    raw_df = pd.DataFrame(
        {
            "timestamp": [
                "2020-01-01T02:00:00Z",
                "not-a-timestamp",
                "2020-01-01T01:00:00+01:00",  # Equal to 2020-01-01T00:00:00Z
                "2020-01-01T01:00:00Z",
            ],
            "load_mw": [46000.0, 45500.0, 44000.0, 45000.0],
        }
    )

    clean_df, report = clean_and_validate_data(raw_df, source_name="UnitTest")

    assert report.invalid_timestamps_removed == 1
    assert list(clean_df["timestamp"]) == [
        "2020-01-01T00:00:00Z",
        "2020-01-01T01:00:00Z",
        "2020-01-01T02:00:00Z",
    ]
    assert list(clean_df["load_mw"]) == [44000.0, 45000.0, 46000.0]


def test_removes_duplicate_timestamps() -> None:
    """Duplicate timestamps should be detected and deduplicated."""
    raw_df = _make_sample_hourly_df(hours=4)
    duplicate_row = pd.DataFrame(
        {"timestamp": ["2020-01-01T01:00:00Z"], "load_mw": [99999.0]}
    )
    raw_with_dups = pd.concat([raw_df, duplicate_row], ignore_index=True)

    clean_df, report = clean_and_validate_data(raw_with_dups, source_name="UnitTest")

    assert report.duplicate_timestamps_removed == 1
    assert len(clean_df) == 4
    assert clean_df.loc[1, "load_mw"] == pytest.approx(45500.0)


def test_detects_negative_zero_non_numeric_and_non_finite_readings() -> None:
    """Negative, zero, non-numeric, and infinite values should be flagged and replaced."""
    raw_df = pd.DataFrame(
        {
            "timestamp": [
                "2020-01-01T00:00:00Z",
                "2020-01-01T01:00:00Z",
                "2020-01-01T02:00:00Z",
                "2020-01-01T03:00:00Z",
                "2020-01-01T04:00:00Z",
                "2020-01-01T05:00:00Z",
                "2020-01-01T06:00:00Z",
            ],
            "load_mw": [
                40000.0,
                -1500.0,       # Negative reading
                42000.0,
                0.0,           # Zero reading
                "corrupted",   # Non-numeric string
                np.inf,        # Non-finite reading
                46000.0,
            ],
        }
    )

    clean_df, report = clean_and_validate_data(raw_df, source_name="UnitTest")

    assert report.negative_readings_detected == 1
    assert report.zero_readings_detected == 1
    assert report.non_numeric_readings_detected == 1
    assert report.non_finite_readings_detected == 1
    assert report.interior_missing_values_imputed == 4
    assert report.validation_passed is True
    assert (clean_df["load_mw"] > 0).all()
    # Linear interpolation between 40000 (00:00) and 42000 (02:00) gives 41000 at 01:00
    assert clean_df.loc[1, "load_mw"] == pytest.approx(41000.0)


def test_trims_boundary_nans_and_fills_missing_hourly_gaps() -> None:
    """Leading/trailing NaNs should be trimmed; missing interior hours inserted and imputed."""
    raw_df = pd.DataFrame(
        {
            "timestamp": [
                "2020-01-01T00:00:00Z",  # Leading NaN -> trimmed
                "2020-01-01T01:00:00Z",
                # 02:00 missing -> inserted & interpolated
                "2020-01-01T03:00:00Z",
                "2020-01-01T04:00:00Z",  # Trailing NaN -> trimmed
            ],
            "load_mw": [np.nan, 50000.0, 52000.0, np.nan],
        }
    )

    clean_df, report = clean_and_validate_data(raw_df, source_name="UnitTest")

    assert report.boundary_missing_rows_trimmed == 2
    assert report.non_hourly_gaps_detected == 1
    assert report.missing_hours_inserted == 1
    assert report.interior_missing_values_imputed == 1
    assert report.all_intervals_exactly_1h is True
    assert list(clean_df["timestamp"]) == [
        "2020-01-01T01:00:00Z",
        "2020-01-01T02:00:00Z",
        "2020-01-01T03:00:00Z",
    ]
    assert clean_df.loc[1, "load_mw"] == pytest.approx(51000.0)


def test_removes_off_hour_timestamps() -> None:
    """Timestamps not aligned to exact hours (e.g., 00:30) should be removed and counted."""
    raw_df = pd.DataFrame(
        {
            "timestamp": [
                "2020-01-01T00:00:00Z",
                "2020-01-01T00:30:00Z",
                "2020-01-01T01:00:00Z",
            ],
            "load_mw": [45000.0, 45250.0, 45500.0],
        }
    )

    clean_df, report = clean_and_validate_data(raw_df, source_name="UnitTest")

    assert report.off_hour_timestamps_removed == 1
    assert len(clean_df) == 2
    assert report.all_intervals_exactly_1h is True


def test_rejects_excessively_long_missing_gap() -> None:
    """Missing gaps longer than max_interp_gap_hours should fail loudly instead of fabricating data."""
    raw_df = pd.DataFrame(
        {
            "timestamp": [
                "2020-01-01T00:00:00Z",
                "2020-01-01T12:00:00Z",  # 11 missing hours in between
            ],
            "load_mw": [45000.0, 50000.0],
        }
    )

    with pytest.raises(ValueError, match="gap limit"):
        clean_and_validate_data(raw_df, source_name="UnitTest", max_interp_gap_hours=6)


def test_run_ingestion_end_to_end_saves_clean_csv(tmp_path: Path) -> None:
    """End-to-end ingestion from raw CSV should create a clean processed CSV."""
    raw_csv = tmp_path / "raw_opsd.csv"
    out_csv = tmp_path / "processed" / "grid_load_clean.csv"

    raw_source = pd.DataFrame(
        {
            "utc_timestamp": [
                "2020-01-01T00:00:00Z",
                "2020-01-01T01:00:00Z",
                "2020-01-01T02:00:00Z",
            ],
            "DE_load_actual_entsoe_transparency": [44000.0, 44500.0, 45000.0],
            "unrelated_column": [1, 2, 3],
        }
    )
    raw_source.to_csv(raw_csv, index=False)

    clean_df, report = run_ingestion(
        raw_path=raw_csv,
        output_path=out_csv,
        skip_download=True,
    )

    assert out_csv.exists()
    saved_df = pd.read_csv(out_csv)
    assert len(saved_df) == 3
    assert list(saved_df.columns) == ["timestamp", "load_mw"]
    assert len(clean_df) == 3
    assert report.validation_passed is True
    assert "VOLTPREDICT - DATA QUALITY REPORT" in report.format_report()


def test_load_raw_data_error_handling(tmp_path: Path) -> None:
    """Missing file or missing required columns should raise informative errors."""
    with pytest.raises(FileNotFoundError):
        load_raw_data(tmp_path / "does_not_exist.csv")

    bad_csv = tmp_path / "wrong_columns.csv"
    pd.DataFrame({"foo": [1], "bar": [2]}).to_csv(bad_csv, index=False)

    with pytest.raises(ValueError, match="Required column"):
        load_raw_data(bad_csv)


def test_download_raw_data_streams_and_uses_cache(tmp_path: Path) -> None:
    """download_raw_data should write streamed content and reuse cached file unless forced."""
    dest = tmp_path / "raw.csv"
    mock_response = MagicMock()
    mock_response.__enter__.return_value = mock_response
    mock_response.raise_for_status.return_value = None
    mock_response.iter_content.return_value = [
        b"utc_timestamp,DE_load_actual_entsoe_transparency\n",
        b"2020-01-01T00:00:00Z,45000.0\n",
    ]

    with patch("src.ingest.requests.get", return_value=mock_response) as mock_get:
        downloaded = download_raw_data(url="https://example.org/data.csv", destination=dest)
        assert downloaded == dest
        assert dest.exists()
        assert mock_get.call_count == 1

        # Calling again without force=True should reuse cached file without HTTP call
        download_raw_data(url="https://example.org/data.csv", destination=dest, force=False)
        assert mock_get.call_count == 1
