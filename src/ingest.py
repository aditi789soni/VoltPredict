"""Data ingestion, cleaning, and validation pipeline for VoltPredict.

Downloads real historical hourly electricity grid load data from the
Open Power System Data (OPSD) platform (ENTSO-E Transparency actual load
for Germany), validates and cleans the time series, saves the processed
dataset to ``data/processed/grid_load_clean.csv``, and produces a
structured data-quality report.
"""

from __future__ import annotations

import argparse
import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

LOGGER = logging.getLogger("voltpredict.ingest")

# Official Open Power System Data (OPSD) 60-minute single-index dataset (DOI: 10.25832/time_series/2020-10-06)
DEFAULT_SOURCE_NAME = "Open Power System Data (OPSD) - Time Series 2020-10-06 (Germany Actual Load)"
DEFAULT_OPSD_URL = (
    "https://data.open-power-system-data.org/time_series/2020-10-06/"
    "time_series_60min_singleindex.csv"
)
DEFAULT_TIMESTAMP_COLUMN = "utc_timestamp"
DEFAULT_LOAD_COLUMN = "DE_load_actual_entsoe_transparency"

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RAW_PATH = PROJECT_ROOT / "data" / "raw" / "opsd_time_series_60min_singleindex.csv"
DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / "grid_load_clean.csv"


@dataclass
class DataQualityReport:
    """Summary of raw data issues found and cleaning actions applied."""

    source_name: str
    raw_rows: int
    invalid_timestamps_removed: int
    duplicate_timestamps_removed: int
    off_hour_timestamps_removed: int
    non_numeric_readings_detected: int
    negative_readings_detected: int
    zero_readings_detected: int
    non_finite_readings_detected: int
    raw_missing_values: int
    boundary_missing_rows_trimmed: int
    non_hourly_gaps_detected: int
    missing_hours_inserted: int
    interior_missing_values_imputed: int
    final_rows: int
    start_timestamp: str
    end_timestamp: str
    min_load_mw: float
    max_load_mw: float
    mean_load_mw: float
    median_load_mw: float
    all_intervals_exactly_1h: bool
    validation_passed: bool

    def to_dict(self) -> dict[str, Any]:
        """Return report fields as a plain dictionary."""
        return asdict(self)

    def format_report(self) -> str:
        """Render a beginner-friendly, formatted text report."""
        status = "PASSED" if self.validation_passed else "FAILED"
        interval_status = "YES (100% uniform 1-hour steps)" if self.all_intervals_exactly_1h else "NO"
        lines = [
            "=" * 68,
            "VOLTPREDICT - DATA QUALITY REPORT",
            "=" * 68,
            f"Dataset Source                   : {self.source_name}",
            f"Validation Status                : {status}",
            "-" * 68,
            "RAW INPUT & CLEANING SUMMARY",
            f"  Raw rows loaded                : {self.raw_rows:,}",
            f"  Invalid timestamps removed     : {self.invalid_timestamps_removed:,}",
            f"  Duplicate timestamps removed   : {self.duplicate_timestamps_removed:,}",
            f"  Off-hour timestamps removed    : {self.off_hour_timestamps_removed:,}",
            f"  Non-numeric readings detected  : {self.non_numeric_readings_detected:,}",
            f"  Negative readings detected     : {self.negative_readings_detected:,}",
            f"  Zero readings detected         : {self.zero_readings_detected:,}",
            f"  Non-finite readings detected   : {self.non_finite_readings_detected:,}",
            f"  Raw missing values (NaN)       : {self.raw_missing_values:,}",
            f"  Boundary NaN rows trimmed      : {self.boundary_missing_rows_trimmed:,}",
            f"  Non-hourly gaps detected       : {self.non_hourly_gaps_detected:,}",
            f"  Missing hours inserted         : {self.missing_hours_inserted:,}",
            f"  Interior missing values filled : {self.interior_missing_values_imputed:,}",
            "-" * 68,
            "CLEANED DATASET SUMMARY",
            f"  Final cleaned rows             : {self.final_rows:,}",
            f"  Time span (UTC)                : {self.start_timestamp} -> {self.end_timestamp}",
            f"  Uniform 1-hour intervals       : {interval_status}",
            f"  Minimum load (MW)              : {self.min_load_mw:,.2f}",
            f"  Maximum load (MW)              : {self.max_load_mw:,.2f}",
            f"  Mean load (MW)                 : {self.mean_load_mw:,.2f}",
            f"  Median load (MW)               : {self.median_load_mw:,.2f}",
            "=" * 68,
        ]
        return "\n".join(lines)


def download_raw_data(
    url: str = DEFAULT_OPSD_URL,
    destination: Path = DEFAULT_RAW_PATH,
    force: bool = False,
    timeout_seconds: int = 60,
    chunk_size: int = 1024 * 1024,
) -> Path:
    """Download the raw electricity dataset to disk using streaming I/O.

    Writes to a temporary file first and atomically renames it on success
    so interrupted downloads never leave a corrupted raw CSV behind.
    """
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)

    if destination.exists() and destination.stat().st_size > 0 and not force:
        size_mb = destination.stat().st_size / (1024 * 1024)
        LOGGER.info("Using cached raw dataset at %s (%.2f MB).", destination, size_mb)
        return destination

    LOGGER.info("Downloading real electricity dataset from %s ...", url)
    tmp_path = destination.with_suffix(destination.suffix + ".tmp")

    try:
        with requests.get(url, stream=True, timeout=timeout_seconds) as response:
            response.raise_for_status()
            bytes_written = 0
            with tmp_path.open("wb") as file_obj:
                for chunk in response.iter_content(chunk_size=chunk_size):
                    if chunk:
                        file_obj.write(chunk)
                        bytes_written += len(chunk)

        if bytes_written == 0:
            raise ValueError(f"Downloaded file from {url} is empty (0 bytes).")

        tmp_path.replace(destination)
        LOGGER.info(
            "Download complete: %s (%.2f MB).",
            destination,
            bytes_written / (1024 * 1024),
        )
        return destination
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def load_raw_data(
    raw_path: Path,
    timestamp_col: str = DEFAULT_TIMESTAMP_COLUMN,
    load_col: str = DEFAULT_LOAD_COLUMN,
) -> pd.DataFrame:
    """Load only the required timestamp and electricity load columns from CSV."""
    raw_path = Path(raw_path)
    if not raw_path.exists():
        raise FileNotFoundError(f"Raw dataset file not found: {raw_path}")

    # Inspect header first so we give a clear error if columns are missing.
    header_cols = pd.read_csv(raw_path, nrows=0).columns.tolist()
    missing_cols = [c for c in (timestamp_col, load_col) if c not in header_cols]
    if missing_cols:
        raise ValueError(
            f"Required column(s) {missing_cols} not found in {raw_path}. "
            f"Available sample columns: {header_cols[:10]}"
        )

    df = pd.read_csv(
        raw_path,
        usecols=[timestamp_col, load_col],
        dtype={timestamp_col: "string", load_col: "object"},
        low_memory=False,
    )
    df = df.rename(columns={timestamp_col: "timestamp", load_col: "load_mw"})
    LOGGER.info("Loaded %d raw rows from %s.", len(df), raw_path)
    return df


def clean_and_validate_data(
    raw_df: pd.DataFrame,
    source_name: str = DEFAULT_SOURCE_NAME,
    max_interp_gap_hours: int = 6,
) -> tuple[pd.DataFrame, DataQualityReport]:
    """Clean, validate, and align raw hourly grid load readings to a uniform 1h UTC grid.

    Steps performed:
    1. Parse timestamps into UTC and drop malformed timestamps.
    2. Sort chronologically and remove duplicate timestamps.
    3. Remove off-hour timestamps (timestamps not on exact hour boundaries).
    4. Detect non-numeric, negative, zero, and non-finite load values and mark as missing.
    5. Trim leading and trailing missing rows (avoids boundary extrapolation).
    6. Detect non-hourly gaps and reindex onto a complete 1-hour UTC grid.
    7. Impute short interior gaps (<= ``max_interp_gap_hours``) using time interpolation.
    8. Run strict post-cleaning validations to guarantee output integrity.
    """
    if not {"timestamp", "load_mw"}.issubset(raw_df.columns):
        raise ValueError("Input DataFrame must contain 'timestamp' and 'load_mw' columns.")

    df = raw_df[["timestamp", "load_mw"]].copy()
    raw_rows = len(df)
    if raw_rows == 0:
        raise ValueError("Raw dataset contains 0 rows.")

    # 1. Parse timestamps into UTC
    parsed_ts = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
    invalid_timestamps_removed = int(parsed_ts.isna().sum())
    df["timestamp"] = parsed_ts
    df = df.dropna(subset=["timestamp"]).copy()

    if df.empty:
        raise ValueError("No valid timestamps remained after parsing.")

    # 2. Sort chronologically and remove duplicate timestamps
    df = df.sort_values("timestamp", kind="mergesort").reset_index(drop=True)
    duplicate_mask = df["timestamp"].duplicated(keep="first")
    duplicate_timestamps_removed = int(duplicate_mask.sum())
    df = df.loc[~duplicate_mask].copy()

    # 3. Validate that timestamps lie on exact hourly boundaries (MM=00, SS=00, ns=0)
    off_hour_mask = (
        (df["timestamp"].dt.minute != 0)
        | (df["timestamp"].dt.second != 0)
        | (df["timestamp"].dt.nanosecond != 0)
    )
    off_hour_timestamps_removed = int(off_hour_mask.sum())
    if off_hour_timestamps_removed > 0:
        LOGGER.warning(
            "Removing %d off-hour timestamp(s) not aligned to exact hourly boundaries.",
            off_hour_timestamps_removed,
        )
        df = df.loc[~off_hour_mask].copy()

    if df.empty:
        raise ValueError("No hourly timestamps remained after filtering off-hour entries.")

    # 4. Detect missing, non-numeric, non-finite, negative, and zero readings
    originally_missing_mask = df["load_mw"].isna() | (
        df["load_mw"].astype(str).str.strip().isin(["", "nan", "NaN", "None", "null", "NULL"])
    )
    raw_missing_values = int(originally_missing_mask.sum())

    numeric_load = pd.to_numeric(df["load_mw"], errors="coerce")
    non_numeric_mask = (~originally_missing_mask) & numeric_load.isna()
    non_numeric_readings_detected = int(non_numeric_mask.sum())

    non_finite_mask = numeric_load.notna() & (~np.isfinite(numeric_load.to_numpy(dtype=float)))
    non_finite_readings_detected = int(non_finite_mask.sum())
    numeric_load = numeric_load.mask(non_finite_mask, np.nan)

    negative_mask = numeric_load < 0
    negative_readings_detected = int(negative_mask.sum())

    zero_mask = numeric_load == 0
    zero_readings_detected = int(zero_mask.sum())

    # Convert invalid (<= 0) values to NaN so they cannot distort load statistics or ML models
    numeric_load = numeric_load.mask(negative_mask | zero_mask, np.nan)
    df["load_mw"] = numeric_load.astype(float)

    # 5. Trim leading and trailing NaNs instead of fabricating boundary values
    first_valid_idx = df["load_mw"].first_valid_index()
    last_valid_idx = df["load_mw"].last_valid_index()
    if first_valid_idx is None or last_valid_idx is None:
        raise ValueError("Dataset contains no valid positive electricity load readings.")

    rows_before_trim = len(df)
    df = df.loc[first_valid_idx:last_valid_idx].reset_index(drop=True)
    boundary_missing_rows_trimmed = rows_before_trim - len(df)

    # 6. Validate hourly time intervals & align onto a complete 1-hour UTC grid
    time_diffs = df["timestamp"].diff().dropna()
    non_hourly_gaps_detected = int((time_diffs != pd.Timedelta(hours=1)).sum())

    full_hourly_index = pd.date_range(
        start=df["timestamp"].iloc[0],
        end=df["timestamp"].iloc[-1],
        freq="1h",
        tz="UTC",
    )
    missing_hours_inserted = len(full_hourly_index) - len(df)

    df = df.set_index("timestamp").reindex(full_hourly_index)
    df.index.name = "timestamp"

    # 7. Impute short interior gaps using time-based linear interpolation
    missing_before_imputation = int(df["load_mw"].isna().sum())
    if missing_before_imputation > 0:
        df["load_mw"] = df["load_mw"].interpolate(
            method="time",
            limit=max_interp_gap_hours,
            limit_area="inside",
        )

    remaining_missing = int(df["load_mw"].isna().sum())
    if remaining_missing > 0:
        raise ValueError(
            f"Validation failed: {remaining_missing} missing load reading(s) could not be "
            f"safely imputed within the {max_interp_gap_hours}-hour gap limit."
        )

    interior_missing_values_imputed = missing_before_imputation - remaining_missing
    df = df.reset_index()

    # 8. Strict post-cleaning validation checks
    final_diffs = df["timestamp"].diff().dropna()
    all_intervals_exactly_1h = bool((final_diffs == pd.Timedelta(hours=1)).all())
    no_missing = int(df["load_mw"].isna().sum()) == 0
    no_duplicates = int(df["timestamp"].duplicated().sum()) == 0
    all_positive = bool((df["load_mw"] > 0).all())
    all_finite = bool(np.isfinite(df["load_mw"].to_numpy(dtype=float)).all())
    non_empty = len(df) > 0

    validation_passed = all(
        [
            all_intervals_exactly_1h,
            no_missing,
            no_duplicates,
            all_positive,
            all_finite,
            non_empty,
        ]
    )
    if not validation_passed:
        raise ValueError("Post-cleaning validation checks failed on cleaned grid load data.")

    # Format timestamps cleanly as UTC ISO-8601 strings for portable CSV storage
    clean_df = pd.DataFrame(
        {
            "timestamp": df["timestamp"].dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "load_mw": df["load_mw"].round(3),
        }
    )

    report = DataQualityReport(
        source_name=source_name,
        raw_rows=raw_rows,
        invalid_timestamps_removed=invalid_timestamps_removed,
        duplicate_timestamps_removed=duplicate_timestamps_removed,
        off_hour_timestamps_removed=off_hour_timestamps_removed,
        non_numeric_readings_detected=non_numeric_readings_detected,
        negative_readings_detected=negative_readings_detected,
        zero_readings_detected=zero_readings_detected,
        non_finite_readings_detected=non_finite_readings_detected,
        raw_missing_values=raw_missing_values,
        boundary_missing_rows_trimmed=boundary_missing_rows_trimmed,
        non_hourly_gaps_detected=non_hourly_gaps_detected,
        missing_hours_inserted=missing_hours_inserted,
        interior_missing_values_imputed=interior_missing_values_imputed,
        final_rows=len(clean_df),
        start_timestamp=str(clean_df["timestamp"].iloc[0]),
        end_timestamp=str(clean_df["timestamp"].iloc[-1]),
        min_load_mw=float(clean_df["load_mw"].min()),
        max_load_mw=float(clean_df["load_mw"].max()),
        mean_load_mw=float(clean_df["load_mw"].mean()),
        median_load_mw=float(clean_df["load_mw"].median()),
        all_intervals_exactly_1h=all_intervals_exactly_1h,
        validation_passed=validation_passed,
    )
    return clean_df, report


def save_clean_data(clean_df: pd.DataFrame, output_path: Path = DEFAULT_OUTPUT_PATH) -> Path:
    """Save the validated hourly electricity load DataFrame to CSV."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    clean_df.to_csv(output_path, index=False)
    LOGGER.info("Saved cleaned dataset (%d rows) to %s.", len(clean_df), output_path)
    return output_path


def run_ingestion(
    url: str = DEFAULT_OPSD_URL,
    raw_path: Path = DEFAULT_RAW_PATH,
    output_path: Path = DEFAULT_OUTPUT_PATH,
    timestamp_col: str = DEFAULT_TIMESTAMP_COLUMN,
    load_col: str = DEFAULT_LOAD_COLUMN,
    source_name: str = DEFAULT_SOURCE_NAME,
    force_download: bool = False,
    skip_download: bool = False,
    max_interp_gap_hours: int = 6,
) -> tuple[pd.DataFrame, DataQualityReport]:
    """Execute the complete Phase 1 data ingestion pipeline end-to-end."""
    if not skip_download:
        download_raw_data(url=url, destination=raw_path, force=force_download)

    raw_df = load_raw_data(
        raw_path=raw_path,
        timestamp_col=timestamp_col,
        load_col=load_col,
    )
    clean_df, report = clean_and_validate_data(
        raw_df=raw_df,
        source_name=source_name,
        max_interp_gap_hours=max_interp_gap_hours,
    )
    save_clean_data(clean_df=clean_df, output_path=output_path)
    return clean_df, report


def build_arg_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for running the ingestion pipeline."""
    parser = argparse.ArgumentParser(
        description="VoltPredict data ingestion, cleaning, and validation pipeline."
    )
    parser.add_argument("--url", default=DEFAULT_OPSD_URL, help="Source CSV URL.")
    parser.add_argument(
        "--raw-path",
        type=Path,
        default=DEFAULT_RAW_PATH,
        help="Local file path to save/read the raw CSV.",
    )
    parser.add_argument(
        "--output-path",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="Destination path for the cleaned CSV.",
    )
    parser.add_argument(
        "--timestamp-col",
        default=DEFAULT_TIMESTAMP_COLUMN,
        help="Timestamp column name in the raw CSV.",
    )
    parser.add_argument(
        "--load-col",
        default=DEFAULT_LOAD_COLUMN,
        help="Electricity load column name in the raw CSV.",
    )
    parser.add_argument(
        "--force-download",
        action="store_true",
        help="Re-download raw data even if cached locally.",
    )
    parser.add_argument(
        "--skip-download",
        action="store_true",
        help="Skip downloading and read directly from --raw-path.",
    )
    parser.add_argument(
        "--max-interp-gap-hours",
        type=int,
        default=6,
        help="Maximum consecutive missing hours allowed for time interpolation.",
    )
    return parser


def main() -> None:
    """CLI entry point for Phase 1 data ingestion."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    args = build_arg_parser().parse_args()
    _, report = run_ingestion(
        url=args.url,
        raw_path=args.raw_path,
        output_path=args.output_path,
        timestamp_col=args.timestamp_col,
        load_col=args.load_col,
        force_download=args.force_download,
        skip_download=args.skip_download,
        max_interp_gap_hours=args.max_interp_gap_hours,
    )
    print(report.format_report())


if __name__ == "__main__":
    main()
