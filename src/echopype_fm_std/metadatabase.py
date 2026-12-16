"""Sailbuoy / platform metadatabase: GPS tracks and survey IDs.

The metadatabase (e.g. ``data/positions/sailbuoy_metadatabase.db``) is the
reference for *where* each platform was and *which survey* it belonged to:

``track_points``
    One row per platform and UTC timestamp, with position, distance and speed
    from the previous point, the ``survey_id`` and whether the point was
    measured or interpolated, and the track file it came from
    (``source_file``). ``navigation.py`` reads this table to add positions to
    RAW files, and ``acoustic_db.py`` reads it to link every RAW file to a
    survey.
``track_files``
    One row per imported track file: path, size, checksum, time span, number
    of points (and how many were new), the surveys its points belong to, and
    when it was imported. Re-importing a file updates its row.
``autopilot_log`` / ``datalogger_log``
    Every line of the Sailbuoy autopilot (``SB…A…``) and datalogger
    (``SB…D…``) files with all their columns (velocity, heading, leak, CT,
    WBT, ECO3, …), keyed by platform and ``timestamp_utc`` and tagged with
    ``survey_id`` and ``source_file``. A column that first appears in a newer
    file is added to the table; columns missing from a file stay NULL.
``survey_summary`` (view)
    One row per survey: start/end time, median position, distance and speed.

Survey IDs are ``<PLATFORM>_<YEAR>_<NNN>``. A new survey starts when there is
a gap of more than ``--survey-gap-days`` (default 3) between consecutive track
points. Imports are incremental: points already stored are skipped, and new
points that follow the platform's latest stored point within the gap continue
its survey instead of starting a new one. Positions are interpolated to a
regular interval (default 60 s) inside each survey, but never across gaps
longer than ``--max-interpolation-hours``; a measured point replaces an
interpolated point with the same timestamp.

Moved from ``echoedge2/metadatabase/import_tracks.py``. Unlike the original,
any number of track files can be imported at once, and the survey assignment
and distance/speed calculations are vectorised for large track files.

Example::

    echopype-fm-meta import-tracks --db data/positions/sailbuoy_metadatabase.db \\
        --platform SAILOR1 SB1810A3.txt SB1810D3.txt

The track files must contain the columns ``time``, ``lat`` and ``long`` (case
and the delimiter are detected; Sailbuoy exports are tab-separated).
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import re
import sqlite3
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

SURVEY_GAP_DAYS = 3
DEFAULT_INTERPOLATION_SECONDS = 60
DEFAULT_MAX_INTERPOLATION_HOURS = 2
EARTH_RADIUS_M = 6_371_000.0
TIMESTAMP_FORMAT = "%Y-%m-%dT%H:%M:%SZ"
TRACK_COLUMNS = [
    "platform",
    "survey_id",
    "timestamp_utc",
    "latitude",
    "longitude",
    "distance_m",
    "speed_ms",
    "is_interpolated",
    "source_file",
    "created_at",
]

SCHEMA = """
CREATE TABLE IF NOT EXISTS track_points (
    id INTEGER PRIMARY KEY,
    platform TEXT,
    survey_id TEXT,
    timestamp_utc TEXT,
    latitude REAL,
    longitude REAL,
    distance_m REAL,
    speed_ms REAL,
    is_interpolated INTEGER,
    source_file TEXT,
    created_at TEXT,
    UNIQUE(platform, timestamp_utc)
);
CREATE INDEX IF NOT EXISTS idx_track_points_survey ON track_points(survey_id);

CREATE TABLE IF NOT EXISTS track_files (
    id INTEGER PRIMARY KEY,
    platform TEXT NOT NULL,
    file_name TEXT NOT NULL,          -- = track_points.source_file
    file_path TEXT,                   -- absolute path at the last import
    file_size_bytes INTEGER,
    file_sha256 TEXT,                 -- changes when the file content changes
    first_timestamp_utc TEXT,
    last_timestamp_utc TEXT,
    n_points INTEGER,                 -- valid points in the file
    n_points_new INTEGER,             -- of these, not yet in the database at the last import
    survey_ids TEXT,                  -- comma-separated surveys of the file's points
    log_type TEXT,                    -- A (autopilot_log), D (datalogger_log) or NULL
    n_log_rows INTEGER,               -- lines with a valid time
    n_log_rows_new INTEGER,           -- of these, added to the log table at the last import
    imported_at_utc TEXT NOT NULL,
    UNIQUE(platform, file_name)
);
"""

# Raw logger lines, one table per logger type. File columns are added on demand.
LOG_TABLES = {"A": "autopilot_log", "D": "datalogger_log"}
LOG_TABLE_SCHEMA = """
CREATE TABLE IF NOT EXISTS {table} (
    id INTEGER PRIMARY KEY,
    platform TEXT NOT NULL,
    timestamp_utc TEXT NOT NULL,
    survey_id TEXT,
    source_file TEXT,
    latitude REAL,
    longitude REAL,
    UNIQUE(platform, timestamp_utc)
);
CREATE INDEX IF NOT EXISTS idx_{table}_survey ON {table}(survey_id);
"""
LOG_BASE_COLUMNS = ("id", "platform", "timestamp_utc", "survey_id", "source_file",
                    "latitude", "longitude")
# Logger type from the file name: SB1810A3.txt -> A, SB2530D-2.txt -> D.
_LOG_TYPE_FROM_NAME = re.compile(r"^SB\d+([AD])", re.IGNORECASE)

# Points that do not come from a track file.
_NOT_FILES = ("interpolated", "database_anchor")

# Distance only counts steps below 2 m/s: faster steps are GPS jumps or tows.
SURVEY_SUMMARY_VIEW = """
CREATE VIEW survey_summary AS
WITH survey_rows AS (
    SELECT survey_id, platform, timestamp_utc, latitude, longitude, distance_m, speed_ms
    FROM track_points
    WHERE survey_id IS NOT NULL
),
latitude_ranked AS (
    SELECT survey_id, latitude,
        ROW_NUMBER() OVER (PARTITION BY survey_id ORDER BY latitude) AS row_number,
        COUNT(*) OVER (PARTITION BY survey_id) AS row_count
    FROM survey_rows WHERE latitude IS NOT NULL
),
longitude_ranked AS (
    SELECT survey_id, longitude,
        ROW_NUMBER() OVER (PARTITION BY survey_id ORDER BY longitude) AS row_number,
        COUNT(*) OVER (PARTITION BY survey_id) AS row_count
    FROM survey_rows WHERE longitude IS NOT NULL
),
speed_ranked AS (
    SELECT survey_id, speed_ms,
        ROW_NUMBER() OVER (PARTITION BY survey_id ORDER BY speed_ms) AS row_number,
        COUNT(*) OVER (PARTITION BY survey_id) AS row_count
    FROM survey_rows WHERE speed_ms IS NOT NULL
),
latitude_medians AS (
    SELECT survey_id, AVG(latitude) AS median_latitude
    FROM latitude_ranked
    WHERE row_number IN ((row_count + 1) / 2, (row_count + 2) / 2)
    GROUP BY survey_id
),
longitude_medians AS (
    SELECT survey_id, AVG(longitude) AS median_longitude
    FROM longitude_ranked
    WHERE row_number IN ((row_count + 1) / 2, (row_count + 2) / 2)
    GROUP BY survey_id
),
speed_medians AS (
    SELECT survey_id, AVG(speed_ms) AS median_speed_ms
    FROM speed_ranked
    WHERE row_number IN ((row_count + 1) / 2, (row_count + 2) / 2)
    GROUP BY survey_id
),
survey_stats AS (
    SELECT
        survey_id,
        MAX(platform) AS platform,
        MIN(timestamp_utc) AS start_time,
        MAX(timestamp_utc) AS end_time,
        unixepoch(MAX(timestamp_utc)) - unixepoch(MIN(timestamp_utc)) AS total_elapsed_seconds,
        COALESCE(
            SUM(CASE WHEN speed_ms < 2.0 THEN COALESCE(distance_m, 0.0) ELSE 0.0 END), 0.0
        ) AS total_distance_m,
        AVG(speed_ms) AS mean_speed_ms
    FROM survey_rows
    GROUP BY survey_id
)
SELECT
    survey_stats.survey_id,
    survey_stats.start_time,
    survey_stats.end_time,
    latitude_medians.median_latitude,
    longitude_medians.median_longitude,
    survey_stats.platform,
    survey_stats.total_elapsed_seconds,
    survey_stats.total_distance_m,
    survey_stats.mean_speed_ms,
    speed_medians.median_speed_ms
FROM survey_stats
LEFT JOIN latitude_medians USING (survey_id)
LEFT JOIN longitude_medians USING (survey_id)
LEFT JOIN speed_medians USING (survey_id)
"""


# --------------------------------------------------------------------------- utils


def utc_now_string() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime(TIMESTAMP_FORMAT)


def format_timestamp_utc(series: pd.Series) -> pd.Series:
    return series.dt.strftime(TIMESTAMP_FORMAT)


def ensure_utc_timestamp(value: object) -> pd.Timestamp:
    timestamp = pd.Timestamp(value)
    if timestamp.tzinfo is None:
        return timestamp.tz_localize("UTC")
    return timestamp.tz_convert("UTC")


def haversine_distance_m(lat1, lon1, lat2, lon2):
    """Great-circle distance in metres; accepts scalars or numpy arrays."""
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    d_phi = phi2 - phi1
    d_lambda = np.radians(np.asarray(lon2) - np.asarray(lon1))
    a = np.sin(d_phi / 2.0) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(d_lambda / 2.0) ** 2
    return EARTH_RADIUS_M * 2.0 * np.arctan2(np.sqrt(a), np.sqrt(1.0 - a))


# ------------------------------------------------------------------------ database


def connect(db_path: str | Path) -> sqlite3.Connection:
    """Open the metadatabase, creating its tables if needed."""
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(db_path)
    con.executescript(SCHEMA)
    for table in LOG_TABLES.values():
        con.executescript(LOG_TABLE_SCHEMA.format(table=table))
    _add_missing_columns(
        con,
        "track_files",
        {"log_type": "TEXT", "n_log_rows": "INTEGER", "n_log_rows_new": "INTEGER"},
    )
    con.commit()
    _backfill_track_files(con)
    return con


def _quote(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _table_columns(con: sqlite3.Connection, table: str) -> list[str]:
    return [row[1] for row in con.execute(f"PRAGMA table_info({_quote(table)})")]


def _add_missing_columns(con: sqlite3.Connection, table: str, columns: dict[str, str]) -> None:
    """Add columns (name -> SQL type) that the table does not have yet."""
    existing = {c.lower() for c in _table_columns(con, table)}
    for name, sql_type in columns.items():
        if name.lower() not in existing:
            con.execute(f"ALTER TABLE {_quote(table)} ADD COLUMN {_quote(name)} {sql_type}")
            existing.add(name.lower())


def _backfill_track_files(con: sqlite3.Connection) -> None:
    """List files already imported (e.g. before ``track_files`` existed).

    Runs only while ``track_files`` is empty. Path, size and checksum are
    unknown for such files and stay NULL until the file is imported again.
    """
    if con.execute("SELECT 1 FROM track_files LIMIT 1").fetchone():
        return
    with con:
        con.execute(
            f"""
            INSERT INTO track_files (platform, file_name, first_timestamp_utc,
                last_timestamp_utc, n_points, n_points_new, survey_ids, imported_at_utc)
            SELECT platform, source_file, MIN(timestamp_utc), MAX(timestamp_utc),
                COUNT(*), COUNT(*), GROUP_CONCAT(DISTINCT survey_id),
                COALESCE(MIN(created_at), '{utc_now_string()}')
            FROM track_points
            WHERE is_interpolated = 0 AND source_file IS NOT NULL
                AND source_file NOT IN {_NOT_FILES}
            GROUP BY platform, source_file
            """
        )


def refresh_survey_summary_view(con: sqlite3.Connection) -> None:
    with con:
        con.execute("DROP VIEW IF EXISTS survey_summary")
        con.execute(SURVEY_SUMMARY_VIEW)


# -------------------------------------------------------------------------- input


def load_track_csv(path: Path) -> pd.DataFrame:
    """Read one track file with its original headers (whitespace stripped).

    The delimiter is detected. Empty columns pandas names ``Unnamed: n`` (from
    trailing delimiters) are dropped, as are repeated headers.
    """
    frame = pd.read_csv(path, sep=None, engine="python")
    frame = frame.rename(columns={c: str(c).strip() for c in frame.columns})
    unnamed = [c for c in frame.columns if c.startswith("Unnamed:") and frame[c].isna().all()]
    frame = frame.drop(columns=unnamed)
    lower = pd.Index([c.lower() for c in frame.columns])
    return frame.loc[:, ~lower.duplicated()]


def _required_columns(raw: pd.DataFrame, path: Path) -> dict[str, str]:
    """Map time/lat/long (any case) to the file's own header names."""
    by_lower = {c.lower(): c for c in raw.columns}
    missing = {"time", "lat", "long"} - set(by_lower)
    if missing:
        raise ValueError(f"{path} is missing required columns: {sorted(missing)}")
    return {key: by_lower[key] for key in ("time", "lat", "long")}


def track_points_from_raw(raw: pd.DataFrame, path: Path, platform: str) -> pd.DataFrame:
    """Valid points (time, lat, long) of one track file."""
    cols = _required_columns(raw, path)
    frame = pd.DataFrame(
        {
            "platform": platform,
            "timestamp_utc": pd.to_datetime(raw[cols["time"]], utc=True, errors="coerce"),
            "latitude": pd.to_numeric(raw[cols["lat"]], errors="coerce"),
            "longitude": pd.to_numeric(raw[cols["long"]], errors="coerce"),
            "source_file": Path(path).name,
        }
    )
    return frame.dropna(subset=["timestamp_utc", "latitude", "longitude"])


def read_track_file(path: Path, platform: str) -> pd.DataFrame:
    """Valid points (time, lat, long) of one track file."""
    return track_points_from_raw(load_track_csv(path), path, platform)


def read_track_files(paths: Sequence[Path], platform: str) -> pd.DataFrame:
    """Combine track files into one frame sorted by time, one row per timestamp."""
    return combine_track_frames([read_track_file(Path(p), platform) for p in paths])


def combine_track_frames(frames: Sequence[pd.DataFrame]) -> pd.DataFrame:
    if not frames:
        return pd.DataFrame(
            columns=["platform", "timestamp_utc", "latitude", "longitude", "source_file"]
        )
    combined = pd.concat(frames, ignore_index=True).sort_values("timestamp_utc", kind="stable")
    return combined.drop_duplicates(subset=["timestamp_utc"], keep="first").reset_index(drop=True)


# ------------------------------------------------------------------------ surveys


@dataclass
class ExistingState:
    timestamps: set[str] = field(default_factory=set)
    latest_row: dict | None = None
    max_sequence_by_year: dict[int, int] = field(default_factory=dict)


def load_existing_state(con: sqlite3.Connection, platform: str) -> ExistingState:
    """Measured timestamps, the latest measured point and survey numbers in use."""
    existing = pd.read_sql_query(
        "SELECT timestamp_utc, survey_id, latitude, longitude FROM track_points "
        "WHERE platform = ? AND is_interpolated = 0",
        con,
        params=(platform,),
    )
    if existing.empty:
        return ExistingState()
    existing["timestamp_utc"] = pd.to_datetime(existing["timestamp_utc"], utc=True, errors="coerce")
    existing = existing.dropna(subset=["timestamp_utc"]).sort_values("timestamp_utc")

    max_sequence: dict[int, int] = {}
    for survey_id in existing["survey_id"].dropna().unique():
        try:
            _, year, sequence = str(survey_id).rsplit("_", 2)
            year_i, sequence_i = int(year), int(sequence)
        except ValueError:
            continue
        max_sequence[year_i] = max(max_sequence.get(year_i, 0), sequence_i)

    latest = existing.iloc[-1].to_dict() if not existing.empty else None
    return ExistingState(
        timestamps=set(format_timestamp_utc(existing["timestamp_utc"])),
        latest_row=latest,
        max_sequence_by_year=max_sequence,
    )


def remove_existing(frame: pd.DataFrame, existing_timestamps: set[str]) -> pd.DataFrame:
    if frame.empty or not existing_timestamps:
        return frame.copy()
    keep = ~format_timestamp_utc(frame["timestamp_utc"]).isin(existing_timestamps)
    return frame.loc[keep].reset_index(drop=True)


def assign_surveys(
    frame: pd.DataFrame,
    platform: str,
    state: ExistingState,
    survey_gap_days: float = SURVEY_GAP_DAYS,
) -> tuple[pd.DataFrame, pd.Series | None]:
    """Give every new point a survey ID; return the anchor row when continuing one.

    The first new point continues the platform's latest stored survey if it
    follows the latest stored point by at most the gap. Every later gap larger
    than ``survey_gap_days`` starts a new survey, numbered per year.
    """
    assigned = frame.sort_values("timestamp_utc", kind="stable").reset_index(drop=True).copy()
    assigned["is_interpolated"] = 0
    if assigned.empty:
        assigned["survey_id"] = pd.Series(dtype="object")
        return assigned, None

    gap = pd.Timedelta(days=survey_gap_days)
    starts = (assigned["timestamp_utc"].diff() > gap).to_numpy().copy()
    anchor: pd.Series | None = None
    continuing_id: str | None = None
    latest = state.latest_row
    if latest is not None:
        latest_time = ensure_utc_timestamp(latest["timestamp_utc"])
        first_time = assigned.at[0, "timestamp_utc"]
        if latest_time < first_time and first_time - latest_time <= gap:
            continuing_id = latest["survey_id"]
            anchor = pd.Series(
                {
                    "platform": platform,
                    "survey_id": continuing_id,
                    "timestamp_utc": latest_time,
                    "latitude": float(latest["latitude"]),
                    "longitude": float(latest["longitude"]),
                    "source_file": "database_anchor",
                    "is_interpolated": 0,
                }
            )
    starts[0] = continuing_id is None

    next_sequence = dict(state.max_sequence_by_year)
    segment_ids: list[str] = [] if continuing_id is None else [continuing_id]
    for year in assigned.loc[starts, "timestamp_utc"].dt.year:
        sequence = next_sequence.get(int(year), 0) + 1
        next_sequence[int(year)] = sequence
        segment_ids.append(f"{platform}_{int(year)}_{sequence:03d}")
    segment = np.cumsum(starts) - (1 if continuing_id is None else 0)
    assigned["survey_id"] = np.asarray(segment_ids, dtype=object)[segment]
    return assigned, anchor


# ------------------------------------------------------------------ interpolation


def interpolate_survey(
    group: pd.DataFrame,
    interpolation_seconds: int,
    max_interpolation_hours: float = DEFAULT_MAX_INTERPOLATION_HOURS,
    anchor_row: pd.Series | None = None,
) -> pd.DataFrame:
    """Add positions at a regular interval inside one survey (0 = no interpolation)."""
    if group.empty:
        return group.copy()
    working = group.sort_values("timestamp_utc").copy()
    if anchor_row is not None:
        working = pd.concat([pd.DataFrame([anchor_row]), working], ignore_index=True)
    working = working.drop_duplicates(subset=["timestamp_utc"], keep="first")
    working = working.sort_values("timestamp_utc").set_index("timestamp_utc")
    measured = working.index

    if interpolation_seconds <= 0 or len(measured) < 2:
        result = working.copy()
    else:
        max_gap = pd.Timedelta(hours=max_interpolation_hours)
        interval = pd.to_timedelta(interpolation_seconds, unit="s")
        targets = [measured]
        for start, end in zip(measured[:-1], measured[1:]):
            if end - start <= max_gap and end - start > interval:
                targets.append(pd.date_range(start, end, freq=interval, tz="UTC"))
        index = targets[0].append(targets[1:]).unique().sort_values()
        result = working.reindex(index)
        for column in ("latitude", "longitude"):
            result[column] = (
                result[column].astype(float).interpolate(method="time", limit_area="inside")
            )

    result["platform"] = group["platform"].iloc[0]
    result["survey_id"] = group["survey_id"].iloc[0]
    if "source_file" in result:
        result["source_file"] = result["source_file"].ffill().bfill().fillna("interpolated")
    else:
        result["source_file"] = "interpolated"
    result["is_interpolated"] = (~result.index.isin(measured)).astype(int)
    result.index.name = "timestamp_utc"
    result = result.reset_index()
    result.loc[result["is_interpolated"] == 1, "source_file"] = "interpolated"
    return result


def calculate_distance_speed(frame: pd.DataFrame) -> pd.DataFrame:
    """Distance (m) and speed (m/s) from the previous point of the same survey."""
    result = frame.sort_values(["survey_id", "timestamp_utc"], kind="stable")
    result = result.reset_index(drop=True)
    previous = result.groupby("survey_id", sort=False)[
        ["latitude", "longitude", "timestamp_utc"]
    ].shift()
    distance = haversine_distance_m(
        previous["latitude"].to_numpy(float),
        previous["longitude"].to_numpy(float),
        result["latitude"].to_numpy(float),
        result["longitude"].to_numpy(float),
    )
    elapsed = (result["timestamp_utc"] - previous["timestamp_utc"]).dt.total_seconds()
    result["distance_m"] = distance
    with np.errstate(divide="ignore", invalid="ignore"):
        speed = np.where(elapsed.to_numpy() > 0, distance / elapsed.to_numpy(), np.nan)
    result["speed_ms"] = speed
    return result


def build_output_frame(
    new_rows: pd.DataFrame,
    anchor_row: pd.Series | None,
    interpolation_seconds: int,
    max_interpolation_hours: float = DEFAULT_MAX_INTERPOLATION_HOURS,
) -> pd.DataFrame:
    """Interpolate each survey and add distance and speed, ready for insertion."""
    if new_rows.empty:
        return new_rows.copy()
    outputs = []
    anchor_time = None
    for _, group in new_rows.groupby("survey_id", sort=False):
        anchor = anchor_row if anchor_row is not None and group.index.min() == 0 else None
        if anchor is not None:
            anchor_time = ensure_utc_timestamp(anchor["timestamp_utc"])
        outputs.append(
            interpolate_survey(group, interpolation_seconds, max_interpolation_hours, anchor)
        )
    final = calculate_distance_speed(pd.concat(outputs, ignore_index=True))
    if anchor_time is not None:
        # The anchor is already stored; it was only used for continuity.
        final = final.loc[final["timestamp_utc"] != anchor_time]
    return final.sort_values("timestamp_utc").reset_index(drop=True)


# ------------------------------------------------------------------------- output


def write_track_points(con: sqlite3.Connection, frame: pd.DataFrame) -> int:
    """Insert rows; a measured point replaces an interpolated one at the same time."""
    if frame.empty:
        return 0
    out = frame.copy()
    out["timestamp_utc"] = format_timestamp_utc(out["timestamp_utc"])
    out["created_at"] = utc_now_string()
    out = out[TRACK_COLUMNS].astype(object).where(out[TRACK_COLUMNS].notna(), None)
    rows = list(out.itertuples(index=False, name=None))
    measured = [(r[0], r[2]) for r in rows if r[7] == 0]
    with con:
        con.executemany(
            "DELETE FROM track_points "
            "WHERE platform = ? AND timestamp_utc = ? AND is_interpolated = 1",
            measured,
        )
        before = con.total_changes
        con.executemany(
            f"INSERT OR IGNORE INTO track_points ({', '.join(TRACK_COLUMNS)}) "
            f"VALUES ({', '.join('?' for _ in TRACK_COLUMNS)})",
            rows,
        )
    return con.total_changes - before


def detect_log_type(path: Path) -> str | None:
    """'A' (autopilot) or 'D' (datalogger) from a Sailbuoy file name, else None."""
    match = _LOG_TYPE_FROM_NAME.match(Path(path).name)
    return match.group(1).upper() if match else None


def logger_rows_from_raw(raw: pd.DataFrame, path: Path, platform: str) -> pd.DataFrame:
    """All columns of a logger file, with the base columns of the log tables first.

    Rows without a valid time are dropped; rows without a position are kept.
    File columns whose names clash with a base column get a ``_file`` suffix.
    """
    cols = _required_columns(raw, path)
    times = pd.to_datetime(raw[cols["time"]], utc=True, errors="coerce")
    base = pd.DataFrame(
        {
            "platform": platform,
            "timestamp_utc": times,
            "source_file": Path(path).name,
            "latitude": pd.to_numeric(raw[cols["lat"]], errors="coerce"),
            "longitude": pd.to_numeric(raw[cols["long"]], errors="coerce"),
        }
    )
    reserved = {c.lower() for c in LOG_BASE_COLUMNS}
    rest = raw.drop(columns=list(cols.values()))
    rest = rest.rename(columns={c: f"{c}_file" if c.lower() in reserved else c for c in rest})
    frame = pd.concat([base, rest], axis=1)
    frame = frame.dropna(subset=["timestamp_utc"])
    frame = frame.drop_duplicates(subset=["timestamp_utc"], keep="first")
    frame["timestamp_utc"] = format_timestamp_utc(frame["timestamp_utc"])
    return frame.reset_index(drop=True)


def _sql_type(values: pd.Series) -> str:
    """NUMERIC when every value is a number (keeps integers as integers), else TEXT."""
    present = values.dropna()
    if present.empty or pd.api.types.is_numeric_dtype(present):
        return "NUMERIC"
    numeric = pd.to_numeric(present, errors="coerce")
    return "NUMERIC" if numeric.notna().all() else "TEXT"


def _sql_value(value):
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.bool_):
        return int(value)
    return value


def write_logger_rows(con: sqlite3.Connection, table: str, frame: pd.DataFrame) -> int:
    """Insert logger lines not stored yet; add columns the table does not have."""
    if frame.empty:
        return 0
    existing = {c.lower() for c in _table_columns(con, table)}
    new_columns = {c: _sql_type(frame[c]) for c in frame.columns if c.lower() not in existing}
    rows = [
        tuple(_sql_value(v) for v in row)
        for row in frame.astype(object).itertuples(index=False, name=None)
    ]
    with con:
        _add_missing_columns(con, table, new_columns)
        before = con.total_changes
        con.executemany(
            f"INSERT OR IGNORE INTO {_quote(table)} "
            f"({', '.join(_quote(c) for c in frame.columns)}) "
            f"VALUES ({', '.join('?' for _ in frame.columns)})",
            rows,
        )
    return con.total_changes - before


def assign_log_surveys(con: sqlite3.Connection, platform: str) -> int:
    """Set ``survey_id`` of logger lines inside a survey's time span (first to last point)."""
    windows = pd.read_sql_query(
        "SELECT survey_id, MIN(timestamp_utc) AS t0, MAX(timestamp_utc) AS t1 "
        "FROM track_points WHERE platform = ? AND survey_id IS NOT NULL GROUP BY survey_id",
        con,
        params=(platform,),
    )
    if windows.empty:
        return 0
    windows = windows.sort_values("t0").reset_index(drop=True)
    updated = 0
    for table in LOG_TABLES.values():
        rows = pd.read_sql_query(
            f"SELECT id, timestamp_utc FROM {table} "
            "WHERE platform = ? AND survey_id IS NULL ORDER BY timestamp_utc",
            con,
            params=(platform,),
        )
        if rows.empty:
            continue
        # ISO-8601 'Z' strings sort like times: take the last survey starting before each line.
        index = np.searchsorted(windows["t0"].to_numpy(), rows["timestamp_utc"].to_numpy(),
                                side="right") - 1
        valid = index >= 0
        inside = np.zeros(len(rows), dtype=bool)
        inside[valid] = (
            rows["timestamp_utc"].to_numpy()[valid] <= windows["t1"].to_numpy()[index[valid]]
        )
        updates = [
            (windows.at[i, "survey_id"], int(row_id))
            for row_id, i in zip(rows["id"][inside], index[inside])
        ]
        with con:
            con.executemany(f"UPDATE {table} SET survey_id = ? WHERE id = ?", updates)
        updated += len(updates)
    return updated


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def record_track_files(
    con: sqlite3.Connection,
    platform: str,
    paths: Sequence[Path],
    frames: Sequence[pd.DataFrame],
    new_points: pd.DataFrame,
    log_info: Sequence[tuple[str | None, int | None, int | None]] | None = None,
) -> None:
    """Insert or update one ``track_files`` row per file of this import."""
    new_counts = new_points["source_file"].value_counts()
    now = utc_now_string()
    rows = []
    log_info = log_info or [(None, None, None)] * len(paths)
    for path, frame, (log_type, n_log, n_log_new) in zip(paths, frames, log_info):
        name = path.name
        surveys = con.execute(
            "SELECT GROUP_CONCAT(DISTINCT survey_id) FROM track_points "
            "WHERE platform = ? AND source_file = ? AND is_interpolated = 0",
            (platform, name),
        ).fetchone()[0]
        times = frame["timestamp_utc"]
        rows.append(
            (
                platform,
                name,
                str(path.resolve()),
                path.stat().st_size,
                _sha256(path),
                times.min().strftime(TIMESTAMP_FORMAT) if len(times) else None,
                times.max().strftime(TIMESTAMP_FORMAT) if len(times) else None,
                len(frame),
                int(new_counts.get(name, 0)),
                surveys,
                log_type,
                n_log,
                n_log_new,
                now,
            )
        )
    with con:
        con.executemany(
            """
            INSERT INTO track_files (platform, file_name, file_path, file_size_bytes,
                file_sha256, first_timestamp_utc, last_timestamp_utc, n_points,
                n_points_new, survey_ids, log_type, n_log_rows, n_log_rows_new,
                imported_at_utc)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(platform, file_name) DO UPDATE SET
                file_path = excluded.file_path,
                file_size_bytes = excluded.file_size_bytes,
                file_sha256 = excluded.file_sha256,
                first_timestamp_utc = excluded.first_timestamp_utc,
                last_timestamp_utc = excluded.last_timestamp_utc,
                n_points = excluded.n_points,
                n_points_new = excluded.n_points_new,
                survey_ids = excluded.survey_ids,
                log_type = excluded.log_type,
                n_log_rows = excluded.n_log_rows,
                n_log_rows_new = excluded.n_log_rows_new,
                imported_at_utc = excluded.imported_at_utc
            """,
            rows,
        )


@dataclass
class TrackImportReport:
    rows_read: int = 0
    rows_already_stored: int = 0
    rows_inserted: int = 0
    surveys: list[str] = field(default_factory=list)
    continued_survey: str | None = None
    log_rows_inserted: dict[str, int] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    def __str__(self) -> str:
        lines = [
            f"Track points read:            {self.rows_read}",
            f"Already in the metadatabase:  {self.rows_already_stored}",
            f"Rows inserted (incl. interp.): {self.rows_inserted}",
        ]
        if self.continued_survey:
            lines.append(f"Continued survey:             {self.continued_survey}")
        if self.surveys:
            lines.append(f"Surveys touched:              {', '.join(self.surveys)}")
        for table, n in self.log_rows_inserted.items():
            lines.append(f"Rows added to {table + ':':<16}{n}")
        lines += [f"WARNING: {w}" for w in self.warnings]
        return "\n".join(lines)


def import_tracks(
    db_path: str | Path,
    track_files: Sequence[str | Path],
    platform: str,
    *,
    survey_gap_days: float = SURVEY_GAP_DAYS,
    interpolation_seconds: int = DEFAULT_INTERPOLATION_SECONDS,
    max_interpolation_hours: float = DEFAULT_MAX_INTERPOLATION_HOURS,
    log_type: str = "auto",
) -> TrackImportReport:
    """Add the files in ``track_files`` for ``platform`` to the metadatabase.

    GPS points go to ``track_points``; every line with all its columns goes to
    ``autopilot_log`` or ``datalogger_log``. ``log_type`` is 'auto' (from the
    file name), 'A', 'D' or 'none' (positions only).
    """
    log_type = log_type.upper()
    if log_type not in ("AUTO", "A", "D", "NONE"):
        raise ValueError("log_type must be 'auto', 'A', 'D' or 'none'")
    if not platform or not platform.strip():
        raise ValueError("platform must be a non-empty string")
    report = TrackImportReport()
    paths = [Path(p) for p in track_files]
    raws = [load_track_csv(p) for p in paths]
    frames = [track_points_from_raw(raw, p, platform) for raw, p in zip(raws, paths)]
    incoming = combine_track_frames(frames)
    types: list[str | None] = []
    for p in paths:
        kind = detect_log_type(p) if log_type == "AUTO" else log_type
        if kind == "NONE":
            kind = None
        elif kind is None:
            report.warnings.append(
                f"{p.name}: logger type not recognised from the name; only positions stored "
                "(use --log-type A or D)"
            )
        types.append(kind)
    report.rows_read = len(incoming)
    con = connect(db_path)
    try:
        state = load_existing_state(con, platform)
        new = remove_existing(incoming, state.timestamps)
        report.rows_already_stored = len(incoming) - len(new)
        if not new.empty:
            assigned, anchor = assign_surveys(new, platform, state, survey_gap_days)
            if anchor is not None:
                report.continued_survey = str(anchor["survey_id"])
            report.surveys = list(dict.fromkeys(assigned["survey_id"]))
            prepared = build_output_frame(
                assigned, anchor, interpolation_seconds, max_interpolation_hours
            )
            report.rows_inserted = write_track_points(con, prepared)
        log_info = []
        for raw, p, kind in zip(raws, paths, types):
            if kind is None:
                log_info.append((None, None, None))
                continue
            rows = logger_rows_from_raw(raw, p, platform)
            table = LOG_TABLES[kind]
            added = write_logger_rows(con, table, rows)
            report.log_rows_inserted[table] = report.log_rows_inserted.get(table, 0) + added
            log_info.append((kind, len(rows), added))
        assign_log_surveys(con, platform)
        record_track_files(con, platform, paths, frames, new, log_info)
        refresh_survey_summary_view(con)
    finally:
        con.close()
    return report


def survey_summary(db_path: str | Path, platform: str | None = None) -> pd.DataFrame:
    con = connect(db_path)
    try:
        refresh_survey_summary_view(con)
        query = "SELECT * FROM survey_summary"
        params: tuple = ()
        if platform:
            query += " WHERE platform = ?"
            params = (platform,)
        return pd.read_sql_query(query + " ORDER BY platform, start_time", con, params=params)
    finally:
        con.close()


def track_files(db_path: str | Path, platform: str | None = None) -> pd.DataFrame:
    con = connect(db_path)
    try:
        query = (
            "SELECT platform, file_name, first_timestamp_utc, last_timestamp_utc, n_points, "
            "n_points_new, log_type, n_log_rows, n_log_rows_new, imported_at_utc, file_path, "
            "survey_ids FROM track_files"
        )
        params: tuple = ()
        if platform:
            query += " WHERE platform = ?"
            params = (platform,)
        return pd.read_sql_query(
            query + " ORDER BY platform, first_timestamp_utc", con, params=params
        )
    finally:
        con.close()


# --------------------------------------------------------------------------- CLI


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="echopype-fm-meta",
        description="Maintain the platform metadatabase (GPS tracks and survey IDs).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    imp = sub.add_parser("import-tracks", help="Add GPS track files for one platform")
    imp.add_argument("--db", required=True, help="Metadatabase SQLite file")
    imp.add_argument("--platform", required=True, help="Platform code, e.g. SAILOR1")
    imp.add_argument("track_files", nargs="+", type=Path, help="Files with time, lat, long")
    imp.add_argument("--survey-gap-days", type=float, default=SURVEY_GAP_DAYS)
    imp.add_argument(
        "--interpolation-seconds",
        type=int,
        default=DEFAULT_INTERPOLATION_SECONDS,
        help="Interpolation interval; 0 keeps measured points only",
    )
    imp.add_argument(
        "--max-interpolation-hours",
        type=float,
        default=DEFAULT_MAX_INTERPOLATION_HOURS,
        help="Do not interpolate across gaps longer than this",
    )
    imp.add_argument(
        "--log-type",
        choices=["auto", "A", "D", "none"],
        default="auto",
        help="Logger table for all columns: auto (from SB…A…/SB…D… file names), "
        "A = autopilot_log, D = datalogger_log, none = positions only",
    )

    surveys = sub.add_parser("surveys", help="List surveys (survey_summary view)")
    surveys.add_argument("--db", required=True)
    surveys.add_argument("--platform")

    files = sub.add_parser("files", help="List imported track files (track_files table)")
    files.add_argument("--db", required=True)
    files.add_argument("--platform")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.command == "import-tracks":
        report = import_tracks(
            args.db,
            args.track_files,
            args.platform,
            survey_gap_days=args.survey_gap_days,
            interpolation_seconds=args.interpolation_seconds,
            max_interpolation_hours=args.max_interpolation_hours,
            log_type=args.log_type,
        )
        print(report)
    elif args.command == "surveys":
        pd.set_option("display.width", 200)
        pd.set_option("display.max_columns", 20)
        print(survey_summary(args.db, args.platform).to_string(index=False))
    elif args.command == "files":
        pd.set_option("display.width", 250)
        pd.set_option("display.max_columns", 20)
        pd.set_option("display.max_colwidth", 60)
        print(track_files(args.db, args.platform).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
