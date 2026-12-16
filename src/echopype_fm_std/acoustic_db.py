"""Post-processed acoustic database built from echopype_fm_std run directories.

The pipeline writes one set of CSV files per RAW file into a run directory::

    <output-parent>/<run-name>/            e.g. .../SLU_Sailor2/2026/amber-47
        config.yaml                         configuration used for the run
        processing.log                      DONE/ERROR line per RAW file
        single_targets/<stem>_single_targets.csv
        integration/<stem>_echo_integration.csv
        boundary_lines/<stem>_surface.csv
        boundary_lines/<stem>_bottom.csv
        masks/<stem>_mask_summary.csv

This module loads those files into one SQLite database, normalised so that
values repeated on every CSV row (survey start/end time and position, channel,
frequency, TS threshold) are stored once. Every RAW file belongs to a platform
and a processing run, and can be linked to a ``survey_id`` from the sailbuoy
metadatabase (``track_points.survey_id``).

Ingestion is incremental and idempotent: running it again on the same folders
only adds RAW files that are not in the database yet, so new missions can be
appended as they are processed.

Only pandas, PyYAML and the standard library are used, so the module can be
run on an analysis machine without Echopype installed::

    echopype-fm-db ingest --db acoustics.db --platform SAILOR2 \\
        --metadatabase data/positions/sailbuoy_metadatabase.db \\
        /mnt/BSP_NAS2_work/Acoustics_output_data/SLU_Sailor2/2026
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sqlite3
import sys
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

SCHEMA_VERSION = 1
TIME_FORMAT = "%Y-%m-%d %H:%M:%S.%f"
RUN_STATUSES = ("active", "superseded", "excluded")

# Output sub-directories, used when a run's config.yaml has no ``output`` section.
DEFAULT_OUTPUT_DIRS = {
    "targets_directory": "single_targets",
    "integration_directory": "integration",
    "boundary_lines_directory": "boundary_lines",
    "masks_directory": "masks",
}

SCHEMA = """
CREATE TABLE IF NOT EXISTS db_info (
    key   TEXT PRIMARY KEY,
    value TEXT
);

-- One row per platform, same codes as track_points.platform in the metadatabase.
CREATE TABLE IF NOT EXISTS platforms (
    platform      TEXT PRIMARY KEY,
    description   TEXT,
    added_at_utc  TEXT NOT NULL
);

-- Survey windows cached from the metadatabase (track_points grouped by survey_id).
CREATE TABLE IF NOT EXISTS surveys (
    survey_id       TEXT PRIMARY KEY,
    platform        TEXT NOT NULL REFERENCES platforms(platform),
    start_time_utc  TEXT NOT NULL,
    end_time_utc    TEXT NOT NULL,
    n_track_points  INTEGER,
    updated_at_utc  TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_surveys_platform_time
    ON surveys(platform, start_time_utc);

-- One row per pipeline run directory (= one configuration applied to a batch).
CREATE TABLE IF NOT EXISTS processing_runs (
    run_id              INTEGER PRIMARY KEY,
    platform            TEXT NOT NULL REFERENCES platforms(platform),
    run_name            TEXT NOT NULL,
    config_sha256       TEXT NOT NULL,
    config_yaml         TEXT NOT NULL,
    run_path            TEXT,
    status              TEXT NOT NULL DEFAULT 'active'
                        CHECK (status IN ('active', 'superseded', 'excluded')),
    note                TEXT,
    -- Frequently used settings, copied from config.yaml for convenience.
    transducer_depth_m  REAL,
    gain_correction     REAL,
    equivalent_beam_angle REAL,
    temperature         REAL,
    salinity            REAL,
    surface_method      TEXT,
    bottom_method       TEXT,
    segmentation_model  TEXT,
    single_target_enabled INTEGER,
    single_target_method  TEXT,
    TS_comp_min         REAL,
    TS_comp_max         REAL,
    integration_enabled INTEGER,
    integration_relative_to_surface INTEGER,
    layer_size_m        REAL,
    distance_bin_nmi    REAL,
    first_ingested_at_utc TEXT NOT NULL,
    last_ingested_at_utc  TEXT NOT NULL,
    UNIQUE (platform, run_name, config_sha256)
);

-- Every config value of a run, flattened to dotted keys (e.g. 'bottom.params.r0').
CREATE TABLE IF NOT EXISTS run_parameters (
    run_id     INTEGER NOT NULL REFERENCES processing_runs(run_id) ON DELETE CASCADE,
    key        TEXT NOT NULL,
    value      TEXT,
    value_num  REAL,
    PRIMARY KEY (run_id, key)
) WITHOUT ROWID;

-- Lines of processing.log, including RAW files that failed.
CREATE TABLE IF NOT EXISTS processing_log (
    run_id         INTEGER NOT NULL REFERENCES processing_runs(run_id) ON DELETE CASCADE,
    logged_at      TEXT NOT NULL,
    raw_file_name  TEXT NOT NULL,
    status         TEXT NOT NULL,
    elapsed_s      REAL,
    message        TEXT,
    UNIQUE (run_id, logged_at, raw_file_name, status)
);

-- One row per RAW file per run. Holds everything that is constant within a file.
CREATE TABLE IF NOT EXISTS raw_files (
    file_id              INTEGER PRIMARY KEY,
    run_id               INTEGER NOT NULL REFERENCES processing_runs(run_id) ON DELETE CASCADE,
    platform             TEXT NOT NULL REFERENCES platforms(platform),
    raw_file_name        TEXT NOT NULL,
    survey_id            TEXT,
    survey_link_method   TEXT,
    start_time_utc       TEXT,
    end_time_utc         TEXT,
    start_latitude       REAL,
    start_longitude      REAL,
    end_latitude         REAL,
    end_longitude        REAL,
    mean_latitude        REAL,
    mean_longitude       REAL,
    surface_depth_max_m        REAL,
    surface_depth_mean_m       REAL,
    surface_depth_variance_m2  REAL,
    bottom_depth_max_m         REAL,
    bottom_depth_mean_m        REAL,
    bottom_depth_variance_m2   REAL,
    n_pings              INTEGER,
    n_single_targets     INTEGER,
    n_integration_cells  INTEGER,
    -- 1 when the CSV was present: distinguishes "0 targets" from "not produced".
    has_single_targets   INTEGER NOT NULL DEFAULT 0,
    has_integration      INTEGER NOT NULL DEFAULT 0,
    has_surface          INTEGER NOT NULL DEFAULT 0,
    has_bottom           INTEGER NOT NULL DEFAULT 0,
    has_mask_summary     INTEGER NOT NULL DEFAULT 0,
    ingested_at_utc      TEXT NOT NULL,
    UNIQUE (run_id, raw_file_name)
);
CREATE INDEX IF NOT EXISTS idx_raw_files_platform_time
    ON raw_files(platform, start_time_utc);
CREATE INDEX IF NOT EXISTS idx_raw_files_survey ON raw_files(survey_id);
CREATE INDEX IF NOT EXISTS idx_raw_files_name ON raw_files(raw_file_name);

CREATE TABLE IF NOT EXISTS channels (
    channel_id         INTEGER PRIMARY KEY,
    channel            TEXT NOT NULL UNIQUE,
    frequency_nominal  REAL
);

-- Per-ping surface and bottom lines (boundary_lines/*_surface.csv, *_bottom.csv).
CREATE TABLE IF NOT EXISTS pings (
    file_id          INTEGER NOT NULL REFERENCES raw_files(file_id) ON DELETE CASCADE,
    ping_time        TEXT NOT NULL,
    surface_range_m  REAL,
    bottom_range_m   REAL,
    PRIMARY KEY (file_id, ping_time)
) WITHOUT ROWID;

CREATE TABLE IF NOT EXISTS single_targets (
    target_id                     INTEGER PRIMARY KEY,
    file_id                       INTEGER NOT NULL
                                  REFERENCES raw_files(file_id) ON DELETE CASCADE,
    channel_id                    INTEGER REFERENCES channels(channel_id),
    ping_time                     TEXT NOT NULL,
    ping_index                    INTEGER,
    target_latitude               REAL,
    target_longitude              REAL,
    single_target_range           REAL,
    single_target_alongship_angle    REAL,
    single_target_athwartship_angle  REAL,
    uncompensated_TS              REAL,
    compensated_TS                REAL,
    range_sample                  INTEGER,
    iinf                          INTEGER,
    isup                          INTEGER,
    pulse_len_samples             REAL,
    norm_pulse_len                REAL,
    single_target_athwartship_angle_sd REAL,
    single_target_alongship_angle_sd   REAL,
    beam_comp_db                  REAL,
    plike_peak                    REAL,
    extra_json                    TEXT
);
CREATE INDEX IF NOT EXISTS idx_single_targets_file ON single_targets(file_id);
CREATE INDEX IF NOT EXISTS idx_single_targets_time ON single_targets(ping_time);

CREATE TABLE IF NOT EXISTS echo_integration (
    file_id              INTEGER NOT NULL REFERENCES raw_files(file_id) ON DELETE CASCADE,
    distance             REAL NOT NULL,
    layer_start_depth_m  REAL NOT NULL,
    layer_end_depth_m    REAL NOT NULL,
    ping_time            TEXT,
    latitude             REAL,
    longitude            REAL,
    NASC_m2_nmi2         REAL,
    NASC_variance_m4_nmi4 REAL,
    n_pings              INTEGER,
    n_samples            INTEGER,
    PRIMARY KEY (file_id, distance, layer_start_depth_m)
) WITHOUT ROWID;

-- Analysis views: data from runs with status 'active' only, with platform,
-- survey and run context joined in. Use the base tables to see all runs.
CREATE VIEW IF NOT EXISTS v_raw_files AS
SELECT f.*, r.run_name, r.status AS run_status, r.transducer_depth_m
FROM raw_files f
JOIN processing_runs r USING (run_id)
WHERE r.status = 'active';

CREATE VIEW IF NOT EXISTS v_pings AS
SELECT f.platform, f.survey_id, f.run_id, f.raw_file_name, p.*,
       p.surface_range_m + r.transducer_depth_m AS surface_depth_m,
       p.bottom_range_m + r.transducer_depth_m AS bottom_depth_m
FROM pings p
JOIN raw_files f USING (file_id)
JOIN processing_runs r USING (run_id)
WHERE r.status = 'active';

CREATE VIEW IF NOT EXISTS v_single_targets AS
SELECT f.platform, f.survey_id, f.run_id, f.raw_file_name,
       c.channel, c.frequency_nominal, t.*,
       t.single_target_range + r.transducer_depth_m AS target_depth_m
FROM single_targets t
JOIN raw_files f USING (file_id)
JOIN processing_runs r USING (run_id)
LEFT JOIN channels c USING (channel_id)
WHERE r.status = 'active';

CREATE VIEW IF NOT EXISTS v_echo_integration AS
SELECT f.platform, f.survey_id, f.run_id, f.raw_file_name, e.*
FROM echo_integration e
JOIN raw_files f USING (file_id)
JOIN processing_runs r USING (run_id)
WHERE r.status = 'active';

CREATE VIEW IF NOT EXISTS v_survey_summary AS
SELECT f.platform, f.survey_id,
       COUNT(*) AS n_raw_files,
       MIN(f.start_time_utc) AS first_ping_utc,
       MAX(f.end_time_utc) AS last_ping_utc,
       SUM(f.n_pings) AS n_pings,
       SUM(f.n_single_targets) AS n_single_targets,
       SUM(f.n_integration_cells) AS n_integration_cells
FROM raw_files f
JOIN processing_runs r USING (run_id)
WHERE r.status = 'active'
GROUP BY f.platform, f.survey_id;
"""

# Column names shared by the CSVs and the database tables.
TARGET_COLUMNS = (
    "ping_time",
    "ping_index",
    "target_latitude",
    "target_longitude",
    "single_target_range",
    "single_target_alongship_angle",
    "single_target_athwartship_angle",
    "uncompensated_TS",
    "compensated_TS",
    "range_sample",
    "iinf",
    "isup",
    "pulse_len_samples",
    "norm_pulse_len",
    "single_target_athwartship_angle_sd",
    "single_target_alongship_angle_sd",
    "beam_comp_db",
    "plike_peak",
)
# Target CSV columns that are constant per file or per run: stored on raw_files,
# channels or processing_runs instead of on every target row.
TARGET_FILE_LEVEL_COLUMNS = (
    "survey_start_time",
    "survey_end_time",
    "survey_start_latitude",
    "survey_start_longitude",
    "survey_end_latitude",
    "survey_end_longitude",
    "single_target_TS_comp_min_dB",
    "channel",
    "frequency_nominal",
)
TARGET_INTEGER_COLUMNS = ("ping_index", "range_sample", "iinf", "isup")
INTEGRATION_COLUMNS = (
    "distance",
    "layer_start_depth_m",
    "layer_end_depth_m",
    "ping_time",
    "latitude",
    "longitude",
    "NASC_m2_nmi2",
    "NASC_variance_m4_nmi4",
    "n_pings",
    "n_samples",
)
MASK_SUMMARY_COLUMNS = (
    "start_latitude",
    "start_longitude",
    "end_latitude",
    "end_longitude",
    "mean_latitude",
    "mean_longitude",
    "surface_depth_max_m",
    "surface_depth_mean_m",
    "surface_depth_variance_m2",
    "bottom_depth_max_m",
    "bottom_depth_mean_m",
    "bottom_depth_variance_m2",
)
_LOG_LINE = re.compile(
    r"^(?P<ts>[^|]+?)\s*\|\s*(?P<status>\w+)\s*\|\s*(?P<elapsed>[\d.]+)s\s*\|\s*"
    r"(?P<path>[^|]+?)\s*(?:\|\s*(?P<message>.*))?$"
)
_STEM_TIME = re.compile(r"D(\d{8})-T(\d{6})")


# --------------------------------------------------------------------------- utils


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _format_times(values: pd.Series | Iterable[Any]) -> pd.Series:
    """Return timestamps as sortable UTC text with microseconds (NaT -> None)."""
    times = pd.to_datetime(pd.Series(values), utc=True, format="mixed")
    times = times.dt.tz_convert(None)
    return times.dt.strftime(TIME_FORMAT).where(times.notna(), None)


def _format_time(value: Any) -> str | None:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    return _format_times([value]).iloc[0]


def _none_if_nan(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, (float, np.floating)) and np.isnan(value):
        return None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    return value


def _records(frame: pd.DataFrame) -> list[tuple]:
    frame = frame.astype(object).where(frame.notna(), None)
    return [tuple(_none_if_nan(v) for v in row) for row in frame.itertuples(index=False)]


def _flatten(config: Any, prefix: str = "") -> Iterator[tuple[str, Any]]:
    if isinstance(config, dict):
        for key, value in config.items():
            yield from _flatten(value, f"{prefix}.{key}" if prefix else str(key))
    else:
        yield prefix, config


def _get(config: dict, dotted: str, default: Any = None) -> Any:
    value: Any = config
    for part in dotted.split("."):
        if not isinstance(value, dict) or part not in value:
            return default
        value = value[part]
    return value


def _as_float(value: Any) -> float | None:
    try:
        return None if value is None or isinstance(value, bool) else float(value)
    except (TypeError, ValueError):
        return None


def _as_bool_int(value: Any) -> int | None:
    return None if value is None else int(bool(value))


def _raw_file_name(stem: str) -> str:
    return f"{stem}.raw"


def _time_from_stem(stem: str) -> str | None:
    match = _STEM_TIME.search(stem)
    if not match:
        return None
    parsed = datetime.strptime("".join(match.groups()), "%Y%m%d%H%M%S")
    return parsed.strftime(TIME_FORMAT)


def _unique_value(frame: pd.DataFrame, column: str, source: Path, warnings: list[str]) -> Any:
    if column not in frame or frame.empty:
        return None
    values = frame[column].dropna().unique()
    if len(values) == 0:
        return None
    if len(values) > 1:
        warnings.append(
            f"{source.name}: '{column}' is not constant within the file; first value kept"
        )
    return values[0]


# ------------------------------------------------------------------------ database


@contextmanager
def connect(db_path: str | Path) -> Iterator[sqlite3.Connection]:
    """Open (and create or upgrade, if needed) the acoustic database."""
    con = sqlite3.connect(str(db_path))
    try:
        con.execute("PRAGMA foreign_keys = ON")
        con.execute("PRAGMA journal_mode = WAL")
        create_schema(con)
        yield con
    finally:
        con.close()


def create_schema(con: sqlite3.Connection) -> None:
    existing = None
    if con.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='db_info'"
    ).fetchone():
        row = con.execute("SELECT value FROM db_info WHERE key='schema_version'").fetchone()
        existing = int(row[0]) if row else None
    if existing is not None and existing > SCHEMA_VERSION:
        raise RuntimeError(
            f"Database schema version {existing} is newer than this code ({SCHEMA_VERSION})."
        )
    con.executescript(SCHEMA)
    with con:
        con.execute(
            "INSERT OR REPLACE INTO db_info(key, value) VALUES ('schema_version', ?)",
            (str(SCHEMA_VERSION),),
        )
        con.execute(
            "INSERT OR IGNORE INTO db_info(key, value) VALUES ('created_at_utc', ?)",
            (_utc_now(),),
        )


def stored_metadatabase(con: sqlite3.Connection) -> Path | None:
    """Metadatabase path remembered from an earlier ingest or link-surveys call."""
    row = con.execute("SELECT value FROM db_info WHERE key = 'metadatabase_path'").fetchone()
    return Path(row[0]) if row and row[0] else None


def remember_metadatabase(con: sqlite3.Connection, metadatabase: str | Path) -> None:
    with con:
        con.execute(
            "INSERT OR REPLACE INTO db_info(key, value) VALUES ('metadatabase_path', ?)",
            (str(Path(metadatabase).resolve()),),
        )


def ensure_platform(
    con: sqlite3.Connection, platform: str, description: str | None = None
) -> None:
    if not platform or not platform.strip():
        raise ValueError("platform must be a non-empty string")
    con.execute(
        "INSERT OR IGNORE INTO platforms(platform, description, added_at_utc) VALUES (?, ?, ?)",
        (platform, description, _utc_now()),
    )
    if description is not None:
        con.execute(
            "UPDATE platforms SET description = ? WHERE platform = ?", (description, platform)
        )


def _channel_id(con: sqlite3.Connection, channel: Any, frequency: Any) -> int | None:
    if channel is None or (isinstance(channel, float) and np.isnan(channel)):
        return None
    con.execute(
        "INSERT OR IGNORE INTO channels(channel, frequency_nominal) VALUES (?, ?)",
        (str(channel), _as_float(frequency)),
    )
    return con.execute(
        "SELECT channel_id FROM channels WHERE channel = ?", (str(channel),)
    ).fetchone()[0]


# ------------------------------------------------------------------------ run dirs


@dataclass
class RunDirectory:
    path: Path
    config: dict
    config_text: str
    output_dirs: dict[str, Path] = field(default_factory=dict)

    @classmethod
    def load(cls, path: str | Path) -> "RunDirectory":
        path = Path(path)
        config_path = path / "config.yaml"
        if not config_path.exists():
            raise FileNotFoundError(f"{path} is not a run directory: no config.yaml")
        text = config_path.read_text(encoding="utf-8")
        config = yaml.safe_load(text) or {}
        output_cfg = config.get("output") or {}
        dirs = {
            key: path / str(output_cfg.get(key, default))
            for key, default in DEFAULT_OUTPUT_DIRS.items()
        }
        return cls(path=path, config=config, config_text=text, output_dirs=dirs)

    @property
    def name(self) -> str:
        return self.path.name

    @property
    def config_sha256(self) -> str:
        # Hash the parsed config, so comments and formatting do not create new runs.
        canonical = json.dumps(self.config, sort_keys=True, default=str)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    @property
    def single_target_enabled(self) -> bool:
        return bool(_get(self.config, "single_target.enabled", False))

    def files(self, raw_stem: str) -> dict[str, Path]:
        d = self.output_dirs
        return {
            "single_targets": d["targets_directory"] / f"{raw_stem}_single_targets.csv",
            "echo_integration": d["integration_directory"]
            / f"{raw_stem}_echo_integration.csv",
            "surface": d["boundary_lines_directory"] / f"{raw_stem}_surface.csv",
            "bottom": d["boundary_lines_directory"] / f"{raw_stem}_bottom.csv",
            "mask_summary": d["masks_directory"] / f"{raw_stem}_mask_summary.csv",
        }

    def raw_stems(self) -> list[str]:
        """RAW files whose processing finished in this run.

        The pipeline writes the single-target CSV last, and ``run-folder`` uses
        it as its completion marker; the same rule is used here. When target
        detection is disabled, the mask summary is the marker instead.
        """
        if self.single_target_enabled:
            folder, suffix = self.output_dirs["targets_directory"], "_single_targets.csv"
        else:
            folder, suffix = self.output_dirs["masks_directory"], "_mask_summary.csv"
        if not folder.is_dir():
            return []
        return sorted(p.name[: -len(suffix)] for p in folder.glob(f"*{suffix}"))


def find_run_directories(paths: Iterable[str | Path]) -> list[Path]:
    """Return every run directory (folder containing config.yaml) under ``paths``."""
    found: set[Path] = set()
    for path in paths:
        path = Path(path)
        if (path / "config.yaml").exists():
            found.add(path.resolve())
        elif path.is_dir():
            found.update(p.parent.resolve() for p in path.rglob("config.yaml"))
        else:
            raise FileNotFoundError(path)
    return sorted(found)


def _upsert_run(con: sqlite3.Connection, run: RunDirectory, platform: str) -> int:
    cfg = run.config
    now = _utc_now()
    row = con.execute(
        "SELECT run_id FROM processing_runs "
        "WHERE platform = ? AND run_name = ? AND config_sha256 = ?",
        (platform, run.name, run.config_sha256),
    ).fetchone()
    if row:
        con.execute(
            "UPDATE processing_runs SET last_ingested_at_utc = ?, run_path = ? WHERE run_id = ?",
            (now, str(run.path), row[0]),
        )
        return row[0]
    values = {
        "platform": platform,
        "run_name": run.name,
        "config_sha256": run.config_sha256,
        "config_yaml": run.config_text,
        "run_path": str(run.path),
        "transducer_depth_m": _as_float(_get(cfg, "input.transducer_depth_m")),
        "gain_correction": _as_float(_get(cfg, "calibration.gain_correction")),
        "equivalent_beam_angle": _as_float(_get(cfg, "calibration.equivalent_beam_angle")),
        "temperature": _as_float(_get(cfg, "environment.temperature")),
        "salinity": _as_float(_get(cfg, "environment.salinity")),
        "surface_method": _get(cfg, "surface.method"),
        "bottom_method": _get(cfg, "bottom.method"),
        "segmentation_model": _get(cfg, "segmentation.model_path"),
        "single_target_enabled": _as_bool_int(_get(cfg, "single_target.enabled")),
        "single_target_method": _get(cfg, "single_target.method"),
        "TS_comp_min": _as_float(_get(cfg, "single_target.params.TS_comp_min")),
        "TS_comp_max": _as_float(_get(cfg, "single_target.params.TS_comp_max")),
        "integration_enabled": _as_bool_int(_get(cfg, "echo_integration.enabled")),
        "integration_relative_to_surface": _as_bool_int(
            _get(cfg, "echo_integration.relative_to_surface")
        ),
        "layer_size_m": _as_float(_get(cfg, "echo_integration.layer_size_m")),
        "distance_bin_nmi": _as_float(_get(cfg, "echo_integration.distance_bin_nmi")),
        "first_ingested_at_utc": now,
        "last_ingested_at_utc": now,
    }
    columns = ", ".join(values)
    marks = ", ".join("?" for _ in values)
    cur = con.execute(
        f"INSERT INTO processing_runs ({columns}) VALUES ({marks})", tuple(values.values())
    )
    run_id = cur.lastrowid
    con.executemany(
        "INSERT INTO run_parameters(run_id, key, value, value_num) VALUES (?, ?, ?, ?)",
        [
            (
                run_id,
                key,
                None if value is None else json.dumps(value) if isinstance(value, list)
                else str(value),
                _as_float(value),
            )
            for key, value in _flatten(cfg)
        ],
    )
    return run_id


def _ingest_processing_log(con: sqlite3.Connection, run: RunDirectory, run_id: int) -> int:
    log_path = run.path / "processing.log"
    if not log_path.exists():
        return 0
    rows = []
    for line in log_path.read_text(encoding="utf-8", errors="replace").splitlines():
        match = _LOG_LINE.match(line.strip())
        if not match:
            continue
        rows.append(
            (
                run_id,
                match["ts"].strip(),
                Path(match["path"].strip()).name,
                match["status"],
                float(match["elapsed"]),
                match["message"],
            )
        )
    before = con.total_changes
    con.executemany(
        "INSERT OR IGNORE INTO processing_log"
        "(run_id, logged_at, raw_file_name, status, elapsed_s, message) "
        "VALUES (?, ?, ?, ?, ?, ?)",
        rows,
    )
    return con.total_changes - before


# --------------------------------------------------------------------- raw files


def _read_csv(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        return None
    try:
        return pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def _ingest_raw_file(
    con: sqlite3.Connection,
    run: RunDirectory,
    run_id: int,
    platform: str,
    raw_stem: str,
    warnings: list[str],
) -> dict[str, int]:
    paths = run.files(raw_stem)
    frames = {name: _read_csv(path) for name, path in paths.items()}
    targets = frames["single_targets"]
    integration = frames["echo_integration"]
    surface = frames["surface"]
    bottom = frames["bottom"]
    summary = frames["mask_summary"]

    # ---- file-level values; mask summary > target CSV > integration > lines > name.
    meta: dict[str, Any] = {}
    if summary is not None and not summary.empty:
        first = summary.iloc[0]
        meta["start_time_utc"] = _format_time(first.get("start_time"))
        meta["end_time_utc"] = _format_time(first.get("end_time"))
        for column in MASK_SUMMARY_COLUMNS:
            meta[column] = _none_if_nan(first.get(column))
    if targets is not None:
        src = paths["single_targets"]
        pairs = {
            "start_time_utc": "survey_start_time",
            "end_time_utc": "survey_end_time",
            "start_latitude": "survey_start_latitude",
            "start_longitude": "survey_start_longitude",
            "end_latitude": "survey_end_latitude",
            "end_longitude": "survey_end_longitude",
        }
        for key, column in pairs.items():
            if meta.get(key) is None:
                value = _unique_value(targets, column, src, warnings)
                meta[key] = _format_time(value) if key.endswith("_utc") else _none_if_nan(value)
    if integration is not None:
        src = paths["echo_integration"]
        for key, column in (("start_time_utc", "ping_time_start"),
                            ("end_time_utc", "ping_time_end")):
            if meta.get(key) is None:
                meta[key] = _format_time(_unique_value(integration, column, src, warnings))

    # ---- per-ping lines (surface and bottom share ping_time).
    pings = None
    for frame, column in ((surface, "surface_range_m"), (bottom, "bottom_range_m")):
        if frame is None or frame.empty:
            continue
        part = pd.DataFrame(
            {"ping_time": _format_times(frame["ping_time"]).values, column: frame[column].values}
        ).drop_duplicates("ping_time")
        pings = part if pings is None else pings.merge(part, on="ping_time", how="outer")
    if pings is not None:
        for column in ("surface_range_m", "bottom_range_m"):
            if column not in pings:
                pings[column] = np.nan
        pings = pings.sort_values("ping_time")
        if meta.get("start_time_utc") is None:
            meta["start_time_utc"] = pings["ping_time"].iloc[0]
        if meta.get("end_time_utc") is None:
            meta["end_time_utc"] = pings["ping_time"].iloc[-1]
    if meta.get("start_time_utc") is None:
        meta["start_time_utc"] = _time_from_stem(raw_stem)

    file_row = {
        "run_id": run_id,
        "platform": platform,
        "raw_file_name": _raw_file_name(raw_stem),
        **{k: meta.get(k) for k in ("start_time_utc", "end_time_utc", *MASK_SUMMARY_COLUMNS)},
        "n_pings": None if pings is None else len(pings),
        "n_single_targets": None if targets is None else len(targets),
        "n_integration_cells": None if integration is None else len(integration),
        "has_single_targets": int(targets is not None),
        "has_integration": int(integration is not None),
        "has_surface": int(surface is not None),
        "has_bottom": int(bottom is not None),
        "has_mask_summary": int(summary is not None),
        "ingested_at_utc": _utc_now(),
    }
    columns = ", ".join(file_row)
    marks = ", ".join("?" for _ in file_row)
    file_id = con.execute(
        f"INSERT INTO raw_files ({columns}) VALUES ({marks})",
        tuple(_none_if_nan(v) for v in file_row.values()),
    ).lastrowid

    counts = {"pings": 0, "single_targets": 0, "echo_integration": 0}
    if pings is not None:
        con.executemany(
            "INSERT INTO pings(file_id, ping_time, surface_range_m, bottom_range_m) "
            "VALUES (?, ?, ?, ?)",
            [(file_id, *row) for row in _records(
                pings[["ping_time", "surface_range_m", "bottom_range_m"]]
            )],
        )
        counts["pings"] = len(pings)

    if targets is not None and not targets.empty:
        frame = targets.copy()
        frame["ping_time"] = _format_times(frame["ping_time"]).values
        for column in TARGET_COLUMNS:
            if column not in frame:
                frame[column] = np.nan
        for column in TARGET_INTEGER_COLUMNS:
            frame[column] = frame[column].round().astype("Int64")
        if "channel" in frame:
            if "frequency_nominal" not in frame:
                frame["frequency_nominal"] = np.nan
            pairs = frame[["channel", "frequency_nominal"]].drop_duplicates("channel")
            ids = {ch: _channel_id(con, ch, fr) for ch, fr in pairs.itertuples(index=False)}
            frame["channel_id"] = frame["channel"].map(ids)
        else:
            frame["channel_id"] = None
        known = set(TARGET_COLUMNS) | set(TARGET_FILE_LEVEL_COLUMNS) | {"channel_id"}
        extra = [c for c in frame.columns if c not in known]
        if extra:
            frame["extra_json"] = [
                json.dumps({k: _none_if_nan(v) for k, v in row.items()}, default=str)
                for row in frame[extra].to_dict("records")
            ]
        else:
            frame["extra_json"] = None
        db_columns = ["channel_id", *TARGET_COLUMNS, "extra_json"]
        con.executemany(
            f"INSERT INTO single_targets(file_id, {', '.join(db_columns)}) "
            f"VALUES (?, {', '.join('?' for _ in db_columns)})",
            [(file_id, *row) for row in _records(frame[db_columns])],
        )
        counts["single_targets"] = len(frame)

    if integration is not None and not integration.empty:
        frame = integration.copy()
        frame["ping_time"] = _format_times(frame["ping_time"]).values
        for column in INTEGRATION_COLUMNS:
            if column not in frame:
                frame[column] = np.nan
        for column in ("n_pings", "n_samples"):
            frame[column] = frame[column].round().astype("Int64")
        con.executemany(
            f"INSERT INTO echo_integration(file_id, {', '.join(INTEGRATION_COLUMNS)}) "
            f"VALUES (?, {', '.join('?' for _ in INTEGRATION_COLUMNS)})",
            [(file_id, *row) for row in _records(frame[list(INTEGRATION_COLUMNS)])],
        )
        counts["echo_integration"] = len(frame)
    return counts


@dataclass
class IngestReport:
    runs: int = 0
    files_added: int = 0
    files_skipped: int = 0
    files_replaced: int = 0
    files_failed: int = 0
    rows: dict[str, int] = field(
        default_factory=lambda: {"pings": 0, "single_targets": 0, "echo_integration": 0}
    )
    log_lines: int = 0
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    def __str__(self) -> str:
        lines = [
            f"Run directories:   {self.runs}",
            f"RAW files added:   {self.files_added}"
            + (f" ({self.files_replaced} replaced)" if self.files_replaced else ""),
            f"RAW files skipped: {self.files_skipped} (already in database)",
            f"RAW files failed:  {self.files_failed}",
            "Rows added:        "
            + ", ".join(f"{k}={v}" for k, v in self.rows.items()),
            f"Log lines added:   {self.log_lines}",
        ]
        lines += [f"WARNING: {w}" for w in self.warnings]
        lines += [f"ERROR: {e}" for e in self.errors]
        return "\n".join(lines)


def ingest(
    db_path: str | Path,
    paths: Iterable[str | Path],
    platform: str,
    *,
    replace: bool = False,
    metadatabase: str | Path | None = None,
    survey_tolerance_hours: float = 1.0,
    progress: bool = False,
) -> IngestReport:
    """Add every run directory found under ``paths`` to the database.

    ``paths`` may be run directories (containing ``config.yaml``) or any parent
    folder, e.g. ``.../SLU_Sailor2/2026``. RAW files already stored for the
    same run are skipped unless ``replace`` is true. Each RAW file is written in
    its own transaction, so an interrupted ingest can simply be rerun.

    New RAW files are linked to surveys from ``metadatabase``. Without one, the
    metadatabase used last time (stored in ``db_info``) is used, if it exists.
    """
    report = IngestReport()
    run_dirs = find_run_directories(paths)
    with connect(db_path) as con:
        if metadatabase is not None:
            remember_metadatabase(con, metadatabase)
        else:
            stored = stored_metadatabase(con)
            if stored is not None and stored.exists():
                metadatabase = stored
            elif stored is not None:
                report.warnings.append(
                    f"Stored metadatabase {stored} not found; surveys not linked"
                )
        with con:
            ensure_platform(con, platform)
        for run_path in run_dirs:
            run = RunDirectory.load(run_path)
            with con:
                run_id = _upsert_run(con, run, platform)
                report.log_lines += _ingest_processing_log(con, run, run_id)
            report.runs += 1
            existing = {
                name
                for (name,) in con.execute(
                    "SELECT raw_file_name FROM raw_files WHERE run_id = ?", (run_id,)
                )
            }
            stems = run.raw_stems()
            for index, stem in enumerate(stems, 1):
                name = _raw_file_name(stem)
                if name in existing and not replace:
                    report.files_skipped += 1
                    continue
                try:
                    with con:
                        if name in existing:
                            con.execute(
                                "DELETE FROM raw_files WHERE run_id = ? AND raw_file_name = ?",
                                (run_id, name),
                            )
                            report.files_replaced += 1
                        counts = _ingest_raw_file(
                            con, run, run_id, platform, stem, report.warnings
                        )
                except Exception as exc:  # keep going; report at the end
                    report.files_failed += 1
                    report.errors.append(f"{run.name}/{stem}: {type(exc).__name__}: {exc}")
                    continue
                report.files_added += 1
                for key, value in counts.items():
                    report.rows[key] += value
                if progress and (index % 100 == 0 or index == len(stems)):
                    print(f"  {run.name}: {index}/{len(stems)} RAW files", file=sys.stderr)
        if metadatabase is not None:
            link_surveys(
                con,
                metadatabase,
                platforms=[platform],
                only_missing=True,
                tolerance_hours=survey_tolerance_hours,
            )
    return report


# ----------------------------------------------------------------------- surveys


def import_surveys(
    con: sqlite3.Connection,
    metadatabase: str | Path,
    platforms: Iterable[str] | None = None,
) -> int:
    """Copy survey windows (platform, survey_id, first/last track point) from the metadatabase."""
    metadatabase = Path(metadatabase)
    if not metadatabase.exists():
        raise FileNotFoundError(metadatabase)
    platforms = list(platforms) if platforms is not None else None
    query = (
        "SELECT platform, survey_id, MIN(timestamp_utc) AS start_time, "
        "MAX(timestamp_utc) AS end_time, COUNT(*) AS n_track_points "
        "FROM track_points WHERE survey_id IS NOT NULL"
    )
    params: list[Any] = []
    if platforms:
        query += f" AND platform IN ({', '.join('?' for _ in platforms)})"
        params.extend(platforms)
    query += " GROUP BY platform, survey_id"
    meta = sqlite3.connect(f"file:{metadatabase}?mode=ro", uri=True)
    try:
        frame = pd.read_sql_query(query, meta, params=params)
    finally:
        meta.close()
    if frame.empty:
        return 0
    frame["start_time"] = _format_times(frame["start_time"]).values
    frame["end_time"] = _format_times(frame["end_time"]).values
    now = _utc_now()
    with con:
        for platform in frame["platform"].unique():
            ensure_platform(con, platform)
        con.executemany(
            "INSERT INTO surveys(survey_id, platform, start_time_utc, end_time_utc, "
            "n_track_points, updated_at_utc) VALUES (?, ?, ?, ?, ?, ?) "
            "ON CONFLICT(survey_id) DO UPDATE SET platform=excluded.platform, "
            "start_time_utc=excluded.start_time_utc, end_time_utc=excluded.end_time_utc, "
            "n_track_points=excluded.n_track_points, updated_at_utc=excluded.updated_at_utc",
            [
                (r.survey_id, r.platform, r.start_time, r.end_time, int(r.n_track_points), now)
                for r in frame.itertuples(index=False)
            ],
        )
    return len(frame)


def link_surveys(
    con: sqlite3.Connection,
    metadatabase: str | Path | None = None,
    *,
    platforms: Iterable[str] | None = None,
    only_missing: bool = True,
    tolerance_hours: float = 1.0,
) -> dict[str, int]:
    """Set ``raw_files.survey_id`` from the survey windows.

    A RAW file gets the survey of the same platform whose time window overlaps
    the file the most ('overlap'). Files outside every window get the closest
    survey within ``tolerance_hours`` ('nearest'); others stay NULL. With a
    ``metadatabase`` path the survey windows are refreshed first.
    """
    platforms = list(platforms) if platforms is not None else None
    if metadatabase is not None:
        import_surveys(con, metadatabase, platforms)
        remember_metadatabase(con, metadatabase)
    surveys = pd.read_sql_query(
        "SELECT survey_id, platform, start_time_utc, end_time_utc FROM surveys", con
    )
    query = "SELECT file_id, platform, start_time_utc, end_time_utc FROM raw_files WHERE 1=1"
    params: list[Any] = []
    if only_missing:
        query += " AND survey_id IS NULL"
    if platforms:
        query += f" AND platform IN ({', '.join('?' for _ in platforms)})"
        params.extend(platforms)
    files = pd.read_sql_query(query, con, params=params)
    result = {"overlap": 0, "nearest": 0, "unmatched": 0}
    if files.empty:
        return result
    tolerance = pd.Timedelta(hours=tolerance_hours)
    for column in ("start_time_utc", "end_time_utc"):
        surveys[column] = pd.to_datetime(surveys[column])
        files[column] = pd.to_datetime(files[column])
    files["end_time_utc"] = files["end_time_utc"].fillna(files["start_time_utc"])
    updates = []
    by_platform = {p: g for p, g in surveys.groupby("platform")}
    for row in files.itertuples(index=False):
        candidates = by_platform.get(row.platform)
        if candidates is None or pd.isna(row.start_time_utc):
            result["unmatched"] += 1
            updates.append((None, None, row.file_id))
            continue
        start = candidates["start_time_utc"].values
        end = candidates["end_time_utc"].values
        f_start = np.datetime64(row.start_time_utc)
        f_end = np.datetime64(row.end_time_utc)
        overlap = np.minimum(end, f_end) - np.maximum(start, f_start)
        inside = (start <= f_end) & (end >= f_start)
        if inside.any():
            best = int(np.argmax(np.where(inside, overlap, np.timedelta64(-1, "ns"))))
            method = "overlap"
        else:
            gap = np.maximum(start - f_end, f_start - end)
            best = int(np.argmin(gap))
            if gap[best] > tolerance.to_timedelta64():
                result["unmatched"] += 1
                updates.append((None, None, row.file_id))
                continue
            method = "nearest"
        result[method] += 1
        updates.append((candidates["survey_id"].iloc[best], method, row.file_id))
    with con:
        con.executemany(
            "UPDATE raw_files SET survey_id = ?, survey_link_method = ? WHERE file_id = ?",
            updates,
        )
    return result


def set_survey(
    con: sqlite3.Connection, survey_id: str | None, raw_file_names: Iterable[str]
) -> int:
    """Manually set (or clear) the survey of RAW files, e.g. for corrections."""
    names = list(raw_file_names)
    with con:
        cur = con.executemany(
            "UPDATE raw_files SET survey_id = ?, survey_link_method = ? WHERE raw_file_name = ?",
            [(survey_id, "manual" if survey_id else None, n) for n in names],
        )
    return cur.rowcount


def set_run_status(
    con: sqlite3.Connection, run_id: int, status: str, note: str | None = None
) -> None:
    """Mark a run active, superseded or excluded; the v_* views show active runs only."""
    if status not in RUN_STATUSES:
        raise ValueError(f"status must be one of {RUN_STATUSES}")
    with con:
        cur = con.execute(
            "UPDATE processing_runs SET status = ?, note = COALESCE(?, note) WHERE run_id = ?",
            (status, note, run_id),
        )
    if cur.rowcount == 0:
        raise ValueError(f"No run with run_id={run_id}")


def duplicate_raw_files(con: sqlite3.Connection) -> pd.DataFrame:
    """RAW files that appear in more than one active run (would be double counted)."""
    return pd.read_sql_query(
        "SELECT platform, raw_file_name, COUNT(*) AS n_runs, "
        "GROUP_CONCAT(run_id) AS run_ids FROM v_raw_files "
        "GROUP BY platform, raw_file_name HAVING COUNT(*) > 1 ORDER BY raw_file_name",
        con,
    )


def runs_overview(con: sqlite3.Connection) -> pd.DataFrame:
    return pd.read_sql_query(
        "SELECT r.run_id, r.platform, r.run_name, r.status, "
        "COUNT(f.file_id) AS n_raw_files, MIN(f.start_time_utc) AS first_file_utc, "
        "MAX(f.start_time_utc) AS last_file_utc, SUM(f.n_single_targets) AS n_targets, "
        "SUM(f.survey_id IS NULL) AS n_without_survey, substr(r.config_sha256, 1, 10) AS config, "
        "r.run_path FROM processing_runs r LEFT JOIN raw_files f USING (run_id) "
        "GROUP BY r.run_id ORDER BY r.platform, first_file_utc",
        con,
    )


# --------------------------------------------------------------------------- CLI


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="echopype-fm-db",
        description="Build and update the post-processed acoustic SQLite database.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    init = sub.add_parser("init", help="Create an empty database")
    init.add_argument("--db", required=True)

    ing = sub.add_parser(
        "ingest", help="Add run directories (or folders containing them) to the database"
    )
    ing.add_argument("--db", required=True)
    ing.add_argument("--platform", required=True, help="Platform code, e.g. SAILOR2")
    ing.add_argument("paths", nargs="+", help="Run directories or parent folders")
    ing.add_argument("--replace", action="store_true", help="Re-ingest RAW files already stored")
    ing.add_argument(
        "--metadatabase",
        help="Link new RAW files to surveys in this database (default: the one used last time)",
    )
    ing.add_argument("--survey-tolerance-hours", type=float, default=1.0)
    ing.add_argument("--quiet", action="store_true")

    link = sub.add_parser("link-surveys", help="(Re)assign survey_id from the metadatabase")
    link.add_argument("--db", required=True)
    link.add_argument("--metadatabase", help="Default: the one used last time")
    link.add_argument("--platform", action="append", help="Limit to platform (repeatable)")
    link.add_argument("--all", action="store_true", help="Relink files that have a survey_id")
    link.add_argument("--survey-tolerance-hours", type=float, default=1.0)

    setsv = sub.add_parser("set-survey", help="Manually set the survey_id of RAW files")
    setsv.add_argument("--db", required=True)
    setsv.add_argument("--survey-id", help="Survey id; omit to clear")
    setsv.add_argument("raw_file_names", nargs="+")

    runs = sub.add_parser("runs", help="List processing runs")
    runs.add_argument("--db", required=True)

    status = sub.add_parser("set-run-status", help="Mark a run active/superseded/excluded")
    status.add_argument("--db", required=True)
    status.add_argument("--run-id", type=int, required=True)
    status.add_argument("--status", choices=RUN_STATUSES, required=True)
    status.add_argument("--note")

    dup = sub.add_parser("duplicates", help="RAW files present in more than one active run")
    dup.add_argument("--db", required=True)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = _parser().parse_args(argv)
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 20)

    if args.command == "init":
        with connect(args.db):
            pass
        print(f"Database ready: {args.db}")
    elif args.command == "ingest":
        report = ingest(
            args.db,
            args.paths,
            args.platform,
            replace=args.replace,
            metadatabase=args.metadatabase,
            survey_tolerance_hours=args.survey_tolerance_hours,
            progress=not args.quiet,
        )
        print(report)
        with connect(args.db) as con:
            duplicates = duplicate_raw_files(con)
        if not duplicates.empty:
            print(
                f"NOTE: {len(duplicates)} RAW files are in more than one active run; "
                "see 'echopype-fm-db duplicates' and 'set-run-status'."
            )
    elif args.command == "link-surveys":
        with connect(args.db) as con:
            metadatabase = args.metadatabase or stored_metadatabase(con)
            if metadatabase is None:
                sys.exit("No metadatabase given and none stored; pass --metadatabase.")
            result = link_surveys(
                con,
                metadatabase,
                platforms=args.platform,
                only_missing=not args.all,
                tolerance_hours=args.survey_tolerance_hours,
            )
        print(", ".join(f"{k}: {v}" for k, v in result.items()))
    elif args.command == "set-survey":
        with connect(args.db) as con:
            n = set_survey(con, args.survey_id, args.raw_file_names)
        print(f"Updated {n} rows")
    elif args.command == "runs":
        with connect(args.db) as con:
            print(runs_overview(con).to_string(index=False))
    elif args.command == "set-run-status":
        with connect(args.db) as con:
            set_run_status(con, args.run_id, args.status, args.note)
        print(f"Run {args.run_id} is now {args.status}")
    elif args.command == "duplicates":
        with connect(args.db) as con:
            duplicates = duplicate_raw_files(con)
        print(
            "No RAW file is in more than one active run."
            if duplicates.empty
            else duplicates.to_string(index=False)
        )


if __name__ == "__main__":
    main()
