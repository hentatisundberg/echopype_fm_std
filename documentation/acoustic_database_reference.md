# Post-processed acoustic database: reference

## Purpose

`echopype-fm-db` (`src/echopype_fm_std/acoustic_db.py`) collects the
per-RAW-file CSV outputs written by `echopype-fm run-folder` into a single
SQLite database. The database:

- holds several platforms (same codes as `track_points.platform` in the
  sailbuoy metadatabase);
- stores each processing run with its full configuration;
- stores values that the CSVs repeat on every row only once;
- links every RAW file to a `survey_id` from the metadatabase;
- grows incrementally as new missions are processed.

It needs only pandas, PyYAML and the standard library (no Echopype), so it
can run on any analysis machine.

``` text
NAS run directories (per platform / year)          sailbuoy_metadatabase.db
  <run-name>/config.yaml ───────────────┐            track_points
  <run-name>/processing.log ────────────┤              (platform, survey_id,
  single_targets/*_single_targets.csv ──┤               timestamp_utc, ...)
  integration/*_echo_integration.csv ───┼── ingest ──┐        │
  boundary_lines/*_surface.csv ─────────┤            │        │ link-surveys
  boundary_lines/*_bottom.csv ──────────┤            ▼        ▼
  masks/*_mask_summary.csv ─────────────┘        acoustics.db (SQLite)
```

## 1. Input: run directories

`run-folder` writes each batch to one run directory named like `amber-47`
under the output parent, e.g.
`/mnt/BSP_NAS2_work/Acoustics_output_data/SLU_Sailor2/2026/amber-47/`:

| File | Content | Rows |
| --- | --- | --- |
| `config.yaml` | Copy of the configuration used for the run | – |
| `processing.log` | `timestamp \| DONE/ERROR \| elapsed \| raw path [\| message]` | 1 per processed RAW file |
| `single_targets/<stem>_single_targets.csv` | Detected single targets | 1 per target |
| `integration/<stem>_echo_integration.csv` | NASC per distance × depth cell | 1 per non-empty cell |
| `boundary_lines/<stem>_surface.csv` | `ping_time, surface_range_m` | 1 per ping |
| `boundary_lines/<stem>_bottom.csv` | `ping_time, bottom_range_m` | 1 per ping |
| `masks/<stem>_mask_summary.csv` | File-level start/end time and position, surface/bottom depth statistics | 1 |

Subfolder names are read from the run's `config.yaml` (`output.*_directory`),
falling back to the defaults above.

**Completion rule.** A RAW file is ingested only when its
`*_single_targets.csv` exists: the pipeline writes it last, and `run-folder`
uses the same file as its resume marker. When `single_target.enabled` is
false, `*_mask_summary.csv` is the marker instead. Files that failed half-way
(boundary lines but no marker) are left out; their `ERROR` line is still
stored in `processing_log`. A target CSV with a header but no rows means the
file was processed and had zero targets (`n_single_targets = 0`).

## 2. Schema

``` text
platforms ─┬─< surveys
           ├─< processing_runs ─┬─< run_parameters
           │                    ├─< processing_log
           └────────────────────┴─< raw_files ─┬─< pings
                                               ├─< single_targets >── channels
                                               └─< echo_integration
raw_files.survey_id ··· surveys.survey_id ··· metadatabase track_points.survey_id
```

All times are UTC text, `YYYY-MM-DD HH:MM:SS.ffffff` (fixed six decimals, so
text order is time order; works with SQLite `julianday()` and
`pd.to_datetime`). Nanosecond times in the CSVs are truncated to
microseconds. Foreign keys cascade: deleting a run or a RAW file deletes its
rows in the child tables.

### `platforms`

| Column | Description |
| --- | --- |
| `platform` (PK) | Platform code, e.g. `SAILOR1`, `SAILOR2` |
| `description` | Free text (optional) |
| `added_at_utc` | When first seen |

### `surveys`

Survey windows cached from the metadatabase (refreshed by `link-surveys` and
by `ingest --metadatabase`).

| Column | Description |
| --- | --- |
| `survey_id` (PK) | As in `track_points.survey_id`, e.g. `SAILOR2_2026_007` |
| `platform` | Platform |
| `start_time_utc`, `end_time_utc` | First and last track point of the survey |
| `n_track_points` | Number of track points |
| `updated_at_utc` | Last refresh |

### `processing_runs`

One row per run directory and configuration. Identity is
`(platform, run_name, config_sha256)`; the hash is of the parsed YAML, so
comment or formatting changes do not create a new run.

| Column | Description |
| --- | --- |
| `run_id` (PK) | Integer id |
| `platform`, `run_name` | e.g. `SAILOR2`, `amber-47` |
| `config_sha256`, `config_yaml` | Hash and full text of `config.yaml` |
| `run_path` | Path the run was last ingested from |
| `status` | `active` (default), `superseded` or `excluded`; views show `active` only |
| `note` | Reason for the status |
| `transducer_depth_m`, `gain_correction`, `equivalent_beam_angle`, `temperature`, `salinity` | From `input`, `calibration`, `environment` |
| `surface_method`, `bottom_method`, `segmentation_model` | Detection settings |
| `single_target_enabled`, `single_target_method`, `TS_comp_min`, `TS_comp_max` | Target settings |
| `integration_enabled`, `integration_relative_to_surface`, `layer_size_m`, `distance_bin_nmi` | Integration settings |
| `first_ingested_at_utc`, `last_ingested_at_utc` | Ingest times |

### `run_parameters`

Every config value, flattened: `(run_id, key, value, value_num)`, e.g.
`bottom.params.r0 → '5.0', 5.0`. `value_num` is filled for numeric values;
lists are stored as JSON text.

### `processing_log`

`(run_id, logged_at, raw_file_name, status, elapsed_s, message)` from
`processing.log`, including failed files. Re-ingesting does not duplicate
lines.

### `raw_files`

One row per RAW file per run; everything that is constant within a file.
Unique on `(run_id, raw_file_name)`; the same RAW file can be in several runs
(reprocessing).

| Column | Description | Source (first available) |
| --- | --- | --- |
| `file_id` (PK) | Integer id | – |
| `run_id`, `platform` | Run and platform | ingest |
| `raw_file_name` | `<stem>.raw` | file name |
| `survey_id`, `survey_link_method` | Linked survey; `overlap`, `nearest` or `manual` | `link-surveys` / `set-survey` |
| `start_time_utc`, `end_time_utc` | First/last ping | mask summary → target `survey_start/end_time` → integration `ping_time_start/end` → boundary lines → time in file name |
| `start_/end_latitude`, `start_/end_longitude` | Position at first/last ping | mask summary → target `survey_*_latitude/longitude` |
| `mean_latitude`, `mean_longitude` | Mean position | mask summary |
| `surface_depth_{max,mean}_m`, `surface_depth_variance_m2`, `bottom_depth_{max,mean}_m`, `bottom_depth_variance_m2` | Boundary statistics (depth = range + transducer depth) | mask summary |
| `n_pings`, `n_single_targets`, `n_integration_cells` | Row counts; NULL when the CSV was missing | – |
| `has_single_targets`, `has_integration`, `has_surface`, `has_bottom`, `has_mask_summary` | 1 if that CSV existed | – |
| `ingested_at_utc` | Ingest time | – |

If a column that should be constant (e.g. `survey_start_time`) varies within
one CSV, the first value is kept and the ingest prints a warning.

### `channels`

`(channel_id, channel, frequency_nominal)`, e.g.
`EKA 266980-07 ES200-7CDK-Split, 200000.0`.

### `pings`

Surface and bottom lines merged on `ping_time`. Primary key
`(file_id, ping_time)`.

| Column | CSV |
| --- | --- |
| `ping_time` | `ping_time` (both files) |
| `surface_range_m` | `_surface.csv` |
| `bottom_range_m` | `_bottom.csv` |

### `single_targets`

Columns keep the CSV names. `target_id` (PK), `file_id`, `channel_id`, then:
`ping_time, ping_index, target_latitude, target_longitude,
single_target_range, single_target_alongship_angle,
single_target_athwartship_angle, uncompensated_TS, compensated_TS,
range_sample, iinf, isup, pulse_len_samples, norm_pulse_len,
single_target_athwartship_angle_sd, single_target_alongship_angle_sd,
beam_comp_db, plike_peak, extra_json`.

Moved out of the row: `survey_start/end_time`,
`survey_start/end_latitude/longitude` → `raw_files`; `channel`,
`frequency_nominal` → `channels`; `single_target_TS_comp_min_dB` →
`processing_runs.TS_comp_min`. Any CSV column the code does not know (from a
future pipeline version) is kept in `extra_json`.

### `echo_integration`

Primary key `(file_id, distance, layer_start_depth_m)`. Columns:
`distance, layer_start_depth_m, layer_end_depth_m, ping_time, latitude,
longitude, NASC_m2_nmi2, NASC_variance_m4_nmi4, n_pings, n_samples`.
`ping_time_start/ping_time_end` are the file's first/last ping and move to
`raw_files`. Layer depths are below the detected surface when
`integration_relative_to_surface = 1` for the run.

### Views

Use these for analysis. They join platform, survey, run and channel and
include **only runs with `status = 'active'`**.

| View | Adds |
| --- | --- |
| `v_raw_files` | `run_name`, `run_status`, `transducer_depth_m` |
| `v_pings` | `platform, survey_id, run_id, raw_file_name`, `surface_depth_m`, `bottom_depth_m` (range + run transducer depth) |
| `v_single_targets` | `platform, survey_id, run_id, raw_file_name, channel, frequency_nominal`, `target_depth_m` |
| `v_echo_integration` | `platform, survey_id, run_id, raw_file_name` |
| `v_survey_summary` | Per platform × survey: file count, first/last ping, ping/target/cell totals |

Depth columns are NULL when the run has no `input.transducer_depth_m`.

## 3. Survey linking

Survey windows are `MIN/MAX(timestamp_utc)` of `track_points` grouped by
`platform, survey_id`. For each RAW file, among surveys of the **same
platform**:

1. if one or more windows overlap the file, take the one with the largest
   overlap → `survey_link_method = 'overlap'`;
2. otherwise take the nearest window if the gap is within
   `--survey-tolerance-hours` (default 1) → `'nearest'`;
3. otherwise leave `survey_id` NULL.

The metadatabase is maintained with `echopype-fm-meta import-tracks` (see
the README, "Navigation database"). The acoustic database remembers the last
metadatabase path in `db_info.metadatabase_path`, so `ingest` and
`link-surveys` without `--metadatabase` use it.

`ingest --metadatabase` links only new, unlinked files. `link-surveys` links
unlinked files; with `--all` it relinks every file (e.g. after surveys were
redefined in the metadatabase), which also overwrites manual links.
`set-survey` sets or clears the survey for named RAW files
(`survey_link_method = 'manual'`).

## 4. Commands

```bash
# Create an empty database (ingest also creates it)
echopype-fm-db init --db acoustics.db

# Ingest a platform's outputs; paths can be run directories or any parent
echopype-fm-db ingest --db acoustics.db --platform SAILOR2 \
    --metadatabase data/positions/sailbuoy_metadatabase.db \
    /mnt/BSP_NAS2_work/Acoustics_output_data/SLU_Sailor2/2026
#   --replace                    reload RAW files already stored for the run
#   --survey-tolerance-hours H   tolerance for 'nearest' survey links
#   --quiet                      no progress output

echopype-fm-db runs --db acoustics.db          # runs, counts, unlinked files
echopype-fm-db duplicates --db acoustics.db    # RAW files in >1 active run
echopype-fm-db set-run-status --db acoustics.db --run-id 3 \
    --status superseded --note "reprocessed with new bottom model"
echopype-fm-db link-surveys --db acoustics.db \
    --metadatabase data/positions/sailbuoy_metadatabase.db [--platform SAILOR2] [--all]
echopype-fm-db set-survey --db acoustics.db --survey-id SAILOR2_2026_007 FILE.raw
```

Without the installed entry point: `python -m echopype_fm_std.acoustic_db …`.

The same functions are available from Python: `ingest`, `connect`,
`link_surveys`, `import_surveys`, `set_survey`, `set_run_status`,
`duplicate_raw_files`, `runs_overview`.

## 5. Workflows

**After a new mission.** Process the RAW files with `run-folder`, then run the
same `ingest` command on the platform/year folder. Only RAW files that are
not yet stored for their run are added; each file is its own transaction, so
an interrupted ingest can be rerun.

**Reprocessing with a new configuration.** `run-folder` creates a new run
directory; ingesting it adds a new `processing_runs` row. Both runs are now
active and `ingest` reports duplicates. Mark the old run `superseded` (or the
new one `excluded`) so the views do not double count. Base tables keep both
for comparison.

**New platform.** Ingest with its `--platform` code; nothing else changes.

**Metadatabase updated.** Import the new tracks with `echopype-fm-meta
import-tracks`, then run `link-surveys` (add `--all` if existing survey
definitions changed).

## 6. Example queries

```python
import sqlite3

import pandas as pd

con = sqlite3.connect("acoustics.db")

# Targets of one survey, with depth
targets = pd.read_sql_query(
    "SELECT * FROM v_single_targets WHERE survey_id = ?",
    con, params=["SAILOR2_2026_007"], parse_dates=["ping_time"],
)

# Mean NASC per survey and depth layer
nasc = pd.read_sql_query(
    """
    SELECT platform, survey_id, layer_start_depth_m,
           AVG(NASC_m2_nmi2) AS mean_nasc, COUNT(*) AS n_cells
    FROM v_echo_integration
    GROUP BY platform, survey_id, layer_start_depth_m
    """,
    con,
)

# Join track points from the metadatabase
con.execute("ATTACH 'data/positions/sailbuoy_metadatabase.db' AS meta")
track = pd.read_sql_query(
    "SELECT * FROM meta.track_points WHERE survey_id = ?",
    con, params=["SAILOR2_2026_007"],
)

# Value of any config setting per run
pd.read_sql_query(
    "SELECT run_id, value FROM run_parameters WHERE key = 'bottom.params.r0'", con
)
```

```sql
-- Files that failed in processing
SELECT r.platform, r.run_name, l.raw_file_name, l.message
FROM processing_log l JOIN processing_runs r USING (run_id)
WHERE l.status = 'ERROR';

-- RAW files without a survey
SELECT platform, raw_file_name, start_time_utc
FROM v_raw_files WHERE survey_id IS NULL;
```

## 7. Notes and limits

- `--platform` is required: RAW file names do not reliably identify the
  platform (the metadatabase lists `SLUAquaSailor2020V1-…` files under
  `SAILOR2`).
- The schema version is stored in `db_info`; code refuses to open a database
  with a newer schema version.
- `*.db` files are git-ignored; keep the database on the NAS or another backed
  up location.
- Tests: `tests/unit/test_acoustic_db.py`, `tests/unit/test_metadatabase.py`.
