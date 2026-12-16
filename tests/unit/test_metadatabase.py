import sqlite3
from pathlib import Path

import pandas as pd
import pytest

from echopype_fm_std import acoustic_db, metadatabase


def _track(path: Path, times, lat0=56.0) -> Path:
    times = pd.to_datetime(times)
    n = len(times)
    pd.DataFrame(
        {
            "Time": times.strftime("%Y-%m-%d %H:%M:%S"),
            "Lat": [lat0 + 0.001 * i for i in range(n)],
            "Long": [17.0] * n,
            "Velocity": [0.3] * n,
        }
    ).to_csv(path, sep="\t", index=False)
    return path


def _points(db: Path) -> pd.DataFrame:
    with sqlite3.connect(db) as con:
        return pd.read_sql_query("SELECT * FROM track_points ORDER BY timestamp_utc", con)


def test_import_assigns_surveys_and_interpolates(tmp_path):
    a = _track(tmp_path / "A.txt", ["2026-06-01 10:00", "2026-06-01 10:05", "2026-06-01 13:00"])
    b = _track(tmp_path / "D.txt", ["2026-06-10 08:00", "2026-06-10 08:02"], lat0=57)
    db = tmp_path / "meta.db"

    report = metadatabase.import_tracks(db, [a, b], "SAILOR1", interpolation_seconds=60)

    points = _points(db)
    assert report.surveys == ["SAILOR1_2026_001", "SAILOR1_2026_002"]
    measured = points[points.is_interpolated == 0]
    assert len(measured) == 5
    # 10:00-10:05 is interpolated each minute; the 2 h 55 min gap is not.
    first = points[points.survey_id == "SAILOR1_2026_001"]
    assert first.timestamp_utc.tolist()[:6] == [
        f"2026-06-01T10:0{m}:00Z" for m in range(6)
    ]
    assert len(first) == 7
    assert first.distance_m.isna().sum() == 1  # first point of the survey
    assert measured.source_file.tolist() == ["A.txt"] * 3 + ["D.txt"] * 2
    lat = points.set_index("timestamp_utc").latitude
    assert lat["2026-06-01T10:01:00Z"] == pytest.approx(56.0002)

    summary = metadatabase.survey_summary(db)
    assert summary.survey_id.tolist() == ["SAILOR1_2026_001", "SAILOR1_2026_002"]


def test_incremental_import_continues_or_starts_survey(tmp_path):
    db = tmp_path / "meta.db"
    first = _track(tmp_path / "1.txt", ["2026-06-01 10:00", "2026-06-01 10:02"])
    metadatabase.import_tracks(db, [first], "SAILOR1")

    again = metadatabase.import_tracks(db, [first], "SAILOR1")
    assert (again.rows_already_stored, again.rows_inserted) == (2, 0)

    # Within the 3-day gap: same survey, interpolated from the stored point.
    cont = _track(tmp_path / "2.txt", ["2026-06-01 10:04"])
    report = metadatabase.import_tracks(db, [cont], "SAILOR1")
    assert report.continued_survey == "SAILOR1_2026_001"
    points = _points(db)
    assert points.timestamp_utc.iloc[-2:].tolist() == [
        "2026-06-01T10:03:00Z",
        "2026-06-01T10:04:00Z",
    ]
    assert points.distance_m.iloc[-1] == pytest.approx(55.6, abs=0.1)  # 0.0005 deg
    assert points.timestamp_utc.is_unique

    later = _track(tmp_path / "3.txt", ["2026-06-20 10:00"])
    report = metadatabase.import_tracks(db, [later], "SAILOR1")
    assert report.continued_survey is None
    assert report.surveys == ["SAILOR1_2026_002"]

    other = _track(tmp_path / "4.txt", ["2026-06-01 10:00"])
    assert metadatabase.import_tracks(db, [other], "SAILOR2").surveys == ["SAILOR2_2026_001"]


def test_measured_point_replaces_interpolated_point(tmp_path):
    db = tmp_path / "meta.db"
    metadatabase.import_tracks(
        db, [_track(tmp_path / "1.txt", ["2026-06-01 10:00", "2026-06-01 10:02"])], "SAILOR1"
    )
    assert _points(db).is_interpolated.tolist() == [0, 1, 0]
    # A second logger file has a real fix at 10:01.
    metadatabase.import_tracks(
        db,
        [_track(tmp_path / "2.txt", ["2026-06-01 10:01"], lat0=56.5)],
        "SAILOR1",
        interpolation_seconds=0,
    )
    points = _points(db)
    assert points.is_interpolated.tolist() == [0, 0, 0]
    assert points.latitude.tolist()[1] == 56.5


def test_missing_columns_are_reported(tmp_path):
    bad = tmp_path / "bad.txt"
    pd.DataFrame({"Time": ["2026-06-01"], "Lat": [56]}).to_csv(bad, sep="\t", index=False)
    with pytest.raises(ValueError, match="long"):
        metadatabase.import_tracks(tmp_path / "meta.db", [bad], "SAILOR1")


def test_acoustic_db_links_to_imported_surveys(tmp_path):
    meta = tmp_path / "meta.db"
    track = _track(
        tmp_path / "t.txt", pd.date_range("2026-07-20 12:00", "2026-07-20 13:00", freq="10min")
    )
    metadatabase.import_tracks(meta, [track], "SAILOR2")
    acoustic = tmp_path / "acoustics.db"
    with acoustic_db.connect(acoustic) as con:
        assert acoustic_db.import_surveys(con, meta) == 1
        row = con.execute("SELECT survey_id, platform, start_time_utc FROM surveys").fetchone()
    assert row == ("SAILOR2_2026_001", "SAILOR2", "2026-07-20 12:00:00.000000")


def test_cli(tmp_path, capsys):
    track = _track(tmp_path / "t.txt", ["2026-06-01 10:00", "2026-06-01 10:01"])
    db = str(tmp_path / "meta.db")
    assert metadatabase.main(["import-tracks", "--db", db, "--platform", "X", str(track)]) == 0
    assert metadatabase.main(["surveys", "--db", db]) == 0
    assert "X_2026_001" in capsys.readouterr().out


def _files(db: Path) -> pd.DataFrame:
    with sqlite3.connect(db) as con:
        return pd.read_sql_query("SELECT * FROM track_files ORDER BY file_name", con)


def test_track_files_records_each_imported_file(tmp_path):
    db = tmp_path / "meta.db"
    a = _track(tmp_path / "A.txt", ["2026-06-01 10:00", "2026-06-01 10:05", "2026-06-20 13:00"])
    d = _track(tmp_path / "D.txt", ["2026-06-01 10:05", "2026-06-01 10:07"])
    metadatabase.import_tracks(db, [a, d], "SAILOR1")

    files = _files(db)
    assert files.file_name.tolist() == ["A.txt", "D.txt"]
    row = files.iloc[0]
    assert (row.first_timestamp_utc, row.last_timestamp_utc) == (
        "2026-06-01T10:00:00Z",
        "2026-06-20T13:00:00Z",
    )
    assert (row.n_points, row.n_points_new) == (3, 3)
    assert row.survey_ids == "SAILOR1_2026_001,SAILOR1_2026_002"
    assert row.file_path == str(a.resolve())
    assert len(row.file_sha256) == 64
    # 10:05 is in both files; it is kept from A, so D adds one new point.
    assert files.iloc[1][["n_points", "n_points_new"]].tolist() == [2, 1]

    # Re-importing updates the row instead of adding one.
    metadatabase.import_tracks(db, [a], "SAILOR1")
    files = _files(db)
    assert len(files) == 2
    assert files.iloc[0][["n_points", "n_points_new"]].tolist() == [3, 0]

    listing = metadatabase.track_files(db, "SAILOR1")
    assert listing.file_name.tolist() == ["A.txt", "D.txt"]


def test_track_files_backfilled_for_existing_database(tmp_path):
    db = tmp_path / "meta.db"
    metadatabase.import_tracks(
        db, [_track(tmp_path / "A.txt", ["2026-06-01 10:00", "2026-06-01 10:02"])], "SAILOR1"
    )
    with sqlite3.connect(db) as con:  # a database built before track_files existed
        con.execute("DROP TABLE track_files")

    metadatabase.connect(db).close()

    files = _files(db)
    assert files.file_name.tolist() == ["A.txt"]
    assert files.iloc[0][["n_points", "survey_ids"]].tolist() == [2, "SAILOR1_2026_001"]
    assert files.iloc[0].file_path is None


def _logger_file(path: Path, rows: list[dict]) -> Path:
    # Sailbuoy exports: tab-separated with a trailing tab on every line.
    frame = pd.DataFrame(rows)
    text = "\t".join(frame.columns) + "\t\n"
    for row in frame.itertuples(index=False):
        text += "\t".join("" if pd.isna(v) else str(v) for v in row) + "\t\n"
    path.write_text(text)
    return path


def _log(db: Path, table: str) -> pd.DataFrame:
    with sqlite3.connect(db) as con:
        return pd.read_sql_query(f"SELECT * FROM {table} ORDER BY timestamp_utc", con)


def test_logger_columns_go_to_one_table_per_logger_type(tmp_path):
    db = tmp_path / "meta.db"
    a_old = _logger_file(
        tmp_path / "SB1810A.txt",
        [
            {"Time": "2026-06-01 10:00:00", "Lat": 56.0, "Long": 17.0, "Vel": 0.3, "Leak": 0},
            {"Time": "2026-06-01 10:05:00", "Lat": 56.01, "Long": 17.0, "Vel": 0.4, "Leak": 1},
        ],
    )
    d = _logger_file(
        tmp_path / "SB1810D.txt",
        [
            {"Time": "2026-06-01 10:01:00", "Lat": 56.0, "Long": 17.0, "CTTemp": 12.5,
             "WBT_Status": 9},
            {"Time": "2026-06-01 10:02:00", "Lat": None, "Long": None, "CTTemp": 12.4,
             "WBT_Status": 9},
        ],
    )
    report = metadatabase.import_tracks(db, [a_old, d], "SAILOR1")
    assert report.log_rows_inserted == {"autopilot_log": 2, "datalogger_log": 2}
    assert not report.warnings

    # A newer autopilot file: Vel was dropped, Velocity and a text column appeared.
    a_new = _logger_file(
        tmp_path / "SB1810A3.txt",
        [
            {"Time": "2026-06-01 10:10:00", "Lat": 56.02, "Long": 17.0, "Velocity": 0.5,
             "Leak": 0, "Mode": "auto"},
        ],
    )
    metadatabase.import_tracks(db, [a_new], "SAILOR1")

    auto = _log(db, "autopilot_log")
    assert auto.columns.tolist() == [
        "id", "platform", "timestamp_utc", "survey_id", "source_file", "latitude",
        "longitude", "Vel", "Leak", "Velocity", "Mode",
    ]
    assert auto.Vel.tolist()[:2] == [0.3, 0.4] and pd.isna(auto.Vel.iloc[2])
    assert auto.Velocity.isna().tolist() == [True, True, False]
    assert auto.Mode.iloc[2] == "auto"
    assert auto.survey_id.tolist() == ["SAILOR1_2026_001"] * 3
    assert auto.source_file.tolist() == ["SB1810A.txt"] * 2 + ["SB1810A3.txt"]

    logger = _log(db, "datalogger_log")
    assert logger.CTTemp.tolist() == [12.5, 12.4]
    assert pd.isna(logger.latitude.iloc[1])  # lines without a fix are kept
    assert logger.survey_id.tolist() == ["SAILOR1_2026_001"] * 2
    with sqlite3.connect(db) as con:
        types = dict(con.execute(
            "SELECT name, type FROM pragma_table_info('autopilot_log')"
        ).fetchall())
        assert con.execute("SELECT typeof(Leak) FROM autopilot_log LIMIT 1").fetchone() == (
            "integer",
        )
    assert (types["Velocity"], types["Mode"]) == ("NUMERIC", "TEXT")

    files = _files(db).set_index("file_name")
    assert files.loc["SB1810D.txt", ["log_type", "n_log_rows", "n_log_rows_new"]].tolist() == [
        "D", 2, 2
    ]
    assert files.loc["SB1810D.txt", "n_points"] == 1  # one line had no position

    # Re-importing adds nothing.
    again = metadatabase.import_tracks(db, [a_old, d, a_new], "SAILOR1")
    assert again.log_rows_inserted == {"autopilot_log": 0, "datalogger_log": 0}
    assert len(_log(db, "autopilot_log")) == 3


def test_log_type_override_and_unrecognised_names(tmp_path):
    db = tmp_path / "meta.db"
    rows = [{"Time": "2026-06-01 10:00:00", "Lat": 56.0, "Long": 17.0, "X": 1}]
    odd = _logger_file(tmp_path / "glider_track.txt", rows)

    report = metadatabase.import_tracks(db, [odd], "VOTO_WBT1")
    assert "glider_track.txt" in report.warnings[0]
    assert report.log_rows_inserted == {}
    assert len(_points(db)) == 1

    report = metadatabase.import_tracks(db, [odd], "VOTO_WBT1", log_type="D")
    assert report.log_rows_inserted == {"datalogger_log": 1}
    assert metadatabase.detect_log_type(Path("SB2530D-2.txt")) == "D"
    assert metadatabase.detect_log_type(Path("sb2017a.txt")) == "A"
