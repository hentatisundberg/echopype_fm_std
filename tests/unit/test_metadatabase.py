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
