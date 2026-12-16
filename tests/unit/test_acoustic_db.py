import sqlite3
from pathlib import Path

import pandas as pd
import pytest
import yaml

from echopype_fm_std import acoustic_db

STEM = "SLUAquaSailor2020V2-Phase0-D20260720-T124114-0"
CONFIG = {
    "input": {"transducer_depth_m": 0.5},
    "single_target": {"enabled": True, "params": {"TS_comp_min": -60}},
    "echo_integration": {"enabled": True, "layer_size_m": 10.0},
    "output": {"targets_directory": "single_targets", "integration_directory": "integration"},
}


def _make_run(parent: Path, name: str = "amber-47", stems=(STEM,), config=CONFIG) -> Path:
    run = parent / name
    for sub in ("single_targets", "integration", "boundary_lines", "masks"):
        (run / sub).mkdir(parents=True, exist_ok=True)
    (run / "config.yaml").write_text(yaml.safe_dump(config))
    survey = {
        "survey_start_time": "2026-07-20 12:41:16.019758",
        "survey_end_time": "2026-07-20 12:46:14.410908",
        "survey_start_latitude": 56.07,
        "survey_start_longitude": 17.11,
        "survey_end_latitude": 56.08,
        "survey_end_longitude": 17.12,
        "single_target_TS_comp_min_dB": -60.0,
    }
    for stem in stems:
        pd.DataFrame(
            {
                "ping_time": ["2026-07-20 12:41:19.009941", "2026-07-20 12:41:20.5"],
                "target_latitude": [56.07, 56.07],
                "target_longitude": [17.11, 17.11],
                **{k: [v, v] for k, v in survey.items()},
                "single_target_range": [13.8, 15.4],
                "compensated_TS": [-44.2, -45.7],
                "channel": ["EKA ES200-7CDK-Split"] * 2,
                "range_sample": [2373.0, 2643.0],
                "frequency_nominal": [200000.0] * 2,
                "ping_index": [2.0, 3.0],
                "new_column": [1, 2],
            }
        ).to_csv(run / "single_targets" / f"{stem}_single_targets.csv", index=False)
        pd.DataFrame(
            {
                "ping_time_start": [survey["survey_start_time"]] * 2,
                "ping_time_end": [survey["survey_end_time"]] * 2,
                "ping_time": ["2026-07-20 12:42:55.464514304"] * 2,
                "latitude": [56.07] * 2,
                "longitude": [17.11] * 2,
                "distance": [0.0, 0.0],
                "layer_start_depth_m": [0.0, 10.0],
                "layer_end_depth_m": [10.0, 20.0],
                "NASC_m2_nmi2": [39.9, 8.3],
                "NASC_variance_m4_nmi4": [20.5, 132.7],
                "n_pings": [138.0, 138.0],
                "n_samples": [197282.0, 236670.0],
            }
        ).to_csv(run / "integration" / f"{stem}_echo_integration.csv", index=False)
        times = ["2026-07-20 12:41:16.019758", "2026-07-20 12:41:17.5"]
        pd.DataFrame({"ping_time": times, "surface_range_m": [6.1, 6.0]}).to_csv(
            run / "boundary_lines" / f"{stem}_surface.csv", index=False
        )
        pd.DataFrame({"ping_time": times, "bottom_range_m": [41.5, 41.6]}).to_csv(
            run / "boundary_lines" / f"{stem}_bottom.csv", index=False
        )
    # A file that failed half-way: boundary lines but no completion marker.
    pd.DataFrame({"ping_time": ["2026-07-20 13:00:00"], "surface_range_m": [1.0]}).to_csv(
        run / "boundary_lines" / "partial_surface.csv", index=False
    )
    (run / "processing.log").write_text(
        f"2026-12-01T10:00:00+00:00 | DONE  | 81.20s | /nas/{STEM}.raw\n"
        "2026-12-01T10:01:00+00:00 | ERROR | 3.10s | /nas/partial.raw | ValueError: boom\n"
    )
    return run


def _make_metadatabase(path: Path) -> Path:
    con = sqlite3.connect(path)
    con.execute(
        "CREATE TABLE track_points (platform TEXT, survey_id TEXT, timestamp_utc TEXT)"
    )
    con.executemany(
        "INSERT INTO track_points VALUES (?, ?, ?)",
        [
            ("SAILOR2", "SAILOR2_2026_007", "2026-06-17T12:57:41Z"),
            ("SAILOR2", "SAILOR2_2026_007", "2026-08-04T13:49:58Z"),
            ("SAILOR1", "SAILOR1_2026_001", "2026-07-01T00:00:00Z"),
            ("SAILOR1", "SAILOR1_2026_001", "2026-08-01T00:00:00Z"),
        ],
    )
    con.commit()
    con.close()
    return path


def _query(db: Path, sql: str) -> pd.DataFrame:
    with sqlite3.connect(db) as con:
        return pd.read_sql_query(sql, con)


def test_ingest_normalises_and_links_surveys(tmp_path):
    _make_run(tmp_path / "nas")
    db = tmp_path / "acoustics.db"
    meta = _make_metadatabase(tmp_path / "meta.db")

    report = acoustic_db.ingest(db, [tmp_path / "nas"], "SAILOR2", metadatabase=meta)

    assert report.files_added == 1
    assert report.rows == {"pings": 2, "single_targets": 2, "echo_integration": 2}
    files = _query(db, "SELECT * FROM v_raw_files")
    assert files.loc[0, "raw_file_name"] == f"{STEM}.raw"
    assert files.loc[0, "start_time_utc"] == "2026-07-20 12:41:16.019758"
    assert files.loc[0, "start_latitude"] == 56.07
    assert files.loc[0, "survey_id"] == "SAILOR2_2026_007"  # not the SAILOR1 survey

    targets = _query(db, "SELECT * FROM v_single_targets ORDER BY ping_time")
    assert targets["channel"].tolist() == ["EKA ES200-7CDK-Split"] * 2
    assert targets["target_depth_m"].tolist() == pytest.approx([14.3, 15.9])
    assert targets["ping_index"].tolist() == [2, 3]
    assert '"new_column": 1' in targets.loc[0, "extra_json"]

    pings = _query(db, "SELECT * FROM v_pings ORDER BY ping_time")
    assert pings["bottom_depth_m"].tolist() == pytest.approx([42.0, 42.1])
    integration = _query(db, "SELECT * FROM v_echo_integration")
    assert integration.loc[0, "ping_time"] == "2026-07-20 12:42:55.464514"
    log = _query(db, "SELECT status FROM processing_log ORDER BY logged_at")
    assert log["status"].tolist() == ["DONE", "ERROR"]
    params = _query(db, "SELECT * FROM run_parameters WHERE key='input.transducer_depth_m'")
    assert params.loc[0, "value_num"] == 0.5


def test_ingest_is_incremental_and_replace_reingests(tmp_path):
    run = _make_run(tmp_path / "nas")
    db = tmp_path / "acoustics.db"
    acoustic_db.ingest(db, [run], "SAILOR2")

    again = acoustic_db.ingest(db, [run], "SAILOR2")
    assert (again.files_added, again.files_skipped) == (0, 1)

    _make_run(tmp_path / "nas", stems=(STEM, STEM.replace("T124114", "T125114")))
    more = acoustic_db.ingest(db, [run], "SAILOR2")
    assert (more.files_added, more.files_skipped) == (1, 1)

    replaced = acoustic_db.ingest(db, [run], "SAILOR2", replace=True)
    assert replaced.files_replaced == 2
    assert _query(db, "SELECT COUNT(*) AS n FROM single_targets").n[0] == 4
    assert _query(db, "SELECT COUNT(*) AS n FROM processing_runs").n[0] == 1


def test_run_status_hides_superseded_runs(tmp_path):
    _make_run(tmp_path / "nas", "amber-47")
    changed = {**CONFIG, "input": {"transducer_depth_m": 0.6}}
    _make_run(tmp_path / "nas", "birch-12", config=changed)
    db = tmp_path / "acoustics.db"
    acoustic_db.ingest(db, [tmp_path / "nas"], "SAILOR2")

    with acoustic_db.connect(db) as con:
        assert len(acoustic_db.duplicate_raw_files(con)) == 1
        acoustic_db.set_run_status(con, 1, "superseded", note="old transducer depth")
        assert acoustic_db.duplicate_raw_files(con).empty
    assert _query(db, "SELECT COUNT(*) AS n FROM v_single_targets").n[0] == 2
    assert _query(db, "SELECT COUNT(*) AS n FROM single_targets").n[0] == 4


def test_link_surveys_uses_tolerance(tmp_path):
    db = tmp_path / "acoustics.db"
    _make_run(tmp_path / "nas")
    acoustic_db.ingest(db, [tmp_path / "nas"], "SAILOR1")
    meta = tmp_path / "meta.db"
    con = sqlite3.connect(meta)
    con.execute("CREATE TABLE track_points (platform TEXT, survey_id TEXT, timestamp_utc TEXT)")
    con.execute("INSERT INTO track_points VALUES ('SAILOR1', 'S1', '2026-07-20T13:30:00Z')")
    con.commit()
    con.close()

    with acoustic_db.connect(db) as con:
        assert acoustic_db.link_surveys(con, meta, tolerance_hours=0.5)["unmatched"] == 1
        assert acoustic_db.link_surveys(con, meta, tolerance_hours=1)["nearest"] == 1
        acoustic_db.set_survey(con, "MANUAL_1", [f"{STEM}.raw"])
        row = con.execute("SELECT survey_id, survey_link_method FROM raw_files").fetchone()
    assert row == ("MANUAL_1", "manual")


def test_metadatabase_path_is_remembered(tmp_path):
    db = tmp_path / "acoustics.db"
    meta = _make_metadatabase(tmp_path / "meta.db")
    _make_run(tmp_path / "nas", "amber-47")
    acoustic_db.ingest(db, [tmp_path / "nas" / "amber-47"], "SAILOR2", metadatabase=meta)

    _make_run(tmp_path / "nas2", "birch-12")
    acoustic_db.ingest(db, [tmp_path / "nas2"], "SAILOR2")  # no metadatabase given
    surveys = _query(db, "SELECT run_id, survey_id FROM raw_files ORDER BY run_id")
    assert surveys["survey_id"].tolist() == ["SAILOR2_2026_007"] * 2
