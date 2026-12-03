import os
import re
import signal
import time
from pathlib import Path

import pytest

from echopype_fm_std import batch


def _sleep_worker(seconds: float) -> int:
    time.sleep(seconds)
    return os.getpid()


def _raise_worker() -> None:
    raise RuntimeError("worker failed")


def _wait_for_worker_exit(pid: int) -> None:
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return
        time.sleep(0.05)
    pytest.fail(f"worker {pid} is still alive")


def test_managed_process_pool_reaps_workers_after_normal_completion():
    with batch._ManagedProcessPool(workers=1, shutdown_timeout=1) as pool:
        future = pool.submit(_sleep_worker, 0)
        worker_pid = future.result()

    _wait_for_worker_exit(worker_pid)


def test_run_pipeline_worker_returns_no_large_pipeline_objects(monkeypatch, tmp_path):
    class _BeamGroup:
        attrs = {"source_file": "source.raw"}

    marker = object()

    def fake_run_pipeline(**kwargs):
        return {
            "beam_group": _BeamGroup(),
            "echo_data": marker,
            "sv": marker,
            "bottom": marker,
            "stages_completed": ["read_raw"],
        }

    monkeypatch.setattr(batch, "run_pipeline", fake_run_pipeline)

    result = batch._run_pipeline_worker(
        tmp_path / "sample.raw",
        tmp_path / "navigation.db",
        tmp_path / "config.yaml",
        "TEST",
        tmp_path / "output",
        tmp_path / "run",
    )

    assert "echo_data" not in result
    assert "sv" not in result
    assert "bottom" not in result
    assert result["source_file"] == "source.raw"


def test_run_pipeline_worker_collects_benchmark_timings(monkeypatch, tmp_path):
    class _BeamGroup:
        attrs = {"source_file": "source.raw"}

    def fake_run_pipeline(**kwargs):
        timings = kwargs["timings"]
        timings["read_raw"] = 1.25
        return {
            "beam_group": _BeamGroup(),
            "stages_completed": ["read_raw"],
        }

    monkeypatch.setattr(batch, "run_pipeline", fake_run_pipeline)

    result = batch._run_pipeline_worker(
        tmp_path / "sample.raw",
        tmp_path / "navigation.db",
        tmp_path / "config.yaml",
        "TEST",
        tmp_path / "output",
        tmp_path / "run",
        collect_timings=True,
    )

    assert result["timings"] == {"read_raw": 1.25}
    assert result["total_seconds"] >= 0


def test_managed_process_pool_reaps_workers_after_worker_failure():
    with pytest.raises(RuntimeError, match="worker failed"):
        with batch._ManagedProcessPool(workers=1, shutdown_timeout=1) as pool:
            pool.submit(_raise_worker).result()


def test_managed_process_pool_reaps_workers_after_keyboard_interrupt():
    with pytest.raises(KeyboardInterrupt):
        with batch._ManagedProcessPool(workers=1, shutdown_timeout=1) as pool:
            pool.submit(_sleep_worker, 10)
            os.kill(os.getpid(), signal.SIGINT)


def test_managed_process_pool_reaps_workers_after_sigterm():
    with pytest.raises(batch._PipelineShutdown, match="SIGTERM"):
        with batch._ManagedProcessPool(workers=1, shutdown_timeout=1) as pool:
            pool.submit(_sleep_worker, 10)
            os.kill(os.getpid(), signal.SIGTERM)


def test_managed_process_pool_reaps_workers_after_timeout():
    with pytest.raises(TimeoutError):
        with batch._ManagedProcessPool(workers=1, shutdown_timeout=1) as pool:
            pool.submit(_sleep_worker, 10).result(timeout=0.05)
            raise TimeoutError("task timed out")


def test_sequential_managed_process_pool_runs_do_not_accumulate_workers():
    worker_pids = []
    for _ in range(2):
        with batch._ManagedProcessPool(workers=1, shutdown_timeout=1) as pool:
            worker_pids.append(pool.submit(_sleep_worker, 0).result())

    for worker_pid in worker_pids:
        _wait_for_worker_exit(worker_pid)


def test_run_folder_resumes_only_matching_config(tmp_path, monkeypatch):
    raw_directory = tmp_path / "raw"
    raw_directory.mkdir()
    processed_raw = raw_directory / "processed.raw"
    pending_raw = raw_directory / "pending.raw"
    processed_raw.touch()
    pending_raw.touch()

    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "navigation:\n"
        "  platform: TEST\n"
        "output:\n"
        "  directory: output\n"
        "  targets_directory: targets\n",
        encoding="utf-8",
    )
    run_directory = tmp_path / "output" / "archive" / "amber-47"
    target_directory = run_directory / "targets"
    target_directory.mkdir(parents=True)
    (run_directory / "config.yaml").write_text(config_path.read_text(), encoding="utf-8")
    (target_directory / "processed_single_targets.csv").touch()

    calls: list[Path] = []
    call_kwargs: list[dict] = []

    def fake_run_pipeline(**kwargs):
        calls.append(kwargs["raw_path"])
        call_kwargs.append(kwargs)
        return {
            "raw_path": kwargs["raw_path"],
            "stages_completed": [],
            "echo_data": object(),
            "sv": object(),
            "bottom": object(),
        }

    monkeypatch.setattr(batch, "run_pipeline", fake_run_pipeline)

    results = batch.run_folder(
        raw_directory=raw_directory,
        navigation_db=tmp_path / "navigation.db",
        config_path=config_path,
        output_path=tmp_path / "output",
    )

    assert calls == [pending_raw]
    assert [result["raw_path"] for result in results] == [pending_raw]
    assert "echo_data" not in results[0]
    output_directory = call_kwargs[0]["output_directory"]
    assert output_directory.parent == tmp_path / "output" / "archive"
    assert output_directory == run_directory
    assert output_directory.name.split("-")[0] in batch._BATCH_RUN_WORDS
    assert output_directory.name.split("-")[1].isdigit()
    assert len(output_directory.name.split("-")[1]) == 2


def test_run_folder_creates_new_directory_for_different_config(tmp_path, monkeypatch):
    raw_directory = tmp_path / "raw"
    raw_directory.mkdir()
    raw_path = raw_directory / "sample.raw"
    raw_path.touch()

    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "navigation:\n  platform: TEST\noutput:\n  directory: output\n",
        encoding="utf-8",
    )
    old_run = tmp_path / "output" / "archive" / "amber-47"
    old_run.mkdir(parents=True)
    (old_run / "config.yaml").write_text(
        "navigation:\n  platform: TEST\noutput:\n  directory: output\nbottom:\n  method: legacy\n",
        encoding="utf-8",
    )

    calls: list[dict] = []

    def fake_run_pipeline(**kwargs):
        calls.append(kwargs)
        return {"raw_path": kwargs["raw_path"], "stages_completed": []}

    monkeypatch.setattr(batch, "run_pipeline", fake_run_pipeline)
    batch.run_folder(
        raw_directory,
        tmp_path / "navigation.db",
        config_path,
        output_path=tmp_path / "output",
    )

    assert len(calls) == 1
    assert calls[0]["output_directory"] != old_run
    assert calls[0]["output_directory"].parent == tmp_path / "output"


def test_run_folder_logs_processing_times_and_errors(tmp_path, monkeypatch, capsys):
    raw_directory = tmp_path / "raw"
    raw_directory.mkdir()
    failed_raw = raw_directory / "a-failed.raw"
    successful_raw = raw_directory / "b-successful.raw"
    failed_raw.touch()
    successful_raw.touch()
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "navigation:\n  platform: TEST\noutput:\n  directory: output\n",
        encoding="utf-8",
    )

    def fake_run_pipeline(**kwargs):
        if kwargs["raw_path"] == failed_raw:
            raise ValueError("invalid datagram")
        return {
            "stages_completed": ["read_raw"],
            "output_directory": kwargs["output_directory"],
        }

    monkeypatch.setattr(batch, "run_pipeline", fake_run_pipeline)
    results = batch.run_folder(
        raw_directory,
        tmp_path / "navigation.db",
        config_path,
        output_path=tmp_path / "output",
        continue_on_error=True,
    )

    assert len(results) == 1
    run_directory = results[0]["output_directory"]
    log_path = Path(run_directory) / "processing.log"
    log = log_path.read_text(encoding="utf-8")
    log_entries = log.splitlines()
    assert len(log_entries) == 2
    assert all(re.search(r"\|\s+\d+\.\d{2}s\s+\|", entry) for entry in log_entries)
    assert "DONE" in log
    assert "b-successful.raw" in log
    assert "ERROR" in log
    assert "a-failed.raw" in log
    assert "ValueError: invalid datagram" in log
    output = capsys.readouterr().out
    assert "[1/2] PROCESSING a-failed.raw" in output
    assert "[2/2] DONE b-successful.raw" in output
    assert "[1/2] ERROR a-failed.raw" in output


def test_new_batch_directory_is_marked_before_workers_start(tmp_path):
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "navigation:\n  platform: TEST\noutput:\n  directory: output\n",
        encoding="utf-8",
    )

    output_directory = batch._create_batch_output_directory(
        tmp_path / "output",
        config_path,
    )

    assert (output_directory / "config.yaml").read_text(encoding="utf-8") == (
        config_path.read_text(encoding="utf-8")
    )
    assert batch._find_matching_run_directory(tmp_path / "output", config_path) == (
        output_directory
    )


def test_run_folder_rejects_nonpositive_worker_count(tmp_path):
    raw_directory = tmp_path / "raw"
    raw_directory.mkdir()
    (raw_directory / "sample.raw").touch()
    config_path = tmp_path / "config.yaml"
    config_path.write_text("navigation:\n  platform: TEST\n", encoding="utf-8")

    try:
        batch.run_folder(
            raw_directory,
            tmp_path / "navigation.db",
            config_path,
            workers=0,
        )
    except ValueError as exc:
        assert str(exc) == "workers must be at least 1."
    else:
        raise AssertionError("run_folder should reject workers=0")
