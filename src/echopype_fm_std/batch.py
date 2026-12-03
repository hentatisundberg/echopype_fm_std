from __future__ import annotations

import fcntl
import gc
import multiprocessing
import secrets
import signal
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from shutil import copy2
from threading import current_thread, main_thread
from time import monotonic, perf_counter, sleep
from typing import Any, Iterator

from .config import load_config
from .pipeline import run_pipeline

_BATCH_RUN_WORDS = (
    "amber",
    "cedar",
    "coral",
    "dawn",
    "fern",
    "harbor",
    "lumen",
    "meadow",
    "pebble",
    "raven",
)
_DEFAULT_SHUTDOWN_TIMEOUT = 30.0


class _ManagedProcessPool:
    """Own a process pool and forcefully reap only its worker processes."""

    def __init__(self, workers: int, shutdown_timeout: float) -> None:
        if shutdown_timeout <= 0:
            raise ValueError("shutdown_timeout must be greater than zero.")
        self._shutdown_timeout = shutdown_timeout
        self._executor = ProcessPoolExecutor(
            max_workers=workers,
            mp_context=multiprocessing.get_context("spawn"),
            max_tasks_per_child=1,
        )
        self._previous_handlers: dict[int, Any] = {}
        self._shutting_down = False

    def __enter__(self) -> "_ManagedProcessPool":
        if current_thread() is main_thread() and signal.getsignal(signal.SIGINT) is not None:
            self._previous_handlers[signal.SIGINT] = signal.getsignal(signal.SIGINT)
            signal.signal(signal.SIGINT, self._handle_sigint)
        if current_thread() is main_thread() and signal.getsignal(signal.SIGTERM) is not None:
            self._previous_handlers[signal.SIGTERM] = signal.getsignal(signal.SIGTERM)
            signal.signal(signal.SIGTERM, self._handle_sigterm)
        return self

    def submit(self, *args: Any, **kwargs: Any):
        return self._executor.submit(*args, **kwargs)

    def _handle_sigint(self, signum: int, frame: Any) -> None:
        raise KeyboardInterrupt

    def _handle_sigterm(self, signum: int, frame: Any) -> None:
        raise _PipelineShutdown("Pipeline received SIGTERM.")

    def _owned_processes(self) -> list[multiprocessing.Process]:
        processes = getattr(self._executor, "_processes", {})
        return list(processes.values())

    def _restore_signal_handlers(self) -> None:
        for signum, handler in self._previous_handlers.items():
            signal.signal(signum, handler)
        self._previous_handlers.clear()

    def _shutdown(self, graceful: bool) -> None:
        if self._shutting_down:
            return
        self._shutting_down = True
        owned_processes = self._owned_processes()
        if graceful:
            self._executor.shutdown(wait=True, cancel_futures=False)
            for process in owned_processes:
                process.join()
            return

        deadline = monotonic() + self._shutdown_timeout
        while any(process.is_alive() for process in owned_processes) and monotonic() < deadline:
            sleep(0.05)
        owned_processes.extend(
            process
            for process in self._owned_processes()
            if process not in owned_processes
        )
        live_processes = [process for process in owned_processes if process.is_alive()]
        for process in live_processes:
            process.terminate()
        deadline = monotonic() + self._shutdown_timeout
        while any(process.is_alive() for process in live_processes) and monotonic() < deadline:
            sleep(0.05)
        for process in live_processes:
            if process.is_alive():
                process.kill()
            process.join()
        self._executor.shutdown(wait=True, cancel_futures=not graceful)
        for process in owned_processes:
            if not process.is_alive():
                process.join()

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:
        try:
            self._shutdown(graceful=exc_type is None)
        finally:
            self._restore_signal_handlers()


class _PipelineShutdown(RuntimeError):
    """Raised by the SIGTERM handler so the pool context can reap workers."""


def _create_batch_output_directory(
    output_path: str | Path | None,
    config_path: str | Path,
) -> Path:
    cfg = load_config(config_path)
    output_cfg = cfg.get("output", {})
    output_parent = Path(
        output_path if output_path is not None else output_cfg.get("directory", "output")
    )
    output_parent.mkdir(parents=True, exist_ok=True)
    while True:
        run_name = f"{secrets.choice(_BATCH_RUN_WORDS)}-{secrets.randbelow(90) + 10}"
        output_directory = output_parent / run_name
        try:
            output_directory.mkdir()
        except FileExistsError:
            continue
        copy2(config_path, output_directory / "config.yaml")
        return output_directory


@contextmanager
def _run_directory_lock(output_parent: Path) -> Iterator[None]:
    output_parent.mkdir(parents=True, exist_ok=True)
    with (output_parent / ".echopype-fm-run.lock").open("w") as lock_file:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


def _target_output_directory(
    output_directory: Path,
    config_path: str | Path,
) -> Path:
    cfg = load_config(config_path)
    output_cfg = cfg.get("output", {})
    return output_directory / output_cfg.get("targets_directory", "single_targets")


def _output_parent(
    output_path: str | Path | None,
    config_path: str | Path,
) -> Path:
    cfg = load_config(config_path)
    output_cfg = cfg.get("output", {})
    return Path(
        output_path if output_path is not None else output_cfg.get("directory", "output")
    )


def _find_matching_run_directory(
    output_parent: Path,
    config_path: str | Path,
) -> Path | None:
    current_config = load_config(config_path, validate_platform=False)
    if not output_parent.exists():
        return None
    saved_configs = sorted(output_parent.rglob("config.yaml"), reverse=True)
    for saved_config in saved_configs:
        candidate = saved_config.parent
        try:
            if load_config(saved_config, validate_platform=False) == current_config:
                return candidate
        except (OSError, ValueError):
            continue
    return None


def _target_output_path(
    target_directory: Path,
    raw_path: Path,
) -> Path | None:
    """Find a completion marker in one specific run directory."""
    target_path = target_directory / f"{raw_path.stem}_single_targets.csv"
    return target_path if target_path.exists() else None


def _write_processing_log(
    log_path: Path,
    raw_path: Path,
    status: str,
    elapsed: float,
    error: Exception | None = None,
) -> None:
    timestamp = datetime.now().astimezone().isoformat(timespec="seconds")
    entry = f"{timestamp} | {status:<5} | {elapsed:.2f}s | {raw_path}"
    if error is not None:
        message = f"{type(error).__name__}: {error}".replace("\n", " ").replace("\r", " ")
        entry += f" | {message}"
    with log_path.open("a", encoding="utf-8") as log_file:
        log_file.write(entry + "\n")


def _run_pipeline_worker(
    raw_path: Path,
    navigation_db: str | Path,
    config_path: str | Path,
    platform: str | None,
    output_path: str | Path | None,
    output_directory: str | Path,
    collect_timings: bool = False,
) -> dict[str, Any]:
    timings: dict[str, float] = {}
    started = perf_counter()
    try:
        result = run_pipeline(
            raw_path=raw_path,
            navigation_db=navigation_db,
            config_path=config_path,
            platform=platform,
            output_path=output_path,
            output_directory=output_directory,
            timings=timings if collect_timings else None,
        )
        beam_group = result.get("beam_group")
        source_file = (
            beam_group.attrs.get("source_file", str(raw_path))
            if beam_group is not None
            else str(raw_path)
        )
        response = {
            "raw_path": raw_path,
            "source_file": source_file,
            "stages_completed": result["stages_completed"],
            "stages_pending": result.get("stages_pending", []),
            "run_name": result.get("run_name"),
            "output_directory": result.get("output_directory"),
        }
        if collect_timings:
            response["timings"] = timings
            response["total_seconds"] = perf_counter() - started
        return response
    finally:
        gc.collect()


def run_folder(
    raw_directory: str | Path,
    navigation_db: str | Path,
    config_path: str | Path,
    *,
    platform: str | None = None,
    pattern: str = "*.raw",
    continue_on_error: bool = False,
    output_path: str | Path | None = None,
    workers: int = 1,
    task_timeout: float | None = None,
    shutdown_timeout: float = _DEFAULT_SHUTDOWN_TIMEOUT,
    collect_timings: bool = False,
) -> list[dict[str, Any]]:
    """Run the pipeline for every unprocessed matching RAW file.

    A target CSV is used as the completion marker for a RAW file. Existing
    markers are skipped before the pipeline opens the RAW file. When
    ``workers`` is greater than one, independent RAW files are processed in
    separate processes.
    """
    if workers < 1:
        raise ValueError("workers must be at least 1.")
    if task_timeout is not None and task_timeout <= 0:
        raise ValueError("task_timeout must be greater than zero.")
    raw_paths = sorted(Path(raw_directory).glob(pattern))
    if not raw_paths:
        raise FileNotFoundError(
            f"No RAW files matching {pattern!r} were found in {raw_directory}."
        )
    results: list[dict[str, Any]] = []
    failures: list[tuple[Path, Exception]] = []
    skipped: list[Path] = []
    pending_paths: list[Path] = []
    raw_indices = {raw_path: index for index, raw_path in enumerate(raw_paths, start=1)}
    output_parent = _output_parent(output_path, config_path)
    with _run_directory_lock(output_parent):
        existing_run_directory = _find_matching_run_directory(output_parent, config_path)
        target_directory = (
            _target_output_directory(existing_run_directory, config_path)
            if existing_run_directory is not None
            else None
        )
        for raw_path in raw_paths:
            target_path = (
                _target_output_path(target_directory, raw_path)
                if target_directory is not None
                else None
            )
            if target_path is not None:
                skipped.append(raw_path)
                print(
                    f"[{raw_indices[raw_path]}/{len(raw_paths)}] "
                    f"SKIPPED {raw_path.name} (target output already exists)"
                )
                continue
            pending_paths.append(raw_path)

        if pending_paths:
            batch_output_directory = existing_run_directory or _create_batch_output_directory(
                output_path, config_path
            )
        else:
            batch_output_directory = existing_run_directory

    processing_log = (
        Path(batch_output_directory) / "processing.log"
        if batch_output_directory is not None
        else None
    )
    if processing_log is not None:
        processing_log.touch(exist_ok=True)

    def record_failure(raw_path: Path, exc: Exception, elapsed: float) -> None:
        if processing_log is not None:
            _write_processing_log(processing_log, raw_path, "ERROR", elapsed, exc)
        print(
            f"[{raw_indices[raw_path]}/{len(raw_paths)}] ERROR {raw_path.name} "
            f"({elapsed:.2f}s): {type(exc).__name__}: {exc}"
        )
        if not continue_on_error:
            raise exc
        failures.append((raw_path, exc))

    def record_success(raw_path: Path, result: dict[str, Any], elapsed: float) -> None:
        if processing_log is not None:
            _write_processing_log(processing_log, raw_path, "DONE", elapsed)
        print(
            f"[{raw_indices[raw_path]}/{len(raw_paths)}] DONE {raw_path.name} "
            f"({elapsed:.2f}s)"
        )
        results.append(result)

    if workers == 1:
        for raw_path in pending_paths:
            started = perf_counter()
            print(f"[{raw_indices[raw_path]}/{len(raw_paths)}] PROCESSING {raw_path.name}")
            try:
                result = _run_pipeline_worker(
                    raw_path,
                    navigation_db,
                    config_path,
                    platform,
                    output_path,
                    batch_output_directory,
                    collect_timings,
                )
            except Exception as exc:
                record_failure(raw_path, exc, perf_counter() - started)
            else:
                record_success(raw_path, result, perf_counter() - started)
    elif pending_paths:
        pool_workers = min(workers, len(pending_paths))
        with _ManagedProcessPool(pool_workers, shutdown_timeout) as executor:
            futures: dict[Any, tuple[Path, float, float]] = {}
            pending_iterator = iter(pending_paths)

            def submit_next() -> None:
                try:
                    raw_path = next(pending_iterator)
                except StopIteration:
                    return
                print(
                    f"[{raw_indices[raw_path]}/{len(raw_paths)}] PROCESSING {raw_path.name}"
                )
                future = executor.submit(
                    _run_pipeline_worker,
                    raw_path,
                    navigation_db,
                    config_path,
                    platform,
                    output_path,
                    batch_output_directory,
                    collect_timings,
                )
                futures[future] = (raw_path, monotonic(), perf_counter())

            for _ in range(pool_workers):
                submit_next()

            completed = {}
            while futures:
                wait_timeout = 0.5
                if task_timeout is not None:
                    now = monotonic()
                    wait_timeout = min(
                        wait_timeout,
                        max(
                            0.0,
                            task_timeout
                            - min(now - started for _, started, _ in futures.values()),
                        ),
                    )
                done, _ = wait(
                    futures,
                    timeout=wait_timeout,
                    return_when=FIRST_COMPLETED,
                )
                now = monotonic()
                if not done:
                    if task_timeout is not None:
                        timed_out = next(
                            (
                                (future, raw_path)
                                for future, (raw_path, started, _) in futures.items()
                                if now - started > task_timeout
                            ),
                            None,
                        )
                        if timed_out is not None:
                            future, raw_path = timed_out
                            error = TimeoutError(
                                f"Processing {raw_path} exceeded task_timeout={task_timeout}s."
                            )
                            record_failure(
                                raw_path,
                                error,
                                perf_counter() - futures[future][2],
                            )
                            raise error
                    continue
                for future in done:
                    raw_path, _, started = futures.pop(future)
                    try:
                        result = future.result()
                    except Exception as exc:
                        record_failure(raw_path, exc, perf_counter() - started)
                    else:
                        elapsed = perf_counter() - started
                        if processing_log is not None:
                            _write_processing_log(processing_log, raw_path, "DONE", elapsed)
                        print(
                            f"[{raw_indices[raw_path]}/{len(raw_paths)}] DONE {raw_path.name} "
                            f"({elapsed:.2f}s)"
                        )
                        completed[raw_path] = result
                    submit_next()
            results.extend(
                completed[raw_path] for raw_path in pending_paths if raw_path in completed
            )
    if failures:
        print(f"Completed {len(results)} file(s); failed {len(failures)} file(s).")
    if skipped:
        print(f"Skipped {len(skipped)} already processed file(s).")
    return results
