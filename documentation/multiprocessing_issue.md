# Fix multiprocessing worker lifecycle and memory leaks in echopype_fm_std

I need you to investigate and remediate a serious multiprocessing process-management problem in this project.

## Background and observed problem

The project runs on a remote Ubuntu 24.04.2 server (`sprattus`), with 128 CPU cores and approximately 503 GiB RAM.

The pipeline uses Python multiprocessing. I have discovered that repeated pipeline runs leave large numbers of Python worker processes running after the original terminal session or pipeline process has been stopped.

These processes are not cleaned up when I interrupt or terminate the pipeline from the terminal.

I identified the following characteristics:

- The processes use the project's virtual environment:
  `/home/jonas/Documents/vscode/echopype_fm_std/.venv/bin/python`
- Their command lines look like:
  `python -c from multiprocessing.spawn import spawn_main; spawn_main(...) --multiprocessing-fork`
- Their parent PID is 1, indicating that the original parent process has exited and the workers have been re-parented.
- Several groups of workers have been running for 7–31 days.
- Individual workers consume approximately 5–12 GiB RSS.
- There are many such processes, resulting in hundreds of GiB of memory being occupied.
- The problem appears to occur across repeated pipeline runs.

This suggests that multiprocessing workers are being orphaned, and possibly that each worker independently loads or retains substantial amounts of acoustic data in memory.

## Objectives

Please investigate the entire codebase and identify exactly where and how multiprocessing workers are created, managed, and terminated.

In particular, examine:

1. All uses of `multiprocessing`, `multiprocessing.Pool`, `ProcessPoolExecutor`, `concurrent.futures`, and any other parallel-processing mechanisms.
2. Whether pools and executors are reliably closed and joined.
3. What happens when a worker raises an exception.
4. What happens when the user presses Ctrl+C or sends SIGTERM to the main process.
5. Whether worker processes can survive after the main process exits.
6. Whether repeated pipeline runs create additional workers without cleaning up previous ones.
7. Whether multiprocessing workers load unnecessarily large copies of acoustic data into memory.

## Required remediation

Implement a robust process lifecycle with the following properties:

- Every worker must have a clearly defined lifecycle and owner.
- Workers must terminate when the associated pipeline task finishes, fails, or is interrupted.
- Use context managers (`with`) for pools and executors wherever appropriate.
- Ensure cleanup takes place in `finally` blocks where necessary.
- Handle KeyboardInterrupt and SIGTERM gracefully.
- On shutdown, first request graceful termination and wait for workers to finish.
- If workers fail to terminate within a reasonable timeout, implement a controlled escalation to termination/kill.
- Do not leave orphaned worker processes behind.
- Avoid accidentally terminating unrelated Python processes or other users' workloads.
- Ensure exceptions are propagated and reported rather than silently leaving workers running.

Also investigate memory efficiency:

- Avoid loading entire raw files or large intermediate arrays independently into every worker unless necessary.
- Prefer chunked processing and bounded memory usage.
- Avoid unnecessary copies of large NumPy/xarray/Dask objects between processes.
- Ensure worker counts are configurable and have sensible defaults.
- Consider whether the current number of workers is excessive relative to the available memory.

## Testing requirements

Please add tests that verify process cleanup in the following situations:

1. A pipeline run completes normally.
2. A worker raises an exception.
3. The main process receives KeyboardInterrupt.
4. The main process receives SIGTERM.
5. A processing task times out.
6. Multiple pipeline runs are executed sequentially.

The tests should verify that no worker processes belonging to the completed pipeline remain alive after shutdown.

Where practical, also test that memory consumption does not grow substantially across repeated runs.

Do not rely exclusively on mocking multiprocessing: include at least one integration test that starts real worker processes and verifies their termination.

## Implementation approach

First, map the current multiprocessing architecture and identify the root cause(s). Explain which parts of the code are responsible and why the current implementation allows workers to survive.

Then implement the remediation, update or add tests, and document the relevant configuration options.

Please preserve the existing scientific processing logic and output formats. Do not make unnecessary changes to the echopype processing pipeline itself.

## Expected outcome

After a pipeline run has completed, failed, or been interrupted, all processes created for that run should be terminated. Starting a new run should not accumulate workers from previous runs.

The pipeline should also have predictable and bounded memory consumption, especially when processing large EK80 raw files.