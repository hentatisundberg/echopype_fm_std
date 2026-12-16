# echopype_fm_std

A reproducible EK80 FM-mode processing pipeline built around [Echopype](https://github.com/echostack-org/echopype).

The full pipeline is:

1. read one EK80 `.raw` file;
2. align geographic position from a SQLite tracking database, filtered by `platform`;
3. calibrate the acoustic data to `Sv`;
4. segment seafloor and surface/turbidity boundaries with the configured YOLO
   semantic-segmentation model;
6. mask the water column to the surface-to-bottom envelope;
7. calculate distance/depth-binned NASC echo integration;
8. export the boundary summary and mask echograms;
9. prepare pulse-compressed FM split-beam data and, when enabled, detect
   single targets, calculate target strength, and export target rows to CSV.

Echo integration and single-target detection are controlled independently in
`config/default.yaml`. Integration is enabled by default; single-target
detection is also enabled by default in the supplied configuration.

The default configuration expects the semantic checkpoint at
`../../vscode/echogram_clustering/data/al/runs/round_05/weights/best.pt`,
relative to the working directory. Update `segmentation.model_path` if the
weights are elsewhere. Inference uses the same axes-free, physically scaled
Viridis `Sv` rendering as the `raw_clean` output (−90 to −30 dB by default),
then tiles the rendered image at 2048 pixels with 128-pixel overlap. This
keeps inference geometry consistent with the training rasters; predicted
classes are mapped back to each ping and range sample. The seafloor line is
the shallowest predicted seafloor pixel per ping; the surface line is the
deepest predicted surface-turbidity pixel. Pings without a surface detection
use `segmentation.fallback_surface_range_m` (1.25 m by default); missing
seafloor detections remain NaN. Tile size, overlap, image scale, channel,
inference size, and device can be adjusted in the same section.

The repository intentionally keeps project-specific code in `src/echopype_fm_std/` rather than modifying Echopype itself. Experimental FM single-target functionality from Echopype PR #1588 should be accessed through adapters in this repository, so the rest of the pipeline does not depend on an unstable upstream API.

## Environment

The pinned Echopype commit (`b26d049`) requires Python >=3.11 and <3.14.
Use Python 3.12 (recommended) or 3.13; Python 3.14 is not supported with this
dependency pin. To use Python 3.13, replace `python3.12` in the command below
with `python3.13`.

Create the environment:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
SETUPTOOLS_SCM_PRETEND_VERSION=0.11.1.dev0 \
  python -m pip install -e ".[dev]"
```

The version override is needed when pip builds the pinned Echopype Git
dependency, whose checkout does not provide a valid inferred version.

## First smoke test

```bash
source .venv/bin/activate
python -m echopype_fm_std --help
```

Inspect an EK80 RAW file before running processing:

```bash
echopype-fm inspect --raw /path/to/file.raw
```

### Manually annotate surface/turbidity lines

For a small reference set, annotate the turbidity boundary directly on the
calibrated echogram:

```bash
python scripts/annotate_surface.py \
  --folder /path/to/raw/files \
  --config config/default.yaml \
  --output-dir output/surface-annotations
```

Left-click to add or move vertices, right-click to remove the nearest vertex,
and save before changing files. Each saved annotation contains a CSV with one
row per ping (`surface_range_m` is NaN outside the clicked range) and a JSON
sidecar with the RAW path and vertices. This makes the CSV suitable as a
direct target for parameter optimization without requiring the GUI.

The loader for an optimization script is `load_surface_annotation`:

```python
from echopype_fm_std.annotation import load_surface_annotation

labels = load_surface_annotation("output/surface-annotations/example_surface.csv")
target_ranges = labels["surface_range_m"]
```

To visualize a saved annotation over the calibrated echogram:

```bash
python scripts/plot_surface_annotation.py \
  --raw /path/to/example.raw \
  --annotation output/surface-annotations/example_surface.csv \
  --config config/default.yaml \
  --output example_surface.png
```

Use `--show` for an interactive Matplotlib window instead of only saving the
image.

### Optimize surface/turbidity detection

Use the annotated RAW files to compare parameter combinations from the
existing classic detectors:

```bash
python scripts/optimize_surface.py \
  --folder data/raw_surface_turb \
  --annotation output/surface_annotations \
  --config config/default.yaml \
  --output-dir output/surface_optimization
```

The config data for this optimizer is in config/surface_optimization

The default search evaluates a focused grid for the `threshold` detector.
It scores each annotated ping in metres, with a default penalty of 10 for a
prediction that is too shallow (unsafe under-masking), 1 for a prediction that
is deeper (extra masking), and 100 for a missing prediction. Adjust these
weights with `--under-penalty`, `--over-penalty`, and `--missing-penalty`.
They can also be stored in the main configuration:

Command-line penalty values override configuration values. RAW files are paired
by filename stem (`<raw-stem>_surface.csv`); files without an exact matching
annotation are reported and skipped.
The built-in search ranges and maximum combination count are stored in
`surface_optimization.search` and `surface_optimization.max_combinations` in
the configuration file. Use `--grid custom.yaml` to override the search;
top-level entries are parameter lists, while `base_params` supplies fixed
detector parameters.

The optimization configuration explicitly defines the reduced, method-specific
detector parameters in `surface_optimization.base_params`. Search values
override those fixed values, but detector parameters are never inherited from
`config/default.yaml`; inactive, missing, or unknown parameters are rejected.
`search_mode: one_at_a_time` is recommended for staged experiments: it tests
the baseline and each configured parameter value separately. Use
`search_mode: cartesian` only after narrowing the parameter set.
`max_files` limits the validation set for quick experiments.

The optimizer currently exposes these active parameters:

- `threshold`: `threshold_db`, `range_bin_fraction`, `smooth_depth_size`,
  `smooth_ping_size`, `closing_height`, `median_window`,
  `top_exclude_rows`, `wave_threshold_layer_db`,
  `layer_strength_threshold_db`, `layer_min_ping_fraction`,
  `layer_min_thickness_bins`

Wave-logic compatibility parameters are intentionally excluded from this
optimization config because they are inactive for the explicit method above.
This prevents a parameter from appearing tunable when the detector branch
ignores it.

The threshold detector checks for a strong contiguous band starting at the
search top, ending before the bottom of the echogram, and present at the same
range bins across most pings. `layer_strength_threshold_db` defines strong
echoes, `layer_min_ping_fraction` defines how consistently they must occur
across the file, and `layer_min_thickness_bins` rejects thin features.
When such a layer is detected, `wave_threshold_layer_db` replaces the normal
threshold for boundary detection.

For wave detection, `wave_gap_bridge_pings` bridges short breaks in the same
wave across adjacent pings. For example, a value of `2` fills a one-ping
break; `0` disables this additional conservative masking.

The output directory contains `surface_optimization_results.csv` with every
case and combination, `best_parameters.json` with the best ranked results,
`best_predictions.csv` with annotated/calculated per-ping values, and PNG
overlays in `plots/`. Review both the weighted score and `under_fraction`
before selecting inference parameters; the lowest score is not a substitute
for visual inspection.

To regenerate plots from the saved best parameter combinations without
evaluating the full search again, use:

```bash
python scripts/optimize_surface.py \
  --folder data/raw_surface_turb \
  --annotation output/surface_annotations \
  --config config/surface_optimization.yaml \
  --output-dir output/surface_optimization
```

Plot-only mode recalculates only the saved top combinations and regenerates
their overlays using the calibrated `echo_range` coordinate.

The optimizer merges the supplied file with `config/default.yaml`, so a
search-only configuration does not need `navigation.platform`. Platform
validation remains required for full pipeline commands because those commands
use the tracking database.

## Configuration

Copy and edit `config/default.yaml`. The configuration controls the input
beam group and FM encoding, calibration, navigation interpolation, surface
and bottom detection, echo integration, single-target filtering, and output
directories. The `navigation.platform` value is required because the SQLite
database contains positions for multiple platforms; use the per-run
`--platform` option when a file belongs to another platform.

For complex EK80 data with multiple filter times, calibration automatically
uses Echopype's single-filter optimization only when all WBT/PC coefficients
and decimation values are identical across those times. If any value differs
or required metadata is missing, the pipeline uses all filter times.

Each successful pipeline invocation creates a unique random run directory
under `output.directory` (or the `--output-dir` value for `run-folder`). The
directory contains the copied input configuration as `config.yaml`, plus the
usual `images`, `masks`, `single_targets`, and `integration` outputs. Detected
surface and bottom values for every ping are written as separate CSV files in
`boundary_lines/` (`*_surface.csv` and `*_bottom.csv`). The directory names
can be customized with the corresponding `output` settings.

The supplied configuration uses:

- `bottom.method: blackwell`, with the configured preprocessing,
  postprocessing, and refinement settings;
- surface/turbidity detection from calibrated `Sv`;
- `echo_integration.enabled: true`, with 10 m depth bins and 0.1 nmi
  distance bins;
- `single_target.enabled: true`, with a default compensated target-strength
  range of `-60 dB` to `-10 dB`;
- `input.transducer_depth_m` to convert acoustic range to depth below the
  sea surface for integration and target products.

### YOLO instance-segmentation boundaries

The pipeline can replace both the bottom and surface/turbidity detectors with
a YOLO instance-segmentation model:

```yaml
segmentation:
  enabled: true
  model_path: models/echogram_segmentation.pt
  device: cpu
  conf: 0.25
  iou: 0.45
  retina_masks: true
  minimum_mask_pixels: 20
  rolling_ping_window: 1
  class_names:
    seafloor: seafloor
    surface_turbidity: surface_turbidity
    near_field: near_field
```

Install the optional inference dependency with:

```bash
python -m pip install -e ".[segmentation]"
```

The model must be trained on images corresponding to `raw_clean` exports from
this pipeline. For every RAW file, the pipeline first writes the unmasked
echogram to `output/images/raw_clean/<raw-stem>_raw_clean.png`, runs the model
on that exact image, and converts the returned masks to physical per-ping
range values:

- `seafloor` uses the shallowest/top edge of each seafloor mask;
- `surface_turbidity` uses the shallowest/top edge of each turbidity mask;
- `near_field` uses the deepest/bottom edge of the near-field mask;
- the final surface boundary is the deeper of the surface-turbidity and
  near-field boundaries;
- the bottom boundary is the selected seafloor edge.

Multiple model instances of one class are supported during inference:
seafloor and surface-turbidity instances use their shallowest per-ping edge,
while near-field instances use their deepest edge. `rolling_ping_window`
applies an optional median to each extracted boundary. The class names in
`class_names` must match the names or labels exposed by the trained model.

When `segmentation.enabled` is false, the existing threshold and Echopype
detectors remain in use and `model_path` is not required. The segmentation
switch replaces all bottom/surface detections for a run; it does not silently
fall back to the classic detectors when the model or one of its classes is
missing. A file with no valid detections for a class receives `NaN` boundary
values for the affected pings, preserving the existing downstream
missing-boundary behavior.

Wave instances are currently converted to a single per-ping surface boundary
by selecting the shallowest edge across instances. Merging separate wave
instances into one continuous straight line is a later enhancement and is not
performed by this stage.

For data with strong schools, the legacy fast Sailor detector from
[`echoedge2/lib/find_bottom.py`](https://github.com/hentatisundberg/echoedge2/blob/main/lib/find_bottom.py)
can be selected without changing the later masking or analysis stages:

```yaml
bottom:
  method: legacy
  params:
    window_size: 10
    hardness_thresh: -50.0
    offset: 2.0
```

The legacy detector is applied to calibrated `Sv`; its detected sample
indices are converted to `bottom_range`. A positive `offset` moves that line
shallower by the specified number of metres. The resulting line is then used
by the existing surface-to-bottom masks, integration, and single-target
workflow. The default `blackwell` method is unchanged.

Set `echo_integration.enabled: false` to skip integration, or
`single_target.enabled: false` to run the boundary, mask, and integration
products without target detection.

See which platform values are present in the database:

```bash
echopype-fm nav-platforms --navigation-db /path/to/positions.sqlite
```

Run one RAW file with its navigation database and platform:

```bash
echopype-fm run \
  --raw data/raw/SLUAquaSailor2020V1-Phase0-D20260423-T070050-0.raw \
  --navigation-db data/positions/sailbuoy_metadatabase.db \
  --platform SAILOR2 \
  --config config/default.yaml
```

Echo integration is enabled by default and writes
`output/integration/<raw-stem>_echo_integration.csv`. It uses Echopype's
`compute_NASC()` with fixed-depth bins below the sea surface and horizontal
distance bins. The depth and distance bin sizes can be changed with
`echo_integration.layer_size_m` and `echo_integration.distance_bin_nmi`
(default `0.1`). Each CSV row represents one distance/depth cell and includes
the cell NASC, variance, contributing ping count, sample count, binned ping
time and position, plus survey start/end time. Empty cells, including cells
below the detected bottom with no valid samples, are omitted from the CSV.

To inspect a local RAW file before processing it:

```bash
echopype-fm inspect \
  --raw data/raw/SLUAquaSailor2020V1-Phase0-D20260423-T070050-0.raw \
  --config config/default.yaml
```

## Benchmarking pipeline speed

Use the benchmark harness to measure wall-clock time for each production
stage across several RAW files. It calls `run_pipeline()` directly, so the
measurements include the same calibration, boundary, integration, target,
and export code used in normal inference:

```bash
python test/benchmark_pipeline.py \
  --raw-dir /path/to/raw \
  --navigation-db data/sailbuoy_metadatabase.db \
  --platform SAILOR2 \
  --config config/default.yaml \
  --limit 5 \
  --report pipeline_benchmark.json
```

The command prints stage averages and writes JSON and CSV reports. Add
`--repetitions 2` or more when storage/cache effects need to be separated,
and add `--profile` for a `cProfile` report. Benchmark output is written to
a temporary output directory unless `--output-dir` is supplied. The timing
collector is opt-in and does not alter normal pipeline results.

To compare the datagram structure of one normally processing RAW file with a
suspected slow file without running the processing pipeline:

```bash
python scripts/compare_raw_files.py /path/to/normal.raw /path/to/slow.raw \
  --json-out raw_comparison.json
```

The report compares datagram counts and sizes, per-channel RAW sample counts,
and FIL1 timestamps, coefficient lengths, decimation factors, and coefficient
signatures. It reads and validates datagram framing but does not calibrate or
rectangularize the acoustic data.

For a bottom-detector-only breakdown, including calibration, Blackwell input
preparation, preprocessing, Echopype detection, postprocessing, and
refinement, run:

```bash
python test/benchmark_bottom.py \
  --raw-dir data/raw \
  --config config/default.yaml \
  --limit 4 \
  --report bottom_benchmark.json
```

To compare the exact production detector with the optimized implementation
and verify the resulting bottom line:

```bash
python test/benchmark_bottom_optimized.py \
  --raw-dir data/raw \
  --config config/default.yaml \
  --limit 4 \
  --report bottom_optimized_comparison.json
```

The optimized detector retains the reference Blackwell smoothing boundary
behavior and does not decimate pings. It applies safe optimizations around
that detector, including vectorized connected-component selection and
range-local bottom extraction. On the four local RAW files, it produced
identical bottom arrays (maximum difference `0 m` at `1e-6 m` tolerance) and
reduced measured bottom-detector time from approximately `115.5 s` to
`71.2 s` (`1.62x` overall). Results depend on file size, shape, and cache
state; rerun the comparison after changing the detector or Echopype version.

Prioritize the stages that dominate the report. Safe candidates to
investigate are caching calibrated `Sv` and pulse-compressed intermediate
datasets between reruns, avoiding duplicate materialization between bottom,
integration, and target masks, and parallelizing independent RAW files at
the process level after measuring memory use. Every optimization should
compare boundary lines, integrated NASC cells, and target rows against an
unoptimized reference before adoption.

To process every RAW file in a folder, continue past files that fail while
printing a summary at the end. The runner reports each file's progress and
elapsed time in the console, and writes per-file completion times and errors
to `processing.log` in the batch output directory:

```bash

# Update the metadatabase with new GPS tracks first (see "Navigation database")
echopype-fm-meta import-tracks --db data/sailbuoy_metadatabase.db \
  --platform SAILOR1 SB1810A3.txt SB1810D3.txt

echopype-fm run-folder \
  --raw-dir ../../../../../mnt/BSP_NAS2/Acoustics/SLU_Sailor1/Raw_data/2026 \
  --navigation-db data/sailbuoy_metadatabase.db \
  --platform SAILOR1 \
  --config config/default.yaml \
  --output-dir ../../../../../mnt/BSP_NAS2_work/Acoustics_output_data/SLU_Sailor1/2026 \
  --continue-on-error
```


# First step parallellism 
# P2 means 2 workers 


# SPRATTUS
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /home/jonas/Documents/vscode/echopype_fm_std/.venv-py313/bin/echopype-fm run-folder   --raw-dir ../../../../../mnt/BSP_NAS2/Acoustics/SLU_Sailor1/Raw_data/2025   --navigation-db data/sailbuoy_metadatabase.db   --platform SAILOR1   --config config/default.yaml   --output-dir ../../../../../mnt/BSP_NAS2_work/Acoustics_output_data/SLU_Sailor1/2025   --workers 8   --continue-on-error

# LARUS 
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /home/jonas/Documents/echopype_fm_std/.venv/bin/echopype-fm run-folder   --raw-dir ../../../../../mnt/BSP_NAS2/Acoustics/SLU_Sailor1/Raw_data/2021   --navigation-db data/sailbuoy_metadatabase.db   --platform SAILOR1   --config config/default_larus.yaml   --output-dir ../../../../../mnt/BSP_NAS2_work/Acoustics_output_data/SLU_Sailor1/2021   --workers 4   --continue-on-error



Use `--workers N` to process up to `N` independent RAW files concurrently
using separate processes. Start with `--workers 2` or `--workers 4`, then
increase it only after checking peak memory and storage throughput. Each
worker opens and cleans up its own RAW file. Each batch is written to one
uniquely named directory such as `amber-47`, with output files grouped in the
configured image, mask, target, and integration subdirectories. The default is
one worker. When using multiple workers, limit
native numerical-library threads to avoid oversubscription:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  echopype-fm run-folder \
    --raw-dir /path/to/raw \
    --navigation-db data/sailbuoy_metadatabase.db \
    --platform SAILOR2 \
    --config config/default.yaml \
    --output-dir /path/to/output \
    --workers 2 \
    --continue-on-error
```

Workers are owned by the `run-folder` invocation and are recycled after each
RAW file so large Echopype/xarray allocations cannot accumulate in a long-lived
worker. Submission is bounded to the active worker count, and the worker count
is capped at the number of pending files. On Ctrl+C or SIGTERM, running tasks
are given `--shutdown-timeout` seconds to finish before their own workers are
terminated and, if necessary, killed. Use `--task-timeout SECONDS` to bound
individual RAW-file processing; the default is unlimited. For example:

```bash
echopype-fm run-folder ... --workers 2 --task-timeout 3600 --shutdown-timeout 60
```

The runner now keeps only a compact completion record for serial and parallel
batches. Echopype/xarray objects are not retained in the list of successful
files, and garbage collection runs after each RAW file. This prevents RSS and
swap-file state from growing with the number of completed files in serial mode.

The folder runner keeps only a compact completion summary for each file; the
large in-memory Echopype and xarray datasets are released after that file
finishes. This is important for long serial batches as well as parallel runs.
When diagnosing memory use on Linux, monitor the process resident memory and
`MemAvailable`, not only the `free` column in `top`: Linux may use otherwise
free RAM for filesystem cache without indicating a pipeline leak.

Use `--pattern '*.raw'` to select a different filename pattern. By default
the command stops on the first failure; add `--continue-on-error` to process
the remaining files and print failures at the end. Use `--output-dir PATH` to
override `output.directory` from the configuration for this batch run.
Before processing, `run-folder` checks the configured target output directory
(`output/single_targets` by default) inside a previous run directory whose
saved `config.yaml` matches the current configuration. It skips RAW files whose
target output already exists there, making it safe to resume an interrupted
batch run. If no matching configuration is found, a new run directory is
created and all RAW files are processed, allowing the same data to be rerun
with different parameters.
Navigation for each
database/platform pair is cached in memory for the duration of the process,
while each RAW file is still time-windowed and interpolated independently.

For a quick random-file smoke test, choose any `.raw` file in `data/raw/`,
use `echopype-fm inspect` first, and confirm that its ping-time range overlaps
the selected platform's navigation records. The full run requires that
overlap, a valid surface detection, and a valid bottom detection.

Single-target detection uses the same surface/seafloor exclusion mask as
integration. It writes
`output/single_targets/<raw-stem>_single_targets.csv`. The default compensated
target-strength cutoff is `-60 dB`; override
`single_target.params.TS_comp_min` in the YAML configuration or set
`single_target.enabled: false` when testing only integration. Target rows
include ping-specific position and repeated survey start/end metadata when
the target export is produced.

Each run also writes
`output/masks/<raw-stem>_mask_summary.csv`, containing one row with maximum,
mean, and variance of the surface-turbidity and bottom depths, plus survey
start/end time and position. It writes
`output/images/masked_with_axes/<raw-stem>_mask_echogram.png`: a calibrated `Sv`
echogram with the surface and bottom lines and a semi-transparent grey
overlay showing samples excluded by the mask. Detected targets are plotted as
white crosses. A separate `output/images/masked_clean/<raw-stem>_mask_clean.png` contains
only the raster image and mask overlay, without axes, titles, legends, or
colorbars. Its pixel scale is based on elapsed time and physical depth, so
longer surveys produce wider images rather than horizontally stretching the
same fixed-size image.

CSV products are separated into `output/masks`, `output/single_targets`, and
`output/integration`. These directory names can be changed under `output` in
the YAML configuration.

For the default output settings, a successful run produces:

```text
output/
├── images/
│   ├── masked_with_axes/
│   │   └── <raw-stem>_mask_echogram.png
│   ├── masked_clean/
│   │   └── <raw-stem>_mask_clean.png
│   └── raw_clean/
│       └── <raw-stem>_raw_clean.png
├── masks/
│   └── <raw-stem>_mask_summary.csv
├── single_targets/
│   └── <raw-stem>_single_targets.csv
└── integration/
    └── <raw-stem>_echo_integration.csv
```

The single-target CSV is produced only when single-target detection is
enabled. The integration CSV is produced only when echo integration is
enabled.

The surface detector can be tested against all local RAW files and produces
echogram overlays without replacing the retained `EchoData` object:

```bash
python scripts/test_surface.py --output-dir output/surface-rolling-all
```

Pass `--raw FILE` more than once to select a subset. The script computes
calibrated `Sv`, detects the boundary, and closes only temporary Echopype swap
files; the surface result remains a separate xarray object that can be used
alongside `EchoData` by downstream stages. With the default configuration it
runs the semantic model; configs using `method: threshold` retain the original
`find_waves.py` detector and its wave thresholds, range coarsening, and
ping-rolling behavior. The output directory contains one `*_surface.png`
overlay per input RAW file.

When `use_original_wave_logic` is enabled (the default), tune the surface
threshold, wave run length, beam dead zone, range coarsening, rolling window,
and vertical gap-bridging settings in the interactive inspector. The detector
retains a separate internal layer fallback threshold, but it is not exposed as
a duplicate GUI control.

The FM calibration, pulse-compressed split-beam angle calculation, target
detector, target TS calculation, and CSV writers are implemented through
project adapters around the pinned Echopype APIs. The experimental
single-target detector remains isolated behind those adapters so the rest of
the pipeline does not depend directly on unstable upstream interfaces.

### Bottom conditioning

Blackwell conditioning can be enabled under `bottom.params` after comparing
it with the direct detector result. Preprocessing affects only the `Sv`
variable passed to Blackwell; split-beam angles remain unchanged. Available
preprocessing methods are `none`, `max`, `median`, `median_max`, and
`fill_dropouts`.
`max` and `median` use `window`, while `fill_dropouts` linearly fills only
internal gaps up to `max_gap` pings.
`median_max` applies a centered median with `median_window` first, then a
centered maximum with `max_window`; this is intended to suppress isolated
pelagic peaks before bridging short dropouts.

Postprocessing methods are `none`, `max`, `median`, `median_interpolate`, and
`max_interpolate`.
`max` applies a centered rolling minimum to the detected range, despite the
legacy method name: range increases downward, so this selects the shallowest
local detection and is conservative when masking below the bottom. `median`
applies a centered rolling median, while `median_interpolate` replaces isolated
deviations larger than `max_deviation_m` using
the local median and linearly fills only internal gaps up to `max_gap`.
`max_interpolate` combines this conservative rolling-minimum behavior with the bounded
internal-gap interpolation of `median_interpolate`.
Long gaps remain missing. For example:

```yaml
bottom:
  params:
    preprocessing:
      method: median_max
      median_window: 3
      max_window: 3
    postprocessing:
      method: median_interpolate
      window: 5
      max_deviation_m: 8
      max_gap: 3
      edge_fill: linear
      max_edge_gap: 0
    refinement:
      enabled: true
      window_m: 2.0
      threshold_db: -35.0
```

`edge_fill: linear` extrapolates only missing pings before the first or after
the last valid bottom detection. `nearest` carries the closest valid value
instead. `max_edge_gap: 0` allows the edge fill to cover any edge gap; set a
positive value to limit it. Internal gaps are never filled by this option.
When enabled, the final refinement searches the original `Sv` data within
`window_m` of the tracked line and chooses the shallowest sample at or above
`threshold_db`, but only at or above the tracked range. It can therefore move
the line upward to the top of the bottom echo, never downward onto a deeper
string echo.

The configured conditioning is applied by the pipeline after calibration and
before the bottom result is returned. The interactive inspector remains
available for future tuning and comparison against representative RAW files.

### Interactive bottom inspection

For human-in-the-loop tuning, use the Matplotlib inspector:

```bash
python scripts/inspect_bottom_interactive.py \
  --raw data/raw/SLUAquaSailor2020V1-Phase0-D20260503-T061158-1.raw
```

The inspector loads `config/default.yaml` and uses the same preprocessing,
Blackwell, postprocessing, and refinement stages as the pipeline. Its native
fields and method selectors control the Blackwell Sv/angle
thresholds, search range, preprocessing method/window/gap, and postprocessing
method/window/deviation/gap. Click `Apply` to run all three displayed stages:
the raw Blackwell result, Blackwell on the preprocessed `Sv`, and the final
postprocessed line. The echogram remains the original calibrated `Sv`, so
conditioning effects can be compared against the unmodified signal. File
loading and detector calculations run in the background so the window remains
interactive; the status line reports final-line coverage.
`Previous` and `Next` navigate through files passed with repeated `--raw`
arguments. A navigation request made while a file is loading is queued, and
only the latest detector calculation is retained. The preview mesh is bounded
in both dimensions for responsive rendering; detection still runs on the full
dataset. A newly loaded echogram is displayed before bottom detection
finishes, so navigation does not wait for the overlay calculation. `Save YAML`
writes the current parameters to the output directory without modifying the
main configuration. The y-axis is the physical echo range in metres.

### Interactive surface/turbidity inspection

For human-in-the-loop tuning of the surface/turbidity detector, use:

```bash
python scripts/inspect_surface_interactive.py \
  --raw data/raw/SLUAquaSailor2020V1-Phase0-D20260503-T061158-1.raw
```

To inspect every RAW file in a folder, use `--folder` instead:

```bash
python scripts/inspect_surface_interactive.py \
  --folder data/raw
```

To prepare values for the staged optimizer, use the optimization config:

```bash
python scripts/inspect_surface_interactive.py \
  --folder data/raw_surface_turb \
  --config config/surface_optimization.yaml \
  --output-dir output/surface-interactive
```

The inspector uses the `threshold` method. `Save YAML` writes its explicit
`base_params` in a search-compatible format.

The inspector loads the configured calibration and displays the calibrated
`Sv` echogram with the detected surface/turbidity boundary overlaid. Its
controls come from `surface_optimization.base_params` in the supplied config.
`Apply`
recalculates the boundary in the background; `Previous` and `Next` navigate
files passed with repeated `--raw` or `--folder` arguments, and `Save YAML`
writes the current `surface` parameters to the output directory as a
`*_surface_params.yaml` file without changing the main configuration. Use
`--channel` with a channel label or zero-based channel index when the RAW file
contains multiple channels. The Matplotlib toolbar below the echogram provides
Home, Back, Forward, Pan, Zoom, and Save controls; the current view is
preserved when the detector is recalculated.

## Experimental Echopype branch

PR #1588 is still a draft. It contains prototype FM calibration/spectrum functionality and the single-target detection implementation, but the upstream public dispatcher/API is still evolving. Do not make the whole project depend on an unpinned moving branch.

For development involving the PR, install the branch explicitly in a clean environment and record the exact commit that was validated. For example:

```bash
python -m pip uninstall -y echopype
python -m pip install \
  "echopype @ git+https://github.com/LOCEANlloydizard/echopype.git@single_target_detection"
python -m pip freeze > requirements.lock.txt
```

Commit `requirements.lock.txt` once the exact environment has been validated; it is intentionally not ignored by Git. Later, when the relevant functionality is released by Echopype, switch the dependency back to a released version in `pyproject.toml`.

## Navigation database

The navigation database (the "metadatabase", e.g.
`data/positions/sailbuoy_metadatabase.db`) holds the GPS track and survey IDs
of every platform. It is maintained with `echopype-fm-meta`
(`src/echopype_fm_std/metadatabase.py`, moved here from
`echoedge2/metadatabase/import_tracks.py`):

```bash
# Add GPS track files (time, lat, long; tab- or comma-separated) for one platform.
echopype-fm-meta import-tracks --db data/positions/sailbuoy_metadatabase.db \
    --platform SAILOR1 SB1810A3.txt SB1810D3.txt
#   --survey-gap-days 3          gap that starts a new survey
#   --interpolation-seconds 60   0 keeps measured points only
#   --max-interpolation-hours 2  never interpolate across longer gaps

echopype-fm-meta surveys --db data/positions/sailbuoy_metadatabase.db [--platform SAILOR1]
```

Imports are incremental: points already stored are skipped, and points that
follow the platform's latest stored point within the survey gap continue its
survey. Survey IDs are `<PLATFORM>_<YEAR>_<NNN>`. Import all overlapping files
of a period (e.g. both the A and D logger files) in **one** call: new points
that are older than the platform's latest stored point start a new survey.
Every line of the Sailbuoy files is also stored with **all** its columns:
autopilot files (`SB…A…`, e.g. `SB1810A3.txt`) in `autopilot_log`, datalogger
files (`SB…D…`, e.g. `SB2530D-2.txt`) in `datalogger_log`. Each logger keeps one
table over time: a column that first appears in a newer file is added to the
table, and columns a file does not have stay NULL. Rows are keyed by `platform`
and `timestamp_utc` (same format as `track_points`) and carry `survey_id` and
`source_file`; lines without a GPS fix are kept, with NULL position. For files
not named `SB…A…`/`SB…D…`, pass `--log-type A` or `--log-type D` (or
`--log-type none` to store positions only).

```sql
-- Datalogger sensors of one survey
SELECT timestamp_utc, CTTemp, CTCond, ECO3_CHL FROM datalogger_log
WHERE survey_id = 'SAILOR1_2026_003' ORDER BY timestamp_utc;
```

The `track_files` table lists every imported track file (path, size, SHA-256,
time span, number of points and of new points, surveys, logger type and
logger lines added, import time); list it
with `echopype-fm-meta files --db … [--platform …]`. In a metadatabase built
before this table existed, it is filled from `track_points.source_file` the
first time the database is opened (path and checksum then stay empty until the
file is imported again). The `survey_summary` view gives one row per survey.

To rebuild the metadatabase from scratch, start from a new file and import
all track files of a platform in one call per platform. The survey numbering
is then deterministic and independent of import order:

```bash
echopype-fm-meta import-tracks --db data/positions/sailbuoy_metadatabase_new.db \
    --platform SAILOR1 tracks/SAILOR1/*.txt
echopype-fm-meta import-tracks --db data/positions/sailbuoy_metadatabase_new.db \
    --platform SAILOR2 tracks/SAILOR2/*.txt
# ... then replace the old file and relink the acoustic database:
echopype-fm-db link-surveys --db acoustics.db \
    --metadatabase data/positions/sailbuoy_metadatabase.db --all
```

Expected schema:

```sql
CREATE TABLE track_points (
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
```

The reader:

- selects only the configured platform;
- accepts a per-run platform override for files from another platform;
- parses `timestamp_utc` as UTC;
- sorts by time;
- removes duplicate timestamps defensively;
- interpolates latitude/longitude onto acoustic ping times;
- does not extrapolate outside the available navigation interval;
- reports the fraction of acoustic pings with valid navigation.

The pipeline attaches the aligned coordinates to `EchoData["Platform"]` using
Echopype's `update_platform()` API. The aligned navigation dataset is also
retained as a project-level diagnostic view and is used for integration and
target-level position export.

## Post-processed acoustic database

`echopype-fm-db` (`src/echopype_fm_std/acoustic_db.py`) collects the per-RAW-file
CSV outputs of all runs into one SQLite database for downstream analysis. It
only needs pandas and PyYAML, so it can run on any analysis machine. Full
schema, column mapping and example queries:
[`documentation/acoustic_database_reference.md`](documentation/acoustic_database_reference.md).

```bash
# Add a platform's outputs (one run directory or any folder containing run
# directories) and link the RAW files to metadatabase surveys. The
# metadatabase path is remembered, so later ingests can leave it out.
echopype-fm-db ingest --db acoustics.db --platform SAILOR2 \
    --metadatabase data/positions/sailbuoy_metadatabase.db \
    /mnt/BSP_NAS2_work/Acoustics_output_data/SLU_Sailor2/2026

echopype-fm-db runs --db acoustics.db            # runs, file counts, unlinked files
echopype-fm-db duplicates --db acoustics.db      # RAW files in >1 active run
echopype-fm-db set-run-status --db acoustics.db --run-id 3 --status superseded \
    --note "reprocessed with new bottom model"
echopype-fm-db link-surveys --db acoustics.db \
    --metadatabase data/positions/sailbuoy_metadatabase.db --all
echopype-fm-db set-survey --db acoustics.db --survey-id SAILOR2_2026_007 FILE.raw
```

Ingestion is incremental: rerun the same command after new missions and only
RAW files that are not yet stored for that run are added (`--replace` reloads
them). Each RAW file is written in its own transaction, so an interrupted ingest
can be rerun. A RAW file counts as finished when its `*_single_targets.csv`
exists (the same completion marker `run-folder` uses), or its mask summary when
target detection is disabled; files that failed mid-way are left out but their
`ERROR` lines are kept in `processing_log`. `--platform` is required because
the RAW file names do not reliably identify the platform.

Tables (repeated per-row values are stored once):

| Table | One row per | Source |
| --- | --- | --- |
| `platforms` | platform code (as in the metadatabase) | `--platform` |
| `surveys` | survey window (first/last track point) | metadatabase `track_points` |
| `processing_runs` | run directory + config hash; key settings as columns, full `config_yaml`; `status` | `config.yaml` |
| `run_parameters` | run × flattened config key (`bottom.params.r0`) | `config.yaml` |
| `processing_log` | log line, including failures | `processing.log` |
| `raw_files` | RAW file × run: platform, `survey_id`, start/end time and position, mask summary, row counts, which CSVs existed | all CSVs |
| `channels` | transducer channel + nominal frequency | target CSV |
| `pings` | ping: `surface_range_m`, `bottom_range_m` | `boundary_lines/` |
| `single_targets` | target (unknown new CSV columns go to `extra_json`) | `single_targets/` |
| `echo_integration` | distance × depth cell | `integration/` |

Analyse through the views, which join platform, survey, run and channel and
include only runs with `status = 'active'`, so a reprocessed run marked
`superseded` is not double counted: `v_raw_files`, `v_pings` (adds
`surface_depth_m`/`bottom_depth_m` using the run's transducer depth),
`v_single_targets` (adds `target_depth_m`), `v_echo_integration` and
`v_survey_summary`. Times are UTC text, `YYYY-MM-DD HH:MM:SS.ffffff`.

`survey_id` is the metadatabase's `track_points.survey_id`: a file is given the
survey of the same platform whose time window overlaps it most
(`survey_link_method = 'overlap'`), otherwise the nearest one within
`--survey-tolerance-hours` (`'nearest'`), or a manual value (`'manual'`). To
join track data directly:

```python
import sqlite3, pandas as pd

con = sqlite3.connect("acoustics.db")
con.execute("ATTACH 'data/positions/sailbuoy_metadatabase.db' AS meta")
targets = pd.read_sql_query(
    "SELECT * FROM v_single_targets WHERE platform = 'SAILOR2' AND survey_id = ?",
    con, params=["SAILOR2_2026_007"],
)
```

## Development principle

The stable internal interfaces should be:

```text
RAW -> EchoData -> navigation/calibrated xarray datasets
     -> boundaries and masks
     -> NASC integration and/or target dataset
     -> CSV and image products
```

The NASC dataset, boundary products, and target dataset are the scientific
outputs. CSV and PNG files are export and diagnostic formats.
