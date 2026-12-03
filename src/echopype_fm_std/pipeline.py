from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from shutil import copy2
from time import perf_counter
from typing import Any, Iterator, MutableMapping
from uuid import uuid4

import echopype as ep

from .bottom import blackwell_optimized, detect_bottom, legacy_bottom
from .calibration import filter_time_calibration_kwargs
from .config import calibration_kwargs, load_config
from .image_segmentation import detect_segmentation_boundaries
from .integration import export_integration_csv, integrate_echoes
from .io import get_beam_group, open_raw
from .masks import (
    export_boundary_line,
    export_boundary_summary,
    export_mask_echogram,
    summarize_boundaries,
)
from .navigation import add_navigation_to_echodata, align_navigation, read_navigation
from .segmentation import detect_semantic_boundaries
from .single_target import detect_fm_targets, mask_target_dataset, prepare_fm_sp
from .surface import detect_surface
from .targets import export_targets_csv, filter_targets_by_ts


@contextmanager
def _timed_stage(
    name: str,
    timings: MutableMapping[str, float] | None,
) -> Iterator[None]:
    started = perf_counter()
    try:
        yield
    finally:
        if timings is not None:
            timings[name] = timings.get(name, 0.0) + perf_counter() - started


def run_pipeline(
    raw_path: str | Path,
    navigation_db: str | Path,
    config_path: str | Path,
    platform: str | None = None,
    output_path: str | Path | None = None,
    output_directory: str | Path | None = None,
    timings: MutableMapping[str, float] | None = None,
) -> dict[str, Any]:
    """Run input, navigation, calibration, boundaries, and echo integration.

    If ``timings`` is supplied, it is populated with wall-clock seconds for
    each major stage. Timing is opt-in so normal pipeline runs have no
    additional result fields or output files.
    """
    with _timed_stage("load_config", timings):
        cfg = load_config(config_path)
    raw_path = Path(raw_path)
    config_path = Path(config_path)

    with _timed_stage("read_raw", timings):
        ed = open_raw(raw_path, cfg)
    try:
        beam_group_name = cfg.get("input", {}).get("beam_group", "Beam_group1")
        with _timed_stage("prepare_input", timings):
            bg = get_beam_group(ed, beam_group_name)
            ping_time = bg["ping_time"]

        nav_cfg = cfg["navigation"]
        selected_platform = platform or nav_cfg["platform"]
        with _timed_stage("navigation", timings):
            with _timed_stage("navigation_db_load", timings):
                nav = read_navigation(
                    navigation_db,
                    platform=selected_platform,
                    start_time=ping_time.values[0],
                    end_time=ping_time.values[-1],
                )
            with _timed_stage("navigation_alignment", timings):
                nav_aligned = align_navigation(
                    nav,
                    ping_time,
                    max_gap_seconds=nav_cfg.get("max_gap_seconds"),
                )
                add_navigation_to_echodata(ed, nav_aligned)

        result: dict[str, Any] = {
            "echo_data": ed,
            "beam_group": bg,
            "navigation": nav_aligned,
            "platform": selected_platform,
            "stages_completed": ["read_raw", "align_navigation"],
        }

        input_cfg = cfg["input"]
        with _timed_stage("calibration", timings):
            sv = ep.calibrate.compute_Sv(
                ed,
                waveform_mode=input_cfg["waveform_mode"],
                encode_mode=input_cfg["encoding_mode"],
                **calibration_kwargs(cfg),
                **filter_time_calibration_kwargs(
                    ed["Vendor_specific"],
                    sonar_model=ed.sonar_model,
                    encode_mode=input_cfg["encoding_mode"],
                ),
            )
        bottom_cfg = cfg["bottom"]
        bottom_method = bottom_cfg.get("method", "blackwell")
        surface_cfg = cfg["surface"]
        surface_method = surface_cfg.get("method", "threshold")
        bottom_dataset = sv
        if bottom_method == "blackwell":
            with _timed_stage("bottom_input_preparation", timings):
                bottom_dataset = ep.consolidate.add_splitbeam_angle(
                    sv,
                    ed,
                    waveform_mode=input_cfg["waveform_mode"],
                    encode_mode=input_cfg["encoding_mode"],
                    pulse_compression=True,
                    to_disk=False,
                )
        result["sv"] = sv
        semantic_boundaries = None
        if "semantic" in {bottom_method, surface_method}:
            with _timed_stage("semantic_inference", timings):
                segmentation_cfg = cfg["segmentation"]
                semantic_boundaries = detect_semantic_boundaries(
                    sv,
                    model_path=segmentation_cfg["model_path"],
                    fallback_surface_range_m=float(
                        segmentation_cfg.get("fallback_surface_range_m", 1.25)
                    ),
                    imgsz=int(segmentation_cfg.get("imgsz", 1024)),
                    tile_width=int(segmentation_cfg.get("tile_width", 2048)),
                    tile_overlap=int(segmentation_cfg.get("tile_overlap", 128)),
                    channel=segmentation_cfg.get("channel", 0),
                    device=segmentation_cfg.get("device"),
                    image_min_db=float(segmentation_cfg.get("image_min_db", -90.0)),
                    image_max_db=float(segmentation_cfg.get("image_max_db", -30.0)),
                )
        with _timed_stage("bottom_detection", timings):
            if bottom_method == "semantic":
                if semantic_boundaries is None:
                    raise RuntimeError("Semantic bottom detection did not produce boundaries.")
                result["bottom"] = semantic_boundaries[0]
            elif bottom_method == "blackwell":
                result["bottom"] = blackwell_optimized(
                    bottom_dataset,
                    params=bottom_cfg.get("params", {}),
                    timings=timings,
                )
            elif bottom_method in {"legacy", "echoedge"}:
                result["bottom"] = legacy_bottom(
                    sv,
                    params=bottom_cfg.get("params", {}),
                )
            else:
                result["bottom"] = detect_bottom(
                    bottom_dataset,
                    method=bottom_method,
                    params=bottom_cfg.get("params", {}),
                    timings=timings,
                )
        result["stages_completed"].append("bottom_detection")
        with _timed_stage("surface_detection", timings):
            if surface_method == "semantic":
                if semantic_boundaries is None:
                    raise RuntimeError("Semantic surface detection did not produce boundaries.")
                result["surface"] = semantic_boundaries[1]
            else:
                result["surface"] = detect_surface(
                    sv,
                    method=surface_method,
                    params=surface_cfg,
                )
        result["stages_completed"].append("surface_detection")
        integration_cfg = cfg.get("echo_integration", {})
        output_cfg = cfg.get("output", {})
        with _timed_stage("output_directory_setup", timings):
            if output_directory is not None:
                output_root = Path(output_directory)
                run_name = output_root.name
            else:
                output_parent = Path(
                    output_path if output_path is not None else output_cfg.get("directory", "output")
                )
                run_name = f"run_{uuid4().hex}"
                output_root = output_parent / run_name
            output_root.mkdir(parents=True, exist_ok=output_directory is not None)
            copy2(config_path, output_root / "config.yaml")
            result["run_name"] = run_name
            result["output_directory"] = output_root
            images_dir = output_root / output_cfg.get("images_directory", "images")
            masked_images_dir = images_dir / output_cfg.get(
                "masked_images_subdirectory", "masked_with_axes"
            )
            clean_images_dir = images_dir / output_cfg.get(
                "clean_images_subdirectory", "masked_clean"
            )
            raw_images_dir = images_dir / output_cfg.get(
                "raw_images_subdirectory", "raw_clean"
            )
            masks_dir = output_root / output_cfg.get("masks_directory", "masks")
            targets_dir = output_root / output_cfg.get("targets_directory", "single_targets")
            integration_dir = output_root / output_cfg.get(
                "integration_directory", "integration"
            )
            boundary_lines_dir = output_root / output_cfg.get(
                "boundary_lines_directory", "boundary_lines"
            )
            for directory in (
                masked_images_dir,
                clean_images_dir,
                raw_images_dir,
                masks_dir,
                targets_dir,
                integration_dir,
                boundary_lines_dir,
            ):
                directory.mkdir(parents=True, exist_ok=True)
        surface_line_path = boundary_lines_dir / f"{raw_path.stem}_surface.csv"
        bottom_line_path = boundary_lines_dir / f"{raw_path.stem}_bottom.csv"
        with _timed_stage("boundary_line_export", timings):
            export_boundary_line(
                result["surface"],
                surface_line_path,
                value_name="surface_range_m",
            )
            export_boundary_line(
                result["bottom"],
                bottom_line_path,
                value_name="bottom_range_m",
            )
        result["surface_line_csv"] = surface_line_path
        result["bottom_line_csv"] = bottom_line_path
        if integration_cfg.get("enabled", True):
            with _timed_stage("echo_integration", timings):
                integration = integrate_echoes(
                    sv,
                    result["surface"],
                    result["bottom"],
                    layer_size_m=float(integration_cfg.get("layer_size_m", 10.0)),
                    distance_bin_nmi=float(
                        integration_cfg.get("distance_bin_nmi", 0.1)
                    ),
                    transducer_depth_m=(
                        input_cfg.get("transducer_depth_m")
                        if integration_cfg.get("relative_to_surface", True)
                        else None
                    ),
                    navigation=nav_aligned,
                )
                result["echo_integration"] = integration
                integration_path = integration_dir / f"{raw_path.stem}_echo_integration.csv"
                with _timed_stage("integration_csv_export", timings):
                    export_integration_csv(integration, integration_path)
                result["echo_integration_csv"] = integration_path
                result["stages_completed"].append("echo_integration")
        with _timed_stage("mask_summary", timings):
            mask_summary = summarize_boundaries(
                result["surface"],
                result["bottom"],
                nav_aligned,
                transducer_depth_m=input_cfg.get("transducer_depth_m"),
            )
            mask_path = masks_dir / f"{raw_path.stem}_mask_summary.csv"
            with _timed_stage("mask_summary_export", timings):
                export_boundary_summary(mask_summary, mask_path)
        result["mask_summary"] = mask_summary
        result["mask_summary_csv"] = mask_path
        result["stages_completed"].append("mask_summary")
        target_cfg = cfg.get("single_target", {})
        if target_cfg.get("enabled", False):
            with _timed_stage("single_target_detection", timings):
                with _timed_stage("single_target_prepare", timings):
                    sp_angle = prepare_fm_sp(ed, bg, input_cfg)
                    sp_for_detection = mask_target_dataset(
                        sp_angle.isel(channel=0).load(),
                        result["surface"],
                        result["bottom"],
                    )
                with _timed_stage("single_target_detection_algorithm", timings):
                    target_params = dict(target_cfg.get("params", {}))
                    ts_min = float(target_params.pop("TS_comp_min", -60.0))
                    ts_max = target_params.pop("TS_comp_max", None)
                    targets = detect_fm_targets(sp_for_detection, target_params)
                with _timed_stage("single_target_ts_calibration", timings):
                    targets_ts = ep.calibrate.compute_TS(
                        sp_angle.load(),
                        point_locations=targets,
                    )
                with _timed_stage("single_target_filter", timings):
                    filtered_targets = filter_targets_by_ts(
                        targets_ts,
                        ts_comp_min=ts_min,
                        ts_comp_max=ts_max,
                    )
                target_path = targets_dir / f"{raw_path.stem}_single_targets.csv"
                nav_values = nav_aligned
                survey_metadata = {
                    "survey_start_time": nav_values["ping_time"].values[0],
                    "survey_end_time": nav_values["ping_time"].values[-1],
                    "survey_start_latitude": float(nav_values["latitude"].isel(ping_time=0)),
                    "survey_start_longitude": float(nav_values["longitude"].isel(ping_time=0)),
                    "survey_end_latitude": float(nav_values["latitude"].isel(ping_time=-1)),
                    "survey_end_longitude": float(nav_values["longitude"].isel(ping_time=-1)),
                    "single_target_TS_comp_min_dB": ts_min,
                }
                with _timed_stage("single_target_csv_export", timings):
                    export_targets_csv(
                        filtered_targets,
                        target_path,
                        include_metadata_columns=cfg.get("output", {}).get(
                            "include_metadata_columns", False
                        ),
                        ts_comp_min=ts_min,
                        ts_comp_max=ts_max,
                        navigation=nav_values,
                        survey_metadata=survey_metadata,
                    )
                result["single_target_dataset"] = targets_ts
                result["single_target_filtered_dataset"] = filtered_targets
                result["single_target_csv"] = target_path
                result["single_target_count"] = filtered_targets.sizes.get("single_target", 0)
                result["stages_completed"].append("single_target_detection")
        mask_image_path = masked_images_dir / f"{raw_path.stem}_mask_echogram.png"
        clean_image_path = clean_images_dir / f"{raw_path.stem}_mask_clean.png"
        raw_clean_image_path = raw_images_dir / f"{raw_path.stem}_raw_clean.png"
        with _timed_stage("mask_images", timings):
            export_mask_echogram(
                sv,
                result["surface"],
                result["bottom"],
                mask_image_path,
                targets=(
                    filtered_targets
                    if target_cfg.get("enabled", False)
                    else None
                ),
                clean_output_path=clean_image_path,
                raw_clean_output_path=raw_clean_image_path,
            )
        result["mask_echogram_png"] = mask_image_path
        result["mask_clean_png"] = clean_image_path
        result["raw_clean_png"] = raw_clean_image_path
        result["stages_completed"].append("mask_images")
        return result
    finally:
        with _timed_stage("cleanup_swap_files", timings):
            ed.cleanup_swap_files()
