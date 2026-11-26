from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import xarray as xr

from .masks import _clean_echogram_figure


@lru_cache(maxsize=1)
def _load_model(model_path: str) -> Any:
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise ImportError(
            "Semantic boundary detection requires ultralytics; install it with "
            "`python -m pip install 'ultralytics>=8.4.216'`."
        ) from exc
    return YOLO(model_path)


def _class_names(model: Any) -> dict[str, int]:
    names = model.names
    if isinstance(names, dict):
        indexed_names = {int(class_id): str(name) for class_id, name in names.items()}
    else:
        indexed_names = {class_id: str(name) for class_id, name in enumerate(names)}
    return {name.strip().casefold(): class_id for class_id, name in indexed_names.items()}


def _semantic_mask(result: Any, expected_shape: tuple[int, int]) -> np.ndarray:
    semantic_mask = getattr(result, "semantic_mask", None)
    if semantic_mask is None:
        raise RuntimeError("The YOLO model returned no semantic class map.")
    semantic_mask = getattr(semantic_mask, "data", semantic_mask)
    if hasattr(semantic_mask, "detach"):
        semantic_mask = semantic_mask.detach().cpu().numpy()
    class_map = np.asarray(semantic_mask)
    if class_map.ndim == 3 and class_map.shape[0] == 1:
        class_map = class_map[0]
    if class_map.shape != expected_shape:
        raise RuntimeError(
            f"YOLO returned semantic mask shape {class_map.shape}; expected {expected_shape}."
        )
    return class_map


def _boundary_for_class(
    class_map: np.ndarray,
    ranges: np.ndarray,
    class_id: int,
    *,
    deepest: bool,
) -> np.ndarray:
    selected = (class_map == class_id) & np.isfinite(ranges)
    fill_value = -np.inf if deepest else np.inf
    candidates = np.where(selected, ranges, fill_value)
    boundary = candidates.max(axis=0) if deepest else candidates.min(axis=0)
    boundary[~selected.any(axis=0)] = np.nan
    return boundary


def _range_values(
    sv: xr.Dataset | xr.DataArray,
    data: xr.DataArray,
    range_dim: str,
    channel: int | str,
) -> np.ndarray:
    if isinstance(sv, xr.Dataset):
        ranges = sv.get("echo_range")
    else:
        ranges = sv.coords.get("echo_range")
    if ranges is None:
        raise ValueError("Semantic boundary detection requires an 'echo_range' variable.")
    if "channel" in ranges.dims:
        ranges = (
            ranges.isel(channel=channel)
            if isinstance(channel, int)
            else ranges.sel(channel=channel)
        )
    if range_dim not in ranges.dims:
        raise ValueError(f"'echo_range' must have a {range_dim!r} dimension.")
    if "ping_time" in ranges.dims:
        ranges = ranges.transpose(range_dim, "ping_time")
        values = ranges.to_numpy()
    else:
        values = np.broadcast_to(ranges.transpose(range_dim).to_numpy()[:, None], data.shape)
    if values.shape != data.shape:
        raise ValueError(
            f"'echo_range' shape {values.shape} does not match echogram shape {data.shape}."
        )
    return values


def _class_map_to_samples(
    class_map: np.ndarray,
    ranges: np.ndarray,
    ping_time: np.ndarray,
) -> np.ndarray:
    image_height, image_width = class_map.shape
    ping_time = np.asarray(ping_time)
    if np.issubdtype(ping_time.dtype, np.datetime64):
        elapsed = (ping_time - ping_time[0]) / np.timedelta64(1, "ns")
    else:
        elapsed = ping_time.astype(float) - float(ping_time[0])
    time_span = float(elapsed[-1])
    if time_span > 0:
        columns = np.rint(elapsed / time_span * (image_width - 1)).astype(int)
    else:
        columns = np.full(ping_time.size, image_width // 2, dtype=int)
    columns = np.clip(columns, 0, image_width - 1)

    finite_ranges = ranges[np.isfinite(ranges)]
    range_min = float(finite_ranges.min())
    range_max = float(finite_ranges.max())
    rows = np.full(ranges.shape, image_height // 2, dtype=int)
    valid_ranges = np.isfinite(ranges)
    if range_max > range_min:
        rows[valid_ranges] = np.rint(
            (ranges[valid_ranges] - range_min) / (range_max - range_min) * (image_height - 1)
        ).astype(int)
    rows = np.clip(rows, 0, image_height - 1)
    return class_map[rows, np.broadcast_to(columns, ranges.shape)]


def detect_semantic_boundaries(
    sv: xr.Dataset | xr.DataArray,
    *,
    model_path: str | Path,
    fallback_surface_range_m: float = 1.25,
    imgsz: int = 1024,
    tile_width: int = 2048,
    tile_overlap: int = 128,
    channel: int | str = 0,
    device: str | int | None = None,
    image_min_db: float = -90.0,
    image_max_db: float = -30.0,
    model: Any | None = None,
) -> tuple[xr.DataArray, xr.DataArray]:
    """Return semantic boundaries; tile widths and overlaps are rendered pixels."""
    if isinstance(sv, xr.Dataset):
        if "Sv" not in sv:
            raise ValueError("sv Dataset must contain an 'Sv' variable.")
        data = sv["Sv"]
    elif isinstance(sv, xr.DataArray):
        data = sv
    else:
        raise TypeError("sv must be an xarray.DataArray or Dataset")
    if "ping_time" not in data.dims:
        raise ValueError("Sv must have a 'ping_time' dimension.")
    if "channel" in data.dims:
        data = data.isel(channel=channel) if isinstance(channel, int) else data.sel(channel=channel)
    range_dims = [dim for dim in data.dims if dim != "ping_time"]
    if len(range_dims) != 1:
        raise ValueError("Sv must have exactly one range-sample dimension.")
    range_dim = range_dims[0]
    data = data.transpose(range_dim, "ping_time")
    values = data.to_numpy()
    if not np.issubdtype(values.dtype, np.number):
        raise TypeError("Sv values must be numeric.")
    if image_max_db <= image_min_db:
        raise ValueError("image_max_db must be greater than image_min_db.")
    if imgsz < 1:
        raise ValueError("imgsz must be at least 1.")
    if tile_width < 1:
        raise ValueError("tile_width must be at least 1.")
    if tile_overlap < 0 or tile_overlap >= tile_width:
        raise ValueError("tile_overlap must be non-negative and smaller than tile_width.")
    if not np.isfinite(fallback_surface_range_m) or fallback_surface_range_m < 0:
        raise ValueError("fallback_surface_range_m must be a finite non-negative value.")

    ranges = _range_values(sv, data, range_dim, channel)
    selected_model = model
    if selected_model is None:
        resolved_model_path = Path(model_path).expanduser().resolve()
        if not resolved_model_path.is_file():
            raise FileNotFoundError(f"Semantic model weights not found: {resolved_model_path}")
        selected_model = _load_model(str(resolved_model_path))
    if getattr(selected_model, "task", None) != "semantic":
        raise ValueError("The configured YOLO model must have task='semantic'.")
    class_ids = _class_names(selected_model)
    required_classes = ("seafloor", "surface turbidity")
    missing = [name for name in required_classes if name not in class_ids]
    if missing:
        raise ValueError(f"The semantic model is missing required classes: {', '.join(missing)}.")

    ping_time = data["ping_time"].values
    figure = _clean_echogram_figure(
        ping_time,
        ranges,
        values,
        image_min_db=image_min_db,
        image_max_db=image_max_db,
    )
    try:
        figure.canvas.draw()
        image_rgb = np.asarray(figure.canvas.buffer_rgba())[..., :3].copy()
    finally:
        import matplotlib.pyplot as plt

        plt.close(figure)

    class_map = np.full(
        image_rgb.shape[:2],
        class_ids.get("background", 0),
        dtype=np.uint8,
    )
    step = tile_width - tile_overlap
    tile_start = 0
    while tile_start < image_rgb.shape[1]:
        tile_end = min(tile_start + tile_width, image_rgb.shape[1])
        image_tile = image_rgb[:, tile_start:tile_end]
        image_bgr = np.ascontiguousarray(image_tile[..., ::-1])
        results = selected_model.predict(
            image_bgr,
            imgsz=imgsz,
            device=device,
            verbose=False,
        )
        if not results:
            raise RuntimeError("The YOLO model returned no prediction results.")
        tile_class_map = _semantic_mask(results[0], image_tile.shape[:2])

        keep_start = 0 if tile_start == 0 else tile_overlap // 2
        keep_end = (
            image_tile.shape[1]
            if tile_end == image_rgb.shape[1]
            else image_tile.shape[1] - tile_overlap // 2
        )
        output_start = tile_start + keep_start
        output_end = tile_start + keep_end
        class_map[:, output_start:output_end] = tile_class_map[:, keep_start:keep_end]
        if tile_end == image_rgb.shape[1]:
            break
        tile_start += step

    sample_class_map = _class_map_to_samples(class_map, ranges, ping_time)
    seafloor_values = _boundary_for_class(
        sample_class_map,
        ranges,
        class_ids["seafloor"],
        deepest=False,
    )
    surface_values = np.full(values.shape[1], fallback_surface_range_m, dtype=float)
    detected_surface = _boundary_for_class(
        sample_class_map,
        ranges,
        class_ids["surface turbidity"],
        deepest=True,
    )
    valid_surface = np.isfinite(detected_surface)
    surface_values[valid_surface] = detected_surface[valid_surface]

    seafloor = xr.DataArray(
        seafloor_values,
        dims=("ping_time",),
        coords={"ping_time": ping_time},
        name="bottom_range",
        attrs={"vertical_coordinate": "echo_range", "method": "semantic"},
    )
    surface = xr.DataArray(
        surface_values,
        dims=("ping_time",),
        coords={"ping_time": ping_time},
        name="surface_range",
        attrs={
            "vertical_coordinate": "echo_range",
            "method": "semantic",
            "fallback_surface_range_m": float(fallback_surface_range_m),
        },
    )
    return seafloor, surface
