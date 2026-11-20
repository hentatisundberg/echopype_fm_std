from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import xarray as xr

CLASS_NAMES = {
    "seafloor": "seafloor",
    "surface_turbidity": "surface_turbidity",
    "near_field": "near_field",
}


def _range_coordinate(sv: xr.Dataset, ping_index: int) -> np.ndarray:
    if "echo_range" not in sv:
        raise ValueError("Sv dataset must contain 'echo_range' for model boundaries.")
    ranges = sv["echo_range"]
    if "channel" in ranges.dims:
        ranges = ranges.isel(channel=0)
    if "ping_time" in ranges.dims:
        ranges = ranges.transpose(
            next(dim for dim in ranges.dims if dim != "ping_time"),
            "ping_time",
        )
        values = ranges[:, ping_index].to_numpy()
    else:
        values = ranges.to_numpy()
    values = np.asarray(values, dtype=float).squeeze()
    values = values[np.isfinite(values)]
    if values.size == 0:
        raise ValueError("echo_range has no finite values.")
    return np.sort(values)


def _mask_rows(mask: np.ndarray) -> tuple[int, int] | None:
    rows = np.nonzero(np.any(mask, axis=1))[0]
    if rows.size == 0:
        return None
    return int(rows.min()), int(rows.max())


def boundaries_from_masks(
    sv: xr.Dataset,
    masks: Mapping[str, Sequence[np.ndarray]],
    *,
    class_names: Mapping[str, str] | None = None,
    minimum_mask_pixels: int = 20,
    rolling_ping_window: int = 1,
) -> dict[str, xr.DataArray]:
    """Convert class masks to physical per-ping boundary DataArrays."""
    names = dict(CLASS_NAMES)
    names.update(dict(class_names or {}))
    ping_count = sv.sizes["ping_time"]
    boundaries = {
        "seafloor": np.full(ping_count, np.nan),
        "surface_turbidity": np.full(ping_count, np.nan),
        "near_field": np.full(ping_count, np.nan),
    }

    for class_key, boundary_name in (
        ("seafloor", "seafloor"),
        ("surface_turbidity", "surface_turbidity"),
        ("near_field", "near_field"),
    ):
        class_name = names[class_key]
        candidates = masks.get(class_name, ())
        height = next(
            (np.asarray(mask).shape[0] for mask in candidates if np.asarray(mask).size),
            None,
        )
        if height is None:
            continue

        per_ping_edges: list[list[float]] = [[] for _ in range(ping_count)]
        for candidate in candidates:
            mask = np.asarray(candidate, dtype=bool)
            if mask.shape[0] != height:
                continue
            if np.count_nonzero(mask) < minimum_mask_pixels:
                continue
            width = mask.shape[1]
            for ping_index in range(ping_count):
                left = ping_index * width // ping_count
                right = (ping_index + 1) * width // ping_count
                if right <= left:
                    right = left + 1
                column = mask[:, min(left, width - 1):min(right, width)]
                rows = np.nonzero(np.any(column, axis=1))[0]
                if rows.size == 0:
                    continue
                row = int(rows.min()) if class_key != "near_field" else int(rows.max())
                range_values = _range_coordinate(sv, ping_index)
                normalized_row = row / max(mask.shape[0] - 1, 1)
                physical_range = float(
                    np.interp(
                        normalized_row,
                        np.linspace(0.0, 1.0, range_values.size),
                        range_values,
                    )
                )
                per_ping_edges[ping_index].append(physical_range)

        for ping_index, edges in enumerate(per_ping_edges):
            if not edges:
                continue
            if class_key == "seafloor":
                boundaries["seafloor"][ping_index] = min(edges)
            elif class_key == "surface_turbidity":
                boundaries["surface_turbidity"][ping_index] = min(edges)
            else:
                boundaries["near_field"][ping_index] = max(edges)

    ping_time = sv["ping_time"]
    result: dict[str, xr.DataArray] = {}
    for name, values in boundaries.items():
        line = xr.DataArray(
            values,
            dims="ping_time",
            coords={"ping_time": ping_time},
            name=f"{name}_range",
        )
        if rolling_ping_window > 1:
            line = line.rolling(
                ping_time=rolling_ping_window,
                center=True,
                min_periods=1,
            ).median()
        result[name] = line

    surface = result["surface_turbidity"].copy()
    near_field = result["near_field"]
    result["surface"] = xr.concat(
        [surface, near_field],
        dim="candidate",
    ).max(dim="candidate", skipna=True)
    result["bottom"] = result["seafloor"].rename("bottom_range")
    result["surface"] = result["surface"].rename("surface_range")
    return result


def _resize_mask(mask: np.ndarray, width: int, height: int) -> np.ndarray:
    try:
        from PIL import Image
    except ImportError as error:
        raise RuntimeError(
            "Pillow is required to resize segmentation masks; "
            "install the segmentation extra."
        ) from error
    source = np.asarray(mask, dtype=np.uint8)
    if source.ndim != 2:
        raise ValueError("Each segmentation mask must be two-dimensional.")
    return np.asarray(
        Image.fromarray(source * 255).resize(
            (width, height),
            resample=Image.Resampling.NEAREST,
        ),
        dtype=bool,
    )


def detect_segmentation_boundaries(
    sv: xr.Dataset,
    image_path: str | Path,
    *,
    model_path: str | Path,
    params: Mapping[str, Any] | None = None,
) -> dict[str, xr.DataArray]:
    """Run a YOLO-segmentation model and return surface/bottom boundary lines."""
    try:
        from ultralytics import YOLO
    except ImportError as error:
        raise RuntimeError(
            "Ultralytics is required for image-segmentation boundaries. "
            "Install echopype-fm-std[segmentation]."
        ) from error

    options = dict(params or {})
    model_file = Path(model_path)
    if not model_file.is_file():
        raise FileNotFoundError(f"Segmentation model not found: {model_file}")
    if not Path(image_path).is_file():
        raise FileNotFoundError(f"Raw-clean echogram not found: {image_path}")

    model = YOLO(str(model_file))
    predict_args = {
        "source": str(image_path),
        "conf": float(options.get("conf", 0.25)),
        "iou": float(options.get("iou", 0.45)),
        "device": options.get("device"),
        "verbose": False,
    }
    if options.get("imgsz") is not None:
        predict_args["imgsz"] = int(options["imgsz"])
    predict_args["retina_masks"] = bool(options.get("retina_masks", True))
    predictions = model.predict(**predict_args)
    if not predictions:
        raise RuntimeError("Segmentation model returned no prediction.")

    from PIL import Image

    with Image.open(image_path) as source_image:
        image_width, image_height = source_image.size

    names = getattr(model, "names", {})
    if hasattr(names, "values"):
        names = dict(names)
    elif isinstance(names, (list, tuple)):
        names = dict(enumerate(names))
    else:
        names = {}

    masks_by_name: dict[str, list[np.ndarray]] = {}
    result = predictions[0]
    masks = getattr(result, "masks", None)
    if masks is not None:
        mask_data = getattr(masks, "data", None)
        mask_classes = getattr(masks, "cls", None)
        if mask_data is not None:

            mask_array = mask_data.detach().cpu().numpy()
            class_array = (
                mask_classes.detach().cpu().numpy()
                if hasattr(mask_classes, "detach")
                else np.asarray(mask_classes)
            )
            for index, mask in enumerate(mask_array):
                class_id = (
                    int(class_array[index])
                    if class_array is not None and index < len(class_array)
                    else -1
                )
                class_name = str(names.get(class_id, class_id))
                masks_by_name.setdefault(class_name, []).append(
                    _resize_mask(mask, image_width, image_height)
                )

    class_names = options.get("class_names")
    if not isinstance(class_names, Mapping):
        class_names = None
    return boundaries_from_masks(
        sv,
        masks_by_name,
        class_names=class_names,
        minimum_mask_pixels=int(options.get("minimum_mask_pixels", 20)),
        rolling_ping_window=int(options.get("rolling_ping_window", 1)),
    )
