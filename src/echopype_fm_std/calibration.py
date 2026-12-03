from __future__ import annotations

import numpy as np
import xarray as xr

_FILTER_TIME_VARIABLES = (
    "WBT_coeffs_real",
    "WBT_coeffs_imag",
    "PC_coeffs_real",
    "PC_coeffs_imag",
    "WBT_deci_fac",
    "PC_deci_fac",
)


def filter_time_calibration_kwargs(
    vendor: xr.Dataset,
    *,
    sonar_model: str | None,
    encode_mode: str,
) -> dict[str, bool]:
    """Use Echopype's single-filter shortcut only when filter metadata is invariant."""
    if sonar_model != "EK80" or encode_mode != "complex":
        return {}

    filter_time_count = vendor.sizes.get("filter_time", 0)
    if filter_time_count < 2:
        return {}

    for name in _FILTER_TIME_VARIABLES:
        if name not in vendor or "filter_time" not in vendor[name].dims:
            return {}

        values = np.asarray(vendor[name].values)
        filter_time_axis = vendor[name].get_axis_num("filter_time")
        first = np.take(values, 0, axis=filter_time_axis)
        if any(
            not np.array_equal(
                first,
                np.take(values, index, axis=filter_time_axis),
                equal_nan=True,
            )
            for index in range(1, filter_time_count)
        ):
            return {}

    return {"assume_single_filter_time": True}
