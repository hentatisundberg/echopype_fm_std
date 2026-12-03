from __future__ import annotations

import numpy as np
import pytest
import xarray as xr

from echopype_fm_std.calibration import filter_time_calibration_kwargs


def _vendor_dataset() -> xr.Dataset:
    coefficients = np.array(
        [
            [[1.0, 2.0], [1.0, 2.0]],
            [[3.0, 4.0], [3.0, 4.0]],
        ]
    )
    decimation = np.array([[2.0, 2.0], [6.0, 6.0]])
    return xr.Dataset(
        {
            "WBT_coeffs_real": (
                ("channel", "filter_time", "WBT_filter_n"),
                coefficients,
            ),
            "WBT_coeffs_imag": (
                ("channel", "filter_time", "WBT_filter_n"),
                coefficients * 0.1,
            ),
            "PC_coeffs_real": (
                ("channel", "filter_time", "PC_filter_n"),
                coefficients * 0.2,
            ),
            "PC_coeffs_imag": (
                ("channel", "filter_time", "PC_filter_n"),
                coefficients * 0.3,
            ),
            "WBT_deci_fac": (("channel", "filter_time"), decimation),
            "PC_deci_fac": (("channel", "filter_time"), decimation * 2),
        },
        coords={
            "channel": ["channel-1", "channel-2"],
            "filter_time": np.array(
                ["2024-01-01T00:00:00", "2024-01-01T00:00:01"],
                dtype="datetime64[s]",
            ),
            "WBT_filter_n": [0, 1],
            "PC_filter_n": [0, 1],
        },
    )


def test_identical_filter_metadata_uses_single_filter_time():
    kwargs = filter_time_calibration_kwargs(
        _vendor_dataset(),
        sonar_model="EK80",
        encode_mode="complex",
    )

    assert kwargs == {"assume_single_filter_time": True}


@pytest.mark.parametrize(
    "variable",
    [
        "WBT_coeffs_real",
        "WBT_coeffs_imag",
        "PC_coeffs_real",
        "PC_coeffs_imag",
        "WBT_deci_fac",
        "PC_deci_fac",
    ],
)
def test_changed_filter_metadata_uses_all_filter_times(variable):
    vendor = _vendor_dataset()
    vendor[variable].values[:, 1, ...] += 1

    kwargs = filter_time_calibration_kwargs(
        vendor,
        sonar_model="EK80",
        encode_mode="complex",
    )

    assert kwargs == {}


def test_incomplete_filter_metadata_uses_all_filter_times():
    vendor = _vendor_dataset().drop_vars("PC_coeffs_imag")

    kwargs = filter_time_calibration_kwargs(
        vendor,
        sonar_model="EK80",
        encode_mode="complex",
    )

    assert kwargs == {}


@pytest.mark.parametrize(
    ("sonar_model", "encode_mode"),
    [("EK60", "complex"), ("EK80", "power")],
)
def test_single_filter_mode_is_limited_to_complex_ek80(sonar_model, encode_mode):
    kwargs = filter_time_calibration_kwargs(
        _vendor_dataset(),
        sonar_model=sonar_model,
        encode_mode=encode_mode,
    )

    assert kwargs == {}
