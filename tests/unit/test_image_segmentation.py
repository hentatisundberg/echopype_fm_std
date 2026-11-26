import numpy as np
import xarray as xr

from echopype_fm_std.image_segmentation import boundaries_from_masks


def test_boundaries_from_masks_maps_top_and_bottom_edges_to_ranges():
    ping_time = np.array(
        ["2020-01-01T00:00:00", "2020-01-01T00:00:01"],
        dtype="datetime64[s]",
    )
    sv = xr.Dataset(
        {
            "Sv": (
                ("range_sample", "ping_time"),
                np.full((5, 2), -50.0),
            ),
            "echo_range": (
                ("range_sample", "ping_time"),
                np.array([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0], [4.0, 4.0], [5.0, 5.0]]),
            ),
        },
        coords={"ping_time": ping_time},
    )
    masks = {
        "seafloor": [np.pad(np.ones((1, 2)), ((4, 0), (0, 0)))],
        "surface_turbidity": [np.pad(np.ones((1, 2)), ((1, 3), (0, 0)))],
        "near_field": [np.pad(np.ones((2, 2)), ((0, 3), (0, 0)))],
    }

    result = boundaries_from_masks(sv, masks, minimum_mask_pixels=1)

    np.testing.assert_allclose(result["bottom"].values, [5.0, 5.0])
    np.testing.assert_allclose(result["surface"].values, [2.0, 2.0])


def test_boundaries_from_masks_handles_missing_classes():
    ping_time = np.array(["2020-01-01T00:00:00"], dtype="datetime64[s]")
    sv = xr.Dataset(
        {
            "Sv": (("range_sample", "ping_time"), np.full((3, 1), -50.0)),
            "echo_range": (
                ("range_sample", "ping_time"),
                np.array([[1.0], [2.0], [3.0]]),
            ),
        },
        coords={"ping_time": ping_time},
    )

    result = boundaries_from_masks(sv, {}, minimum_mask_pixels=1)

    assert np.isnan(result["bottom"].values).all()
    assert np.isnan(result["surface"].values).all()
