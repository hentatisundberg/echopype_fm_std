from pathlib import Path

import numpy as np
import xarray as xr

from echopype_fm_std.config import load_config
from echopype_fm_std.segmentation import detect_semantic_boundaries


def test_default_config_keeps_semantic_inference_settings():
    config = load_config(Path(__file__).parents[2] / "config" / "default.yaml")
    segmentation = config["segmentation"]

    assert segmentation["model_path"]
    assert segmentation["imgsz"] == 1024
    assert segmentation["tile_width"] == 2048
    assert segmentation["tile_overlap"] == 128


class _FakeSemanticModel:
    task = "semantic"
    names = {
        0: "near field",
        1: "seafloor",
        2: "surface turbidity",
        3: "background",
    }

    def __init__(self, *, detect_boundaries=True):
        self.detect_boundaries = detect_boundaries
        self.inputs = []

    def predict(self, image, **kwargs):
        self.inputs.append(image)
        class_map = np.full(image.shape[:2], 3, dtype=np.uint8)
        if self.detect_boundaries:
            class_map[170:200, :] = 2
            class_map[200:, :] = 1
        return [type("Result", (), {"semantic_mask": class_map})()]


def _small_echogram():
    ping_time = np.arange(5)
    sv = xr.Dataset(
        {
            "Sv": (
                ("range_sample", "ping_time"),
                np.full((3, 5), -50.0),
            ),
            "echo_range": (
                ("range_sample", "ping_time"),
                np.tile(np.array([1.0, 2.0, 3.0])[:, None], (1, 5)),
            ),
        },
        coords={"range_sample": np.arange(3), "ping_time": ping_time},
    )
    return sv


def test_semantic_boundaries_use_training_render_and_map_tiled_pixels_back():
    model = _FakeSemanticModel()

    bottom, surface = detect_semantic_boundaries(
        _small_echogram(),
        model_path="not-loaded-when-model-is-provided.pt",
        model=model,
        tile_width=200,
        tile_overlap=40,
        imgsz=32,
    )

    np.testing.assert_array_equal(bottom.values, np.full(5, 3.0))
    np.testing.assert_array_equal(surface.values, np.full(5, 2.0))
    assert len(model.inputs) == 2
    assert model.inputs[0].shape == (360, 200, 3)
    assert model.inputs[1].shape == (360, 200, 3)


def test_semantic_boundaries_keep_surface_fallback_when_class_is_absent():
    model = _FakeSemanticModel(detect_boundaries=False)

    bottom, surface = detect_semantic_boundaries(
        _small_echogram(),
        model_path="not-loaded-when-model-is-provided.pt",
        model=model,
        imgsz=32,
        fallback_surface_range_m=1.5,
    )

    assert np.isnan(bottom.values).all()
    np.testing.assert_array_equal(surface.values, np.full(5, 1.5))
