from unittest.mock import Mock

import matplotlib.pyplot as plt
import numpy as np

from pytorch_caney.plotting import three_d_cloud_track as plotting


def test_add_geographic_ticks_uses_raw_chip_latitude_and_longitude():
    raw_chip = np.zeros((5, 5, 22), dtype=np.float32)
    raw_chip[..., 16] = np.array([40, 39, 38, 37, 36])[:, None]
    raw_chip[..., 17] = np.array([-120, -119, -118, -117, -116])[None, :]
    figure, axis = plt.subplots()

    plotting.add_geographic_ticks(axis, raw_chip)

    assert axis.get_xlabel() == "Longitude"
    assert axis.get_ylabel() == "Latitude"
    assert [tick.get_text() for tick in axis.get_xticklabels()] == [
        "120.0\N{DEGREE SIGN}W",
        "119.0\N{DEGREE SIGN}W",
        "118.0\N{DEGREE SIGN}W",
        "117.0\N{DEGREE SIGN}W",
        "116.0\N{DEGREE SIGN}W",
    ]
    assert [tick.get_text() for tick in axis.get_yticklabels()] == [
        "40.0\N{DEGREE SIGN}N",
        "39.0\N{DEGREE SIGN}N",
        "38.0\N{DEGREE SIGN}N",
        "37.0\N{DEGREE SIGN}N",
        "36.0\N{DEGREE SIGN}N",
    ]
    plt.close(figure)


def test_add_curtain_ticks_uses_track_latitude_and_height_km():
    raw_chip = np.zeros((5, 5, 22), dtype=np.float32)
    raw_chip[..., 16] = np.array([40, 39, 38, 37, 36])[:, None]
    track_rows = np.array([0, 1, 2, 3, 4])
    track_cols = np.array([4, 3, 2, 1, 0])
    heights = np.array([20000, 15000, 10000, 5000, 0], dtype=np.float32)
    figure, axis = plt.subplots()

    plotting.add_curtain_ticks(
        axis,
        raw_chip,
        track_rows,
        track_cols,
        heights,
    )

    assert axis.get_xlabel() == "Along-track latitude"
    assert axis.get_ylabel() == "Height (km)"
    assert [tick.get_text() for tick in axis.get_xticklabels()] == [
        "40.0\N{DEGREE SIGN}N",
        "39.0\N{DEGREE SIGN}N",
        "38.0\N{DEGREE SIGN}N",
        "37.0\N{DEGREE SIGN}N",
        "36.0\N{DEGREE SIGN}N",
    ]
    assert [tick.get_text() for tick in axis.get_yticklabels()] == [
        "20.0",
        "15.0",
        "10.0",
        "5.0",
        "0.0",
    ]
    plt.close(figure)


def test_save_track_prediction_png_saves_and_closes_figure(monkeypatch, tmp_path):
    figure = Mock()
    monkeypatch.setattr(plotting, "build_track_prediction_figure", Mock(return_value=figure))
    close = Mock()
    monkeypatch.setattr(plt, "close", close)
    output_path = tmp_path / "prediction.png"
    sample = object()
    prediction = object()
    config = object()

    plotting.save_track_prediction_png(
        output_path,
        sample,
        prediction,
        config,
        dpi=200,
    )

    plotting.build_track_prediction_figure.assert_called_once_with(
        sample, prediction, config
    )
    figure.savefig.assert_called_once_with(output_path, dpi=200, bbox_inches="tight")
    close.assert_called_once_with(figure)
