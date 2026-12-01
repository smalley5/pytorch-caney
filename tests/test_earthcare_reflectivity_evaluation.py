import importlib.util
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import matplotlib.pyplot as plt
import numpy as np
import torch


SCRIPT_PATH = (
    Path(__file__).resolve().parents[1]
    / "3d_cloud_experiments"
    / "zero-inflated_beta_MDN_reflectivity_prediction"
    / "earthcare_3dclouds_reflectivity_evaluation_satvision_toa_goes.training.py"
)
SPEC = importlib.util.spec_from_file_location(
    "earthcare_reflectivity_evaluation", SCRIPT_PATH
)
evaluation = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(evaluation)


def test_load_model_uses_reflectivity_checkpoint(monkeypatch, tmp_path):
    model = Mock()
    model.to.return_value = model
    model.eval.return_value = model
    loader = Mock(return_value=model)
    monkeypatch.setattr(
        evaluation.EarthCAREReflectivityTask, "load_from_checkpoint", loader
    )
    checkpoint_path = tmp_path / "model.ckpt"
    device = torch.device("cpu")
    config = object()

    result = evaluation.load_model(config, checkpoint_path, device)

    assert result is model
    loader.assert_called_once_with(
        str(checkpoint_path), config=config, map_location="cpu", weights_only=False
    )
    model.to.assert_called_once_with(device)
    model.eval.assert_called_once_with()


def test_aggregate_error_batch_computes_weighted_dbz_metrics():
    prediction = torch.tensor([[-50.0, -20.0], [-30.0, 20.0], [-40.0, 10.0]])
    target = torch.tensor([[-60.0, -30.0], [-20.0, 10.0], [-50.0, 30.0]])
    valid = torch.tensor([[True, True], [True, False], [True, True]])
    sample_weight = torch.tensor([[1.0, 1.0], [0.5, 0.0], [1.0, 1.0]])
    batch_index = torch.tensor([0, 0, 1])

    result = evaluation.aggregate_error_batch(
        prediction,
        target,
        valid,
        sample_weight,
        batch_index,
        size=2,
    )

    np.testing.assert_allclose(result["sample"]["weight_sum"], [2.5, 2.0])
    np.testing.assert_allclose(result["sample"]["error_sum"], [15.0, -10.0])
    np.testing.assert_allclose(
        result["sample"]["absolute_error_sum"], [25.0, 30.0]
    )
    np.testing.assert_allclose(
        result["sample"]["squared_error_sum"], [250.0, 500.0]
    )
    assert result["sample"]["valid_count"].tolist() == [3, 2]
    np.testing.assert_allclose(result["height"]["error_sum"], [15.0, -10.0])


def test_build_figure_has_spatial_observed_and_unconditional_mean_panels(
    monkeypatch,
):
    monkeypatch.setattr(
        evaluation,
        "render_chip_for_plotting",
        Mock(return_value=(np.zeros((2, 2, 3), dtype=np.float32), "ABI")),
    )
    monkeypatch.setattr(evaluation, "add_geographic_ticks", Mock())
    monkeypatch.setattr(evaluation, "add_curtain_ticks", Mock())
    sample = {
        "rows": torch.tensor([0, 1]),
        "cols": torch.tensor([1, 0]),
        "heights": torch.tensor(
            [[2000.0, 1000.0, 0.0], [2000.0, 1000.0, 0.0]]
        ),
        "valid": torch.tensor([[True, True, False], [True, True, True]]),
        "capped_dbz": torch.tensor(
            [[-60.0, -30.0, -60.0], [-50.0, -10.0, 20.0]]
        ),
        "selected_chip": np.zeros((2, 2, 14), dtype=np.float32),
        "raw_chip": np.zeros((2, 2, 22), dtype=np.float32),
        "mean_sza": np.float32(30.0),
    }
    prediction = np.array(
        [[-55.0, -25.0, -45.0], [-40.0, 0.0, 15.0]], dtype=np.float32
    )
    config = SimpleNamespace(
        REFLECTIVITY=SimpleNamespace(FLOOR_DBZ=-60.0, CEILING_DBZ=40.0)
    )

    figure = evaluation.build_reflectivity_prediction_figure(
        sample, prediction, config
    )

    spatial_axis, observed_axis, predicted_axis = figure.axes[:3]
    assert spatial_axis.get_title() == "ABI with EarthCARE track"
    assert observed_axis.get_title() == "Actual reflectivity"
    assert predicted_axis.get_title() == "Predicted unconditional mean"
    assert observed_axis.images[0].get_clim() == (-60.0, 40.0)
    assert predicted_axis.images[0].get_clim() == (-60.0, 40.0)
    np.testing.assert_allclose(
        predicted_axis.images[0].get_array().filled(np.nan),
        np.ma.masked_where(~sample["valid"].numpy(), prediction).T.filled(np.nan),
        equal_nan=True,
    )
    plt.close(figure)
