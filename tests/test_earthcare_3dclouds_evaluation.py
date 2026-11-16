from unittest.mock import Mock

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from python_examples import (
    earthcare_3dclouds_evaluation_satvision_toa_goes_vis as evaluation,
)


def test_load_model_uses_lightning_checkpoint_loader(monkeypatch, tmp_path):
    model = Mock()
    model.to.return_value = model
    model.eval.return_value = model
    loader = Mock(return_value=model)
    monkeypatch.setattr(
        evaluation.LightningDenseTrackTask, "load_from_checkpoint", loader
    )
    checkpoint_path = tmp_path / "model.ckpt"
    config = object()

    result = evaluation.load_model(config, checkpoint_path, torch.device("cpu"))

    assert result is model
    loader.assert_called_once_with(
        str(checkpoint_path),
        config=config,
        no_backward=True,
        map_location="cpu",
        weights_only=False,
    )
    model.to.assert_called_once_with(torch.device("cpu"))
    model.eval.assert_called_once_with()


def test_aggregate_valid_batch_computes_sample_and_height_counts():
    logits = torch.tensor(
        [
            [[[2.0, -2.0]], [[2.0, -2.0]]],
            [[[-2.0, 2.0]], [[-2.0, 2.0]]],
        ]
    )
    labels = torch.tensor(
        [
            [[[1.0, 0.0]], [[0.0, 1.0]]],
            [[[1.0, 1.0]], [[0.0, 1.0]]],
        ]
    )
    valid = torch.ones_like(labels, dtype=torch.bool)

    metrics = evaluation.aggregate_valid_batch(
        logits, labels, valid, threshold=0.5, pos_weight=1.0
    )

    assert metrics["sample"]["valid_count"].tolist() == [4, 4]
    assert metrics["sample"]["true_positive"].tolist() == [1, 2]
    assert metrics["sample"]["false_positive"].tolist() == [1, 0]
    assert metrics["sample"]["false_negative"].tolist() == [1, 1]
    assert metrics["sample"]["true_negative"].tolist() == [1, 1]
    assert metrics["height"]["true_positive"].tolist() == [2, 1]
    assert metrics["height"]["false_positive"].tolist() == [0, 1]
    assert metrics["height"]["false_negative"].tolist() == [1, 1]

    expected_loss = F.binary_cross_entropy_with_logits(
        logits, labels, reduction="none"
    ).sum(dim=(1, 2, 3))
    np.testing.assert_allclose(metrics["sample"]["loss_sum"], expected_loss.numpy())


def test_aggregate_valid_batch_ignores_invalid_values():
    logits = torch.tensor([[[[8.0, -99.0]]]])
    labels = torch.tensor([[[[1.0, 1.0]]]])
    valid = torch.tensor([[[[True, False]]]])

    metrics = evaluation.aggregate_valid_batch(
        logits, labels, valid, threshold=0.5, pos_weight=1.0
    )["sample"]

    assert metrics["valid_count"].tolist() == [1]
    assert metrics["true_positive"].tolist() == [1]
    assert metrics["false_negative"].tolist() == [0]


def test_add_derived_metrics_uses_pooled_binary_counts():
    frame = pd.DataFrame(
        {
            "loss_sum": [4.0],
            "valid_count": [8],
            "positive_count": [4],
            "true_positive": [3],
            "false_positive": [1],
            "false_negative": [1],
            "true_negative": [3],
        }
    )

    result = evaluation.add_derived_metrics(frame).iloc[0]

    assert result["loss"] == 0.5
    assert result["iou"] == 0.6
    assert result["precision"] == 0.75
    assert result["recall"] == 0.75
    assert result["f1"] == 0.75


def test_write_prediction_pngs_uses_source_filenames(monkeypatch, tmp_path):
    sample = {
        "image": torch.zeros((1, 2, 2)),
        "sample_path": "/testing/orbit-001.npz",
    }
    dataset = Mock()
    dataset.load_track_sample.return_value = sample
    model = Mock(return_value=torch.zeros((1, 1, 2, 2)))
    save_png = Mock()
    monkeypatch.setattr(evaluation, "save_track_prediction_png", save_png)
    image_metrics = pd.DataFrame({"dataset_index": [0], "iou": [0.5]})
    output_dir = tmp_path / "track_predictions"
    config = object()

    paths = evaluation.write_prediction_pngs(
        model,
        dataset,
        image_metrics,
        config,
        torch.device("cpu"),
        output_dir,
        num_samples=1,
    )

    expected_path = output_dir / "orbit-001.png"
    assert paths == [expected_path]
    assert output_dir.is_dir()
    dataset.load_track_sample.assert_called_once_with(0)
    save_png.assert_called_once()
    assert save_png.call_args.args[0] == expected_path
    assert save_png.call_args.args[1] is sample
    assert save_png.call_args.args[2].shape == (1, 2, 2)
    assert save_png.call_args.args[3] is config
