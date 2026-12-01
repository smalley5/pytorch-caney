import numpy as np
import pytest
import torch

from pytorch_caney.losses.zero_inflated_beta_mixture import (
    mixture_prediction_summaries,
    transform_reflectivity_dbz,
    unpack_mixture_parameters,
    zero_inflated_beta_mixture_nll,
)


def test_reflectivity_transform_observes_floor_and_endpoints():
    raw = np.array([np.nan, -70.0, -60.0, -35.0, 0.0, 20.0, 40.0])
    result = transform_reflectivity_dbz(raw, epsilon=1e-4)

    assert result["valid"].all()
    assert result["zero_event"].tolist() == [True, True, True, False, False, False, False]
    np.testing.assert_allclose(
        result["normalized"],
        [0.0, 0.0, 0.0, 0.25, 0.6, 0.8, 0.9999],
        rtol=0,
        atol=1e-6,
    )
    assert not result["zero_event"][4]  # Physical 0 dBZ is detected.
    assert result["counts"]["nan_to_floor"] == 1
    assert result["counts"]["clipped_below_floor"] == 1


def test_reflectivity_transform_masks_missing_when_configured():
    result = transform_reflectivity_dbz(
        np.array([np.nan, -999.0, np.inf, -20.0]),
        nan_to_floor=False,
        fill_values=(-999.0,),
    )
    assert result["valid"].tolist() == [False, False, False, True]
    assert np.isfinite(result["normalized"]).all()


def test_reflectivity_transform_rejects_above_ceiling():
    with pytest.raises(ValueError, match="above the configured ceiling"):
        transform_reflectivity_dbz(np.array([40.1]))


@pytest.mark.parametrize("num_components", [1, 3])
def test_mixture_parameters_loss_and_gradients_are_finite(num_components):
    raw = torch.tensor(
        [
            [[100.0] + [-50.0] * num_components + [-30.0] * num_components + [30.0] * num_components,
             [-100.0] + [50.0] * num_components + [30.0] * num_components + [-30.0] * num_components,
             [0.0] * (1 + 3 * num_components)]
        ],
        requires_grad=True,
    )
    targets = torch.tensor([[0.0, 1e-5, 1.0 - 1e-5]])
    zero_event = torch.tensor([[True, False, False]])
    valid = torch.ones_like(zero_event)

    loss, count = zero_inflated_beta_mixture_nll(
        raw, targets, zero_event, valid, num_components
    )
    loss.backward()

    params = unpack_mixture_parameters(raw, num_components)
    assert count.item() == 3
    assert torch.isfinite(loss)
    assert torch.isfinite(raw.grad).all()
    assert torch.allclose(params["weights"].sum(-1), torch.ones_like(targets))
    assert torch.all(params["alpha"] > 0)
    assert torch.all(params["beta"] > 0)
    assert torch.all((params["pi0"] >= 0) & (params["pi0"] <= 1))


def test_mask_is_applied_before_nan_targets_enter_density():
    raw = torch.zeros((1, 2, 10), requires_grad=True)
    targets = torch.tensor([[0.5, float("nan")]])
    zero_event = torch.tensor([[False, False]])
    valid = torch.tensor([[True, False]])

    loss, count = zero_inflated_beta_mixture_nll(
        raw, targets, zero_event, valid, num_components=3
    )
    loss.backward()

    assert count.item() == 1
    assert torch.isfinite(loss)
    assert torch.isfinite(raw.grad).all()
    assert torch.count_nonzero(raw.grad[:, 1]) == 0


def test_empty_mask_returns_differentiable_zero():
    raw = torch.randn((2, 4, 4), requires_grad=True)
    loss, count = zero_inflated_beta_mixture_nll(
        raw,
        torch.full((2, 4), float("nan")),
        torch.zeros((2, 4), dtype=torch.bool),
        torch.zeros((2, 4), dtype=torch.bool),
        num_components=1,
    )
    loss.backward()
    assert loss.item() == 0.0
    assert count.item() == 0.0
    assert torch.count_nonzero(raw.grad) == 0


def test_prediction_summaries_have_expected_means():
    # K=1 with alpha=beta gives conditional mean y=0.5; pi0=0.5.
    raw = torch.zeros((2, 4))
    summaries = mixture_prediction_summaries(raw, num_components=1)
    assert torch.allclose(summaries["detection_probability"], torch.full((2,), 0.5))
    assert torch.allclose(summaries["conditional_mean_y"], torch.full((2,), 0.5))
    assert torch.allclose(summaries["conditional_mean_dbz"], torch.full((2,), -10.0))
    assert torch.allclose(summaries["unconditional_mean_dbz"], torch.full((2,), -35.0))


def test_loss_returns_pixel_balanced_reduction_weight():
    raw = torch.zeros((2, 1, 4))
    loss, reduction_weight = zero_inflated_beta_mixture_nll(
        raw,
        torch.zeros((2, 1)),
        torch.ones((2, 1), dtype=torch.bool),
        torch.ones((2, 1), dtype=torch.bool),
        num_components=1,
        sample_weight=torch.full((2, 1), 0.5),
    )
    assert torch.isfinite(loss)
    assert reduction_weight.item() == 1.0
