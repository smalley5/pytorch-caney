"""Zero-inflated beta-mixture utilities for capped dBZ reflectivity."""

from typing import Dict, Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F


def transform_reflectivity_dbz(
    reflectivity_dbz: np.ndarray,
    floor_dbz: float = -60.0,
    ceiling_dbz: float = 40.0,
    epsilon: float = 1e-5,
    nan_to_floor: bool = True,
    fill_values: Sequence[float] = (),
    quality_valid: Optional[np.ndarray] = None,
    reject_above_ceiling: bool = True,
) -> Dict[str, np.ndarray]:
    """Transform raw dBZ observations into zero-inflated beta targets.

    NaNs and configured fill values are floor events only when
    ``nan_to_floor`` is enabled. Infinities and quality-rejected bins are
    always invalid. The zero event is determined before positive targets are
    clamped away from the beta distribution endpoints.
    """

    if not floor_dbz < ceiling_dbz:
        raise ValueError("floor_dbz must be less than ceiling_dbz.")
    if not 0.0 < epsilon < 0.5:
        raise ValueError("epsilon must be in (0, 0.5).")

    raw = np.asarray(reflectivity_dbz)
    values = raw.astype(np.float64, copy=True)
    valid = np.ones(values.shape, dtype=bool)
    if quality_valid is not None:
        quality_valid = np.asarray(quality_valid, dtype=bool)
        if quality_valid.shape != values.shape:
            raise ValueError(
                "quality_valid must match reflectivity shape. "
                f"Got {quality_valid.shape} and {values.shape}."
            )
        valid &= quality_valid

    nan_mask = np.isnan(values)
    fill_mask = np.zeros(values.shape, dtype=bool)
    for fill_value in fill_values:
        if np.isnan(fill_value):
            fill_mask |= nan_mask
        else:
            fill_mask |= values == fill_value
    missing_mask = nan_mask | fill_mask
    infinite_mask = np.isinf(values)
    valid &= ~infinite_mask

    if nan_to_floor:
        values[missing_mask] = floor_dbz
    else:
        valid &= ~missing_mask

    finite = np.isfinite(values)
    above_ceiling = valid & finite & (values > ceiling_dbz)
    if reject_above_ceiling and np.any(above_ceiling):
        maximum = float(values[above_ceiling].max())
        raise ValueError(
            f"Found {int(above_ceiling.sum())} reflectivity values above "
            f"the configured ceiling {ceiling_dbz} dBZ (maximum={maximum})."
        )
    valid &= ~above_ceiling

    below_floor = valid & finite & (values < floor_dbz)
    zero_event = valid & finite & (values <= floor_dbz)
    detected = valid & ~zero_event

    capped = values.copy()
    capped[below_floor] = floor_dbz
    normalized = np.zeros(values.shape, dtype=np.float32)
    normalized[detected] = (
        (capped[detected] - floor_dbz) / (ceiling_dbz - floor_dbz)
    ).astype(np.float32)
    normalized[detected] = np.clip(normalized[detected], epsilon, 1.0 - epsilon)

    # Invalid values are stored as finite sentinels; ``valid`` carries meaning.
    capped[~valid] = floor_dbz
    normalized[~valid] = 0.0

    counts = {
        "total": np.int64(values.size),
        "valid": np.int64(valid.sum()),
        "nan": np.int64(nan_mask.sum()),
        "fill": np.int64(fill_mask.sum()),
        "nan_to_floor": np.int64((valid & missing_mask).sum()),
        "clipped_below_floor": np.int64(below_floor.sum()),
        "zero_event": np.int64(zero_event.sum()),
        "detected": np.int64(detected.sum()),
        "infinite_invalid": np.int64(infinite_mask.sum()),
        "quality_invalid": np.int64((~quality_valid).sum())
        if quality_valid is not None
        else np.int64(0),
        "above_ceiling": np.int64(above_ceiling.sum()),
        "invalid": np.int64((~valid).sum()),
    }
    return {
        "raw_dbz": raw.copy(),
        "capped_dbz": capped.astype(np.float32),
        "normalized": normalized,
        "zero_event": zero_event,
        "detected": detected,
        "valid": valid,
        "counts": counts,
    }


def inverse_normalized_reflectivity(
    normalized: torch.Tensor, floor_dbz: float = -60.0, ceiling_dbz: float = 40.0
) -> torch.Tensor:
    """Map the capped normalized representation back to dBZ."""

    return floor_dbz + (ceiling_dbz - floor_dbz) * normalized


def unpack_mixture_parameters(
    raw_parameters: torch.Tensor,
    num_components: int,
    min_concentration: float = 1e-4,
) -> Dict[str, torch.Tensor]:
    """Convert unconstrained head outputs into distribution parameters."""

    expected = 1 + 3 * num_components
    if raw_parameters.shape[-1] != expected:
        raise ValueError(
            f"Expected {expected} parameters for K={num_components}, got "
            f"shape {tuple(raw_parameters.shape)}."
        )
    if min_concentration <= 0:
        raise ValueError("min_concentration must be positive.")

    raw = raw_parameters.float()
    zero_logit = raw[..., 0]
    weight_logits = raw[..., 1 : 1 + num_components]
    alpha_raw = raw[..., 1 + num_components : 1 + 2 * num_components]
    beta_raw = raw[..., 1 + 2 * num_components :]
    return {
        "zero_logit": zero_logit,
        "pi0": torch.sigmoid(zero_logit),
        "log_weights": F.log_softmax(weight_logits, dim=-1),
        "weights": F.softmax(weight_logits, dim=-1),
        "alpha": F.softplus(alpha_raw) + min_concentration,
        "beta": F.softplus(beta_raw) + min_concentration,
    }


def zero_inflated_beta_mixture_nll(
    raw_parameters: torch.Tensor,
    normalized_target: torch.Tensor,
    zero_event: torch.Tensor,
    valid: torch.Tensor,
    num_components: int,
    min_concentration: float = 1e-4,
    sample_weight: Optional[torch.Tensor] = None,
):
    """Compute a stable masked zero-inflated beta-mixture NLL in float32."""

    if raw_parameters.shape[:-1] != normalized_target.shape:
        raise ValueError(
            "Parameter prefix and target shapes must match. "
            f"Got {tuple(raw_parameters.shape)} and {tuple(normalized_target.shape)}."
        )
    if zero_event.shape != normalized_target.shape or valid.shape != normalized_target.shape:
        raise ValueError("zero_event, valid, and normalized_target shapes must match.")
    if sample_weight is not None and sample_weight.shape != normalized_target.shape:
        raise ValueError("sample_weight and normalized_target shapes must match.")

    valid_flat = valid.reshape(-1).bool()
    valid_count = valid_flat.sum().to(dtype=torch.float32)
    if not torch.any(valid_flat):
        return raw_parameters.float().sum() * 0.0, valid_count

    parameter_flat = raw_parameters.reshape(-1, raw_parameters.shape[-1])[valid_flat]
    target_flat = normalized_target.reshape(-1)[valid_flat].float()
    zero_flat = zero_event.reshape(-1)[valid_flat].bool()
    weights_flat = (
        sample_weight.reshape(-1)[valid_flat].float()
        if sample_weight is not None
        else torch.ones_like(target_flat)
    )

    with torch.autocast(device_type=raw_parameters.device.type, enabled=False):
        params = unpack_mixture_parameters(
            parameter_flat, num_components, min_concentration
        )
        nll = torch.empty_like(target_flat)
        nll[zero_flat] = -F.logsigmoid(params["zero_logit"][zero_flat])

        positive = ~zero_flat
        if torch.any(positive):
            y = target_flat[positive]
            if torch.any((y <= 0.0) | (y >= 1.0)):
                raise ValueError("Positive beta targets must be strictly inside (0, 1).")
            alpha = params["alpha"][positive]
            beta = params["beta"][positive]
            log_pdf = (
                (alpha - 1.0) * torch.log(y.unsqueeze(-1))
                + (beta - 1.0) * torch.log1p(-y.unsqueeze(-1))
                + torch.lgamma(alpha + beta)
                - torch.lgamma(alpha)
                - torch.lgamma(beta)
            )
            conditional_log_prob = torch.logsumexp(
                params["log_weights"][positive] + log_pdf, dim=-1
            )
            nll[positive] = (
                -F.logsigmoid(-params["zero_logit"][positive])
                - conditional_log_prob
            )

        weight_sum = weights_flat.sum()
        loss = (nll * weights_flat).sum() / weight_sum.clamp_min(1.0)
    # The returned normalizer supports correctly weighted epoch aggregation.
    # Callers can obtain the unweighted valid-bin count directly from ``valid``.
    return loss, weight_sum


def mixture_prediction_summaries(
    raw_parameters: torch.Tensor,
    num_components: int,
    floor_dbz: float = -60.0,
    ceiling_dbz: float = 40.0,
    min_concentration: float = 1e-4,
) -> Dict[str, torch.Tensor]:
    """Return detection and capped-dBZ mean summaries.

    The dBZ outputs are means under the configured capped linear transform of
    dBZ. They are not means of linear radar reflectivity factor Z.
    """

    params = unpack_mixture_parameters(
        raw_parameters, num_components, min_concentration
    )
    conditional_mean_y = (
        params["weights"] * params["alpha"] / (params["alpha"] + params["beta"])
    ).sum(dim=-1)
    detection_probability = 1.0 - params["pi0"]
    conditional_mean_dbz = inverse_normalized_reflectivity(
        conditional_mean_y, floor_dbz, ceiling_dbz
    )
    unconditional_mean_dbz = inverse_normalized_reflectivity(
        detection_probability * conditional_mean_y, floor_dbz, ceiling_dbz
    )
    return {
        **params,
        "detection_probability": detection_probability,
        "conditional_mean_y": conditional_mean_y,
        "conditional_mean_dbz": conditional_mean_dbz,
        "unconditional_mean_dbz": unconditional_mean_dbz,
    }
