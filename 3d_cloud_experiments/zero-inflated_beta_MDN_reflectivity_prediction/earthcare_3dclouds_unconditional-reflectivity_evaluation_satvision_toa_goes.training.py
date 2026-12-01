"""Evaluate and plot EarthCARE reflectivity predictions on the training split."""

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset
from tqdm.auto import tqdm


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pytorch_caney.configs.config import _C, _update_config_from_file
from pytorch_caney.datasets.abi_reflectivity_track_dataset import (
    AbiToaReflectivityTrackDataset,
    collate_sparse_reflectivity,
)
from pytorch_caney.pipelines.earthcare_reflectivity_pipeline import (
    EarthCAREReflectivityTask,
)
from pytorch_caney.plotting.three_d_cloud_track import (
    add_curtain_ticks,
    add_geographic_ticks,
    render_chip_for_plotting,
)
from pytorch_caney.three_d_cloud_track_utils import channel_numbers_to_indices
from pytorch_caney.transforms.abi_toa import AbiToaTransform


SCRIPT_DIR = Path(__file__).resolve().parent
MODEL_PATH = (
    SCRIPT_DIR
    / "3d_cloud_experiments"
    / "zero-inflated_beta_MDN_reflectivity_prediction"
    / "outputs"
    / "earthcare-reflectivity-fcn-zibm"
    / "earthcareReflectivity"
    / "checkpoints"
    / "last.ckpt"
)
CONFIG_PATH = (
    REPO_ROOT / "configs" / "LOCAL_3dcloudtask_fcn_baseline_reflectivity.kevin.yaml"
)
TRAINING_PATH = Path("/p/lustre5/smalley5/ecg_splits/training")
OUTPUT = SCRIPT_DIR / "earthcare_3dcloud_evaluation/training"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config-path", type=Path, default=CONFIG_PATH)
    parser.add_argument("--checkpoint-path", type=Path, default=MODEL_PATH)
    parser.add_argument("--training-path", type=Path, default=TRAINING_PATH)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda"],
        default="auto",
        help="Evaluation device. Auto uses CUDA when available.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
        help="Number of ABI chips per inference batch.",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=None,
        help="DataLoader workers. Defaults to DATA.NUM_WORKERS from the config.",
    )
    parser.add_argument(
        "--num-plot-samples",
        type=int,
        default=8,
        help="Number of representative reflectivity curtains written as PNGs.",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Optionally evaluate only the first N training samples.",
    )
    return parser.parse_args(argv)


def validate_args(args):
    for name in ("config_path", "checkpoint_path", "training_path"):
        if not getattr(args, name).exists():
            raise FileNotFoundError(
                f"{name.replace('_', ' ')} does not exist: {getattr(args, name)}"
            )
    if args.batch_size < 1:
        raise ValueError("--batch-size must be at least 1.")
    if args.num_workers is not None and args.num_workers < 0:
        raise ValueError("--num-workers cannot be negative.")
    if args.num_plot_samples < 0:
        raise ValueError("--num-plot-samples cannot be negative.")
    if args.max_samples is not None and args.max_samples < 1:
        raise ValueError("--max-samples must be at least 1.")


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device_arg == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")
    return torch.device(device_arg)


def load_config(config_path: Path, training_path: Path):
    config = _C.clone()
    _update_config_from_file(config, str(config_path))
    config.defrost()
    config.DATA.TEST_DATA_PATHS = [str(training_path)]
    config.DATA.TEST_MANIFEST = ""
    config.freeze()
    return config


def load_model(config, checkpoint_path: Path, device: torch.device):
    model = EarthCAREReflectivityTask.load_from_checkpoint(
        str(checkpoint_path),
        config=config,
        map_location="cpu",
        weights_only=False,
    )
    return model.to(device).eval()


def build_dataset(config, output_dir: Path):
    return AbiToaReflectivityTrackDataset(
        config,
        config.DATA.TEST_DATA_PATHS,
        transform=AbiToaTransform(config.DATA.IMG_SIZE),
        split="training",
        manifest=config.DATA.TEST_MANIFEST,
        audit_dir=output_dir,
    )


def move_tensor_batch(batch, device: torch.device):
    return {
        key: value.to(device, non_blocking=True) if torch.is_tensor(value) else value
        for key, value in batch.items()
    }


def aggregate_error_batch(prediction, target, valid, sample_weight, batch_index, size):
    if prediction.shape != target.shape or prediction.shape != valid.shape:
        raise ValueError(
            "Prediction, target, and valid mask must have matching shapes. "
            f"Got {tuple(prediction.shape)}, {tuple(target.shape)}, and "
            f"{tuple(valid.shape)}."
        )
    if sample_weight.shape != target.shape:
        raise ValueError("Sample weights must match the reflectivity target shape.")
    if batch_index.shape != target.shape[:1]:
        raise ValueError("batch_index must contain one index per profile.")

    valid = valid.bool()
    weight = torch.where(valid, sample_weight.float(), 0.0)
    error = torch.where(valid, prediction.float() - target.float(), 0.0)
    weighted_error = error * weight
    weighted_absolute_error = error.abs() * weight
    weighted_squared_error = error.square() * weight
    sample_groups = batch_index[:, None].expand_as(target)
    height_groups = torch.arange(target.shape[1], device=target.device)[
        None, :
    ].expand_as(target)

    results = {}
    for name, group_indices, group_size in (
        ("sample", sample_groups, size),
        ("height", height_groups, target.shape[1]),
    ):
        flat_indices = group_indices.reshape(-1)

        def sum_by_group(values):
            return (
                torch.bincount(
                    flat_indices,
                    weights=values.reshape(-1),
                    minlength=group_size,
                )
                .cpu()
                .numpy()
                .astype(np.float64)
            )

        results[name] = {
            "weight_sum": sum_by_group(weight),
            "error_sum": sum_by_group(weighted_error),
            "absolute_error_sum": sum_by_group(weighted_absolute_error),
            "squared_error_sum": sum_by_group(weighted_squared_error),
            "valid_count": sum_by_group(valid.float()).astype(np.int64),
        }
    return results


def divide_or_nan(numerator, denominator):
    numerator = np.asarray(numerator, dtype=np.float64)
    denominator = np.asarray(denominator, dtype=np.float64)
    return np.divide(
        numerator,
        denominator,
        out=np.full_like(numerator, np.nan, dtype=np.float64),
        where=denominator != 0,
    )


def add_derived_metrics(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    frame["mae_dbz"] = divide_or_nan(frame["absolute_error_sum"], frame["weight_sum"])
    frame["rmse_dbz"] = np.sqrt(
        divide_or_nan(frame["squared_error_sum"], frame["weight_sum"])
    )
    frame["bias_dbz"] = divide_or_nan(frame["error_sum"], frame["weight_sum"])
    return frame


def evaluate(model, loader, config, device: torch.device):
    num_bins = int(config.MODEL.OUTPUT_BINS)
    total_names = (
        "weight_sum",
        "error_sum",
        "absolute_error_sum",
        "squared_error_sum",
        "valid_count",
    )
    height_totals = {
        name: np.zeros(
            num_bins, dtype=np.int64 if name == "valid_count" else np.float64
        )
        for name in total_names
    }
    sample_records = []
    sample_offset = 0
    pooled_weight_sum = 0.0
    pooled_squared_error_sum = 0.0

    progress = tqdm(loader, desc="Evaluating", unit="batch", dynamic_ncols=True)
    with torch.inference_mode():
        for cpu_batch in progress:
            batch = move_tensor_batch(cpu_batch, device)
            prediction = model.predict_track(batch)["unconditional_mean_dbz"]
            if not torch.isfinite(prediction).all():
                raise ValueError("Non-finite predicted reflectivity encountered.")

            batch_size = len(cpu_batch["metadata"])
            batch_metrics = aggregate_error_batch(
                prediction,
                batch["capped_dbz"],
                batch["valid"],
                batch["sample_weight"],
                batch["batch_index"],
                batch_size,
            )
            for name, values in batch_metrics["height"].items():
                height_totals[name] += values

            sample_metrics = batch_metrics["sample"]
            pooled_weight_sum += sample_metrics["weight_sum"].sum()
            pooled_squared_error_sum += sample_metrics["squared_error_sum"].sum()
            for batch_position, metadata in enumerate(cpu_batch["metadata"]):
                record = {
                    "dataset_index": sample_offset + batch_position,
                    "sample_path": metadata["sample_path"],
                }
                for name, values in sample_metrics.items():
                    record[name] = values[batch_position]
                sample_records.append(record)
            sample_offset += batch_size

            rmse = np.sqrt(pooled_squared_error_sum / max(pooled_weight_sum, 1.0))
            progress.set_postfix(rmse_dbz=f"{rmse:.3f}")

    sample_metrics = add_derived_metrics(pd.DataFrame(sample_records))
    height_metrics = add_derived_metrics(
        pd.DataFrame({"height_bin": np.arange(num_bins), **height_totals})
    )
    summary_counts = {name: sample_metrics[name].sum() for name in total_names}
    summary_metrics = add_derived_metrics(pd.DataFrame([summary_counts]))
    summary_metrics.insert(0, "num_samples", len(sample_metrics))
    summary_metrics.insert(1, "prediction", "unconditional_mean_dbz")
    summary_metrics.insert(2, "floor_dbz", float(config.REFLECTIVITY.FLOOR_DBZ))
    summary_metrics.insert(3, "ceiling_dbz", float(config.REFLECTIVITY.CEILING_DBZ))
    return sample_metrics, height_metrics, summary_metrics


def select_plot_indices(sample_metrics: pd.DataFrame, num_samples: int):
    if num_samples == 0 or sample_metrics.empty:
        return []
    ranked = sample_metrics.dropna(subset=["rmse_dbz"]).sort_values("rmse_dbz")
    if ranked.empty:
        return []
    positions = np.linspace(
        0,
        len(ranked) - 1,
        num=min(num_samples, len(ranked)),
        dtype=int,
    )
    return ranked.iloc[np.unique(positions)]["dataset_index"].astype(int).tolist()


def load_plot_sample(dataset, index: int, config):
    sample = dataset[index]
    with np.load(sample["metadata"]["sample_path"], allow_pickle=True) as npz_array:
        raw_chip = np.array(npz_array["chip"], copy=True)
    selected_chip = raw_chip[
        ..., channel_numbers_to_indices(config.DATA.INPUT_CHANNELS)
    ].copy()
    solar_zenith_index = int(config.DATA.SOLAR_ZENITH_CHANNEL) - 1
    mean_sza = (
        np.float32(np.nanmean(raw_chip[..., solar_zenith_index]))
        if solar_zenith_index < raw_chip.shape[-1]
        else np.float32(np.nan)
    )
    return {
        **sample,
        "raw_chip": raw_chip,
        "selected_chip": selected_chip,
        "mean_sza": mean_sza,
    }


def build_reflectivity_prediction_figure(sample, prediction, config):
    rows = sample["rows"].cpu().numpy()
    cols = sample["cols"].cpu().numpy()
    heights = sample["heights"].cpu().numpy()
    valid = sample["valid"].cpu().numpy().astype(bool)
    observed = sample["capped_dbz"].cpu().numpy()
    prediction = np.asarray(prediction)
    if prediction.shape != observed.shape:
        raise ValueError(
            "Predicted and observed curtains must have matching shapes. "
            f"Got {prediction.shape} and {observed.shape}."
        )
    if rows.size == 0:
        raise ValueError(
            "Reflectivity plotting requires at least one in-bounds profile."
        )

    observed = np.ma.masked_where(~valid, observed).T
    predicted = np.ma.masked_where(~valid, prediction).T
    chip_display, chip_title = render_chip_for_plotting(
        sample["selected_chip"], config, sample["mean_sza"]
    )
    floor_dbz = float(config.REFLECTIVITY.FLOOR_DBZ)
    ceiling_dbz = float(config.REFLECTIVITY.CEILING_DBZ)

    figure, axes = plt.subplots(1, 3, figsize=(16, 8))
    spatial_axis, observed_axis, predicted_axis = axes
    if chip_display.ndim == 3:
        spatial_axis.imshow(chip_display)
    else:
        spatial_axis.imshow(chip_display, cmap="inferno")
    spatial_axis.scatter(cols, rows, c="cyan", s=8)
    spatial_axis.set_title(f"{chip_title} with EarthCARE track")
    add_geographic_ticks(spatial_axis, sample["raw_chip"])

    observed_axis.imshow(
        observed,
        aspect="auto",
        cmap="turbo",
        vmin=floor_dbz,
        vmax=ceiling_dbz,
    )
    observed_axis.set_title("Actual reflectivity")
    predicted_image = predicted_axis.imshow(
        predicted,
        aspect="auto",
        cmap="turbo",
        vmin=floor_dbz,
        vmax=ceiling_dbz,
    )
    predicted_axis.set_title("Predicted unconditional mean")
    colorbar = figure.colorbar(
        predicted_image,
        ax=[observed_axis, predicted_axis],
        fraction=0.046,
        pad=0.04,
    )
    colorbar.set_label("Radar reflectivity (dBZ)")

    reference_heights = heights[0]
    for axis in (observed_axis, predicted_axis):
        add_curtain_ticks(
            axis,
            sample["raw_chip"],
            rows,
            cols,
            reference_heights,
        )
    return figure


def save_reflectivity_prediction_png(path, sample, prediction, config, dpi=150):
    figure = build_reflectivity_prediction_figure(sample, prediction, config)
    figure.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(figure)


def write_prediction_pngs(
    model,
    dataset,
    sample_metrics: pd.DataFrame,
    config,
    device: torch.device,
    output_dir: Path,
    num_samples: int,
):
    indices = select_plot_indices(sample_metrics, num_samples)
    if not indices:
        return []

    output_dir.mkdir(parents=True, exist_ok=True)
    output_paths = []
    with torch.inference_mode():
        for index in tqdm(indices, desc="Plotting", unit="sample", leave=False):
            sample = load_plot_sample(dataset, index, config)
            batch = collate_sparse_reflectivity([sample])
            prediction = model.predict_track(move_tensor_batch(batch, device))[
                "unconditional_mean_dbz"
            ]
            sample_stem = Path(sample["metadata"]["sample_path"]).stem
            output_path = output_dir / f"{sample_stem}.png"
            save_reflectivity_prediction_png(
                output_path,
                sample,
                prediction.cpu().numpy(),
                config,
            )
            output_paths.append(output_path)
    return output_paths


def main(argv=None):
    args = parse_args(argv)
    validate_args(args)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    config = load_config(args.config_path, args.training_path)
    device = resolve_device(args.device)
    dataset = build_dataset(config, args.output_dir)
    evaluation_dataset = dataset
    if args.max_samples is not None:
        evaluation_dataset = Subset(dataset, range(min(args.max_samples, len(dataset))))
    if len(evaluation_dataset) == 0:
        raise ValueError(
            "No finite-input training samples are available for evaluation."
        )

    num_workers = (
        config.DATA.NUM_WORKERS if args.num_workers is None else args.num_workers
    )
    loader = DataLoader(
        evaluation_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=config.DATA.PIN_MEMORY and device.type == "cuda",
        collate_fn=collate_sparse_reflectivity,
    )

    print(f"Loading checkpoint: {args.checkpoint_path}")
    model = load_model(config, args.checkpoint_path, device)
    print(f"Evaluating {len(evaluation_dataset)} samples on {device}")
    sample_metrics, height_metrics, summary_metrics = evaluate(
        model, loader, config, device
    )

    sample_path = args.output_dir / "per_sample_metrics.csv"
    height_path = args.output_dir / "per_height_metrics.csv"
    summary_path = args.output_dir / "summary_metrics.csv"
    plot_dir = args.output_dir / "reflectivity_predictions"
    sample_metrics.to_csv(sample_path, index=False)
    height_metrics.to_csv(height_path, index=False)
    summary_metrics.to_csv(summary_path, index=False)
    plot_paths = write_prediction_pngs(
        model,
        dataset,
        sample_metrics,
        config,
        device,
        plot_dir,
        args.num_plot_samples,
    )

    columns = ["mae_dbz", "rmse_dbz", "bias_dbz"]
    print("\nPooled valid-track unconditional-mean metrics (dBZ):")
    print(summary_metrics[columns].iloc[0].to_string())
    print(f"\nPer-sample metrics: {sample_path}")
    print(f"Per-height metrics: {height_path}")
    print(f"Summary metrics: {summary_path}")
    if plot_paths:
        print(f"Prediction plots: {plot_dir} ({len(plot_paths)} PNG files)")


if __name__ == "__main__":
    main()
