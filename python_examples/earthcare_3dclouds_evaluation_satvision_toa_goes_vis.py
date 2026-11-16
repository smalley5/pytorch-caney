import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from tqdm.auto import tqdm


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from python_examples.ptc_cli_torch_lightning import LightningDenseTrackTask
from pytorch_caney.configs.config import _C, _update_config_from_file
from pytorch_caney.datasets.abi_3dcloud_track_dataset import (
    AbiToa3DCloudTrackDataset,
)
from pytorch_caney.plotting.three_d_cloud_track import save_track_prediction_png
from pytorch_caney.transforms.abi_toa import AbiToaTransform


SCRIPT_DIR = Path(__file__).resolve().parent
MODEL_PATH = (
    SCRIPT_DIR
    / "3dcloud-fcn-baseline"
    / "3dcloud_task_fcn_baseline_128_scaled_bt_minmax_LOCAL_TEST_KEVIN"
    / "checkpoints"
    / "last.ckpt"
)
CONFIG_PATH = REPO_ROOT / "configs" / "LOCAL_3dcloudtask_fcn_baseline_test.kevin.yaml"
TESTING_PATH = Path("/p/lustre5/smalley5/ecg_splits/testing")
OUTPUT = SCRIPT_DIR / "earthcare_3dcloud_evaluation"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate a Lightning dense EarthCARE cloud-track checkpoint on ABI "
            "chips using valid-track metrics."
        )
    )
    parser.add_argument("--config-path", type=Path, default=CONFIG_PATH)
    parser.add_argument("--checkpoint-path", type=Path, default=MODEL_PATH)
    parser.add_argument("--testing-path", type=Path, default=TESTING_PATH)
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
        help="Evaluation batch size. Eight limits memory used by dense logits.",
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
        help="Number of representative predictions written as individual PNGs.",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Optionally evaluate only the first N test samples.",
    )
    return parser.parse_args(argv)


def validate_args(args):
    for name in ("config_path", "checkpoint_path", "testing_path"):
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


def load_config(config_path: Path, testing_path: Path):
    config = _C.clone()
    _update_config_from_file(config, str(config_path))
    config.defrost()
    config.DATA.TEST_DATA_PATHS = [str(testing_path)]
    config.DATA.RETURN_METADATA = False
    config.freeze()
    return config


def load_model(config, checkpoint_path: Path, device: torch.device):
    # The Lightning checkpoint includes a YACS config, which requires opting out
    # of PyTorch's weights-only unpickler for checkpoints produced by this project.
    model = LightningDenseTrackTask.load_from_checkpoint(
        str(checkpoint_path),
        config=config,
        no_backward=True,
        map_location="cpu",
        weights_only=False,
    )
    return model.to(device).eval()


def build_test_dataset(config, output_dir: Path):
    transform = AbiToaTransform(config.DATA.IMG_SIZE)
    return AbiToa3DCloudTrackDataset(
        config,
        config.DATA.TEST_DATA_PATHS,
        transform=transform,
        split="test",
        audit_dir=output_dir,
    )


def _pos_weight_by_height(pos_weight, num_bins: int, device: torch.device):
    value = torch.as_tensor(pos_weight, dtype=torch.float32, device=device).flatten()
    if value.numel() == 1:
        return value.expand(num_bins)
    if value.numel() != num_bins:
        raise ValueError(
            "LOSS.POS_WEIGHT must be a scalar or have one value per output bin. "
            f"Got {value.numel()} values for {num_bins} bins."
        )
    return value


def aggregate_valid_batch(logits, labels, valid, threshold: float, pos_weight):
    if logits.shape != labels.shape or logits.shape != valid.shape:
        raise ValueError(
            "Dense logits, labels, and valid mask must have matching shapes. "
            f"Got {tuple(logits.shape)}, {tuple(labels.shape)}, and "
            f"{tuple(valid.shape)}."
        )

    batch_size, num_bins = logits.shape[:2]
    group_sizes = {"sample": batch_size, "height": num_bins}
    valid_indices = valid.bool().nonzero(as_tuple=True)
    batch_indices, height_indices = valid_indices[:2]
    valid_logits = logits[valid_indices].float()
    valid_targets = labels[valid_indices].float()
    target_positive = valid_targets >= 0.5
    pred_positive = torch.sigmoid(valid_logits) >= threshold
    pos_weight_values = _pos_weight_by_height(pos_weight, num_bins, logits.device)[
        height_indices
    ]
    loss_values = F.binary_cross_entropy_with_logits(
        valid_logits,
        valid_targets,
        reduction="none",
        pos_weight=pos_weight_values,
    )

    results = {}
    for name, group_indices in (
        ("sample", batch_indices),
        ("height", height_indices),
    ):
        size = group_sizes[name]

        def count(mask=None):
            indices = group_indices if mask is None else group_indices[mask]
            return torch.bincount(indices, minlength=size).cpu().numpy()

        valid_count = count()
        positive_count = count(target_positive)
        true_positive = count(pred_positive & target_positive)
        false_positive = count(pred_positive & ~target_positive)
        false_negative = count(~pred_positive & target_positive)
        true_negative = valid_count - true_positive - false_positive - false_negative
        loss_sum = (
            torch.bincount(
                group_indices,
                weights=loss_values,
                minlength=size,
            )
            .cpu()
            .numpy()
        )
        results[name] = {
            "loss_sum": loss_sum.astype(np.float64),
            "valid_count": valid_count.astype(np.int64),
            "positive_count": positive_count.astype(np.int64),
            "true_positive": true_positive.astype(np.int64),
            "false_positive": false_positive.astype(np.int64),
            "false_negative": false_negative.astype(np.int64),
            "true_negative": true_negative.astype(np.int64),
        }
    return results


def divide_or_zero(numerator, denominator):
    numerator = np.asarray(numerator, dtype=np.float64)
    denominator = np.asarray(denominator, dtype=np.float64)
    return np.divide(
        numerator,
        denominator,
        out=np.zeros_like(numerator, dtype=np.float64),
        where=denominator != 0,
    )


def add_derived_metrics(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    frame["negative_count"] = frame["valid_count"] - frame["positive_count"]
    frame["loss"] = divide_or_zero(frame["loss_sum"], frame["valid_count"])
    frame["iou"] = divide_or_zero(
        frame["true_positive"],
        frame["true_positive"] + frame["false_positive"] + frame["false_negative"],
    )
    frame["precision"] = divide_or_zero(
        frame["true_positive"], frame["true_positive"] + frame["false_positive"]
    )
    frame["recall"] = divide_or_zero(
        frame["true_positive"], frame["true_positive"] + frame["false_negative"]
    )
    frame["f1"] = divide_or_zero(
        2 * frame["true_positive"],
        2 * frame["true_positive"] + frame["false_positive"] + frame["false_negative"],
    )
    return frame


def evaluate(model, loader, dataset, config, device: torch.device):
    num_bins = config.MODEL.OUTPUT_BINS
    height_totals = {
        "loss_sum": np.zeros(num_bins, dtype=np.float64),
        "valid_count": np.zeros(num_bins, dtype=np.int64),
        "positive_count": np.zeros(num_bins, dtype=np.int64),
        "true_positive": np.zeros(num_bins, dtype=np.int64),
        "false_positive": np.zeros(num_bins, dtype=np.int64),
        "false_negative": np.zeros(num_bins, dtype=np.int64),
        "true_negative": np.zeros(num_bins, dtype=np.int64),
    }
    image_records = []
    sample_offset = 0

    progress = tqdm(loader, desc="Evaluating", unit="batch", dynamic_ncols=True)
    with torch.inference_mode():
        for inputs, labels, valid in progress:
            inputs = inputs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            valid = valid.to(device, non_blocking=True)
            logits = model(inputs)
            if logits.shape != labels.shape:
                raise ValueError(
                    "Model output does not match the dense test labels. "
                    f"Got logits {tuple(logits.shape)} and labels "
                    f"{tuple(labels.shape)}."
                )
            if not torch.isfinite(logits).all():
                raise ValueError("Non-finite logits encountered during evaluation.")

            batch_metrics = aggregate_valid_batch(
                logits,
                labels,
                valid,
                threshold=config.METRICS.THRESHOLD,
                pos_weight=config.LOSS.POS_WEIGHT,
            )
            for name, values in batch_metrics["height"].items():
                height_totals[name] += values

            sample_metrics = batch_metrics["sample"]
            for batch_index in range(inputs.shape[0]):
                dataset_index = sample_offset + batch_index
                record = {
                    "dataset_index": dataset_index,
                    "sample_path": str(dataset.image_list[dataset_index]),
                }
                for name, values in sample_metrics.items():
                    record[name] = values[batch_index]
                image_records.append(record)
            sample_offset += inputs.shape[0]

            valid_count = sum(record["valid_count"] for record in image_records)
            loss_sum = sum(record["loss_sum"] for record in image_records)
            progress.set_postfix(loss=f"{loss_sum / max(valid_count, 1):.6f}")

    image_metrics = add_derived_metrics(pd.DataFrame(image_records))
    height_metrics = add_derived_metrics(
        pd.DataFrame({"height_bin": np.arange(num_bins), **height_totals})
    )

    count_columns = [
        "loss_sum",
        "valid_count",
        "positive_count",
        "true_positive",
        "false_positive",
        "false_negative",
        "true_negative",
    ]
    summary_counts = image_metrics[count_columns].sum().to_dict()
    summary_metrics = add_derived_metrics(pd.DataFrame([summary_counts]))
    summary_metrics.insert(0, "num_samples", len(image_metrics))
    summary_metrics.insert(1, "threshold", config.METRICS.THRESHOLD)
    return image_metrics, height_metrics, summary_metrics


def select_plot_indices(image_metrics: pd.DataFrame, num_samples: int):
    if num_samples == 0 or image_metrics.empty:
        return []
    ranked = image_metrics.sort_values("iou")
    positions = np.linspace(
        0,
        len(ranked) - 1,
        num=min(num_samples, len(ranked)),
        dtype=int,
    )
    return ranked.iloc[np.unique(positions)]["dataset_index"].astype(int).tolist()


def write_prediction_pngs(
    model,
    dataset,
    image_metrics: pd.DataFrame,
    config,
    device: torch.device,
    output_dir: Path,
    num_samples: int,
):
    indices = select_plot_indices(image_metrics, num_samples)
    if not indices:
        return []

    output_dir.mkdir(parents=True, exist_ok=True)
    output_paths = []
    with torch.inference_mode():
        for index in tqdm(indices, desc="Plotting", unit="sample", leave=False):
            sample = dataset.load_track_sample(index)
            logits = model(sample["image"].unsqueeze(0).to(device)).squeeze(0)
            output_path = output_dir / f"{Path(sample['sample_path']).stem}.png"
            save_track_prediction_png(
                output_path,
                sample,
                logits.cpu().numpy(),
                config,
            )
            output_paths.append(output_path)
    return output_paths


def main(argv=None):
    args = parse_args(argv)
    validate_args(args)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    config = load_config(args.config_path, args.testing_path)
    device = resolve_device(args.device)
    dataset = build_test_dataset(config, args.output_dir)
    evaluation_dataset = dataset
    if args.max_samples is not None:
        evaluation_dataset = Subset(dataset, range(min(args.max_samples, len(dataset))))

    num_workers = (
        config.DATA.NUM_WORKERS if args.num_workers is None else args.num_workers
    )
    loader = DataLoader(
        evaluation_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=config.DATA.PIN_MEMORY and device.type == "cuda",
    )

    print(f"Loading checkpoint: {args.checkpoint_path}")
    model = load_model(config, args.checkpoint_path, device)
    print(f"Evaluating {len(evaluation_dataset)} samples on {device}")
    image_metrics, height_metrics, summary_metrics = evaluate(
        model, loader, dataset, config, device
    )

    image_path = args.output_dir / "per_image_metrics.csv"
    height_path = args.output_dir / "per_height_metrics.csv"
    summary_path = args.output_dir / "summary_metrics.csv"
    plot_dir = args.output_dir / "track_predictions"
    image_metrics.to_csv(image_path, index=False)
    height_metrics.to_csv(height_path, index=False)
    summary_metrics.to_csv(summary_path, index=False)
    plot_paths = write_prediction_pngs(
        model,
        dataset,
        image_metrics,
        config,
        device,
        plot_dir,
        args.num_plot_samples,
    )

    columns = ["loss", "iou", "precision", "recall", "f1"]
    print("\nPooled valid-track metrics:")
    print(summary_metrics[columns].iloc[0].to_string())
    print(f"\nPer-image metrics: {image_path}")
    print(f"Per-height metrics: {height_path}")
    print(f"Summary metrics: {summary_path}")
    if plot_paths:
        print(f"Prediction plots: {plot_dir} ({len(plot_paths)} PNG files)")


if __name__ == "__main__":
    main()
