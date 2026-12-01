"""CLI for the EarthCARE sparse reflectivity mixture experiment."""

import argparse
import csv
import hashlib
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch
from lightning.fabric.loggers.logger import rank_zero_experiment
from lightning.pytorch import Trainer
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger
from lightning.pytorch.loggers.csv_logs import ExperimentWriter


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pytorch_caney.configs.config import _C, _update_config_from_file
from pytorch_caney.datamodules.abi_reflectivity_track_datamodule import (
    AbiToaReflectivityTrackDataModule,
)
from pytorch_caney.pipelines.earthcare_reflectivity_pipeline import (
    EarthCAREReflectivityTask,
)


class CumulativeExperimentWriter(ExperimentWriter):
    def _check_log_dir_exists(self):
        pass

    def __init__(self, log_dir: str):
        super().__init__(log_dir)
        if self._fs.isfile(self.metrics_file_path):
            with self._fs.open(self.metrics_file_path, "r", newline="") as file_obj:
                self.metrics_keys = next(csv.reader(file_obj), [])


class CumulativeCSVLogger(CSVLogger):
    @property
    @rank_zero_experiment
    def experiment(self):
        if self._experiment is None:
            self._fs.makedirs(self.root_dir, exist_ok=True)
            self._experiment = CumulativeExperimentWriter(log_dir=self.log_dir)
        return self._experiment


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config-path", required=True)
    parser.add_argument(
        "--mode",
        choices=("inspect", "fit", "validate", "test", "infer"),
        default="inspect",
    )
    parser.add_argument("--checkpoint", default="")
    parser.add_argument("--train-data", action="append")
    parser.add_argument("--val-data", action="append")
    parser.add_argument("--test-data", action="append")
    parser.add_argument("--output-dir", default="")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--epochs", type=int)
    parser.add_argument(
        "--device", choices=("auto", "cpu", "gpu", "cuda"), default="auto"
    )
    parser.add_argument("--devices", type=int, default=1)
    parser.add_argument("--max-train-batches", type=int)
    parser.add_argument("--max-val-batches", type=int)
    parser.add_argument("--full-image", action="store_true")
    return parser.parse_args(argv)


def load_config(args):
    config = _C.clone()
    _update_config_from_file(config, args.config_path)
    config.defrost()
    if args.train_data:
        config.DATA.DATA_PATHS = args.train_data
    if args.val_data:
        config.DATA.VAL_DATA_PATHS = args.val_data
    if args.test_data:
        config.DATA.TEST_DATA_PATHS = args.test_data
    if args.batch_size is not None:
        config.DATA.BATCH_SIZE = args.batch_size
    if args.num_workers is not None:
        config.DATA.NUM_WORKERS = args.num_workers
    if args.epochs is not None:
        config.TRAIN.EPOCHS = args.epochs
    if args.checkpoint:
        config.MODEL.RESUME = args.checkpoint
    if args.output_dir:
        config.OUTPUT = args.output_dir
    config.freeze()
    validate_config(config)
    return config


def validate_config(config):
    expected = {
        "PIPELINE": "earthcare_reflectivity",
        "DATAMODULE": "abitoa_reflectivity_track",
    }
    for key, value in expected.items():
        if getattr(config, key) != value:
            raise ValueError(f"{key} must be {value!r} for this experiment.")
    if config.MODEL.HEAD != "sparse_reflectivity_mixture_head":
        raise ValueError(
            "Reflectivity training requires the sparse probabilistic head."
        )
    if config.MODEL.MIXTURE_COMPONENTS not in (1, 3):
        raise ValueError("This experiment supports K=1 or K=3.")
    if not config.DATA.SPARSE_SUPERVISION:
        raise ValueError("Reflectivity training requires DATA.SPARSE_SUPERVISION=True.")


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def accelerator(args, config):
    requested = args.device
    if requested in ("gpu", "cuda"):
        return "gpu"
    if requested == "cpu":
        return "cpu"
    return (
        "gpu"
        if config.TRAIN.ACCELERATOR == "gpu" and torch.cuda.is_available()
        else "cpu"
    )


def precision(config, selected_accelerator):
    if selected_accelerator != "gpu" or not config.AMP_ENABLE:
        return "32-true"
    configured = str(config.PRECISION).lower()
    if "bf16" in configured:
        return "bf16-mixed"
    if configured.startswith("16"):
        return "16-mixed"
    return "32-true"


def build_trainer(args, config, output_dir, checkpointing=True, log_name="metrics"):
    selected_accelerator = accelerator(args, config)
    callbacks = []
    if checkpointing:
        callbacks.append(
            ModelCheckpoint(
                dirpath=output_dir / "checkpoints",
                filename="epoch-{epoch:04d}",
                auto_insert_metric_name=False,
                save_last=True,
                save_top_k=-1,
                every_n_epochs=max(int(config.SAVE_FREQ), 1),
            )
        )
    logger_class = (
        CumulativeCSVLogger
        if checkpointing and config.MODEL.RESUME
        else CSVLogger
    )
    return Trainer(
        accelerator=selected_accelerator,
        devices=args.devices,
        strategy="auto" if selected_accelerator == "cpu" else config.TRAIN.STRATEGY,
        precision=precision(config, selected_accelerator),
        max_epochs=config.TRAIN.EPOCHS,
        limit_train_batches=args.max_train_batches or 1.0,
        limit_val_batches=args.max_val_batches or 1.0,
        num_sanity_val_steps=0,
        log_every_n_steps=max(int(config.PRINT_FREQ), 1),
        logger=logger_class(
            save_dir=output_dir,
            name=log_name,
            version="",
            flush_logs_every_n_steps=1,
        ),
        callbacks=callbacks,
        default_root_dir=output_dir,
        enable_checkpointing=checkpointing,
    )


def load_model(config, checkpoint):
    if checkpoint:
        model = EarthCAREReflectivityTask.load_from_checkpoint(
            checkpoint, map_location="cpu", weights_only=False
        )
        if model._scientific_signature(model.config) != model._scientific_signature(
            config
        ):
            raise ValueError(
                "CLI scientific configuration does not match the checkpoint."
            )
        return model
    return EarthCAREReflectivityTask(config)


def move_tensor_batch(batch, device):
    return {
        key: value.to(device) if torch.is_tensor(value) else value
        for key, value in batch.items()
    }


def save_inference(model, dataloader, output_dir, full_image=False):
    output_dir.mkdir(parents=True, exist_ok=True)
    device = model.device
    model.eval()
    with torch.inference_mode():
        for batch in dataloader:
            batch = move_tensor_batch(batch, device)
            prediction = model.predict_track(batch)
            full = model.predict_full_image(batch["image"]) if full_image else None
            profile_ptr = batch["profile_ptr"].cpu().tolist()
            for sample_index, metadata in enumerate(batch["metadata"]):
                start, end = profile_ptr[sample_index : sample_index + 2]
                payload = {
                    "pi0": prediction["pi0"][start:end].cpu().numpy(),
                    "detection_probability": prediction["detection_probability"][
                        start:end
                    ]
                    .cpu()
                    .numpy(),
                    "conditional_mean_dbz": prediction["conditional_mean_dbz"][
                        start:end
                    ]
                    .cpu()
                    .numpy(),
                    "unconditional_mean_dbz": prediction["unconditional_mean_dbz"][
                        start:end
                    ]
                    .cpu()
                    .numpy(),
                    "observed_raw_dbz": batch["raw_dbz"][start:end].cpu().numpy(),
                    "observed_valid": batch["valid"][start:end].cpu().numpy(),
                    "observed_zero_event": batch["zero_event"][start:end].cpu().numpy(),
                    "height": batch["heights"][start:end].cpu().numpy(),
                    "track_row": batch["rows"][start:end].cpu().numpy(),
                    "track_col": batch["cols"][start:end].cpu().numpy(),
                    "floor_dbz": np.float32(model.floor_dbz),
                    "ceiling_dbz": np.float32(model.ceiling_dbz),
                    "units": np.array("dBZ"),
                    "mean_definition": np.array(
                        "mean of capped dBZ transform; not mean linear radar Z"
                    ),
                }
                if full is not None:
                    for key, value in full.items():
                        payload[f"full_image_{key}"] = value[sample_index].cpu().numpy()
                identity = hashlib.sha256(
                    metadata["sample_path"].encode("utf-8")
                ).hexdigest()[:10]
                name = (
                    Path(metadata["sample_id"]).stem
                    + f".{identity}.reflectivity_predictions.npz"
                )
                np.savez(output_dir / name, **payload)


def main(argv=None):
    args = parse_args(argv)
    config = load_config(args)
    seed_all(config.SEED)
    output_dir = Path(config.OUTPUT) / config.MODEL.NAME / config.TAG
    output_dir.mkdir(parents=True, exist_ok=True)
    config_snapshot = output_dir / "resolved_config.yaml"
    if config_snapshot.exists() and config_snapshot.read_text() != config.dump():
        invocation = output_dir / f"resolved_config.{args.mode}.yaml"
        invocation.write_text(config.dump())
    else:
        config_snapshot.write_text(config.dump())
    datamodule = AbiToaReflectivityTrackDataModule(config)

    if args.mode == "inspect":
        datamodule.setup("fit")
        batch = next(iter(datamodule.train_dataloader()))
        print("image", tuple(batch["image"].shape))
        print("profiles", tuple(batch["normalized"].shape))
        print("valid_bins", int(batch["valid"].sum()))
        print("profile_ptr", batch["profile_ptr"].tolist())
        return

    if args.mode == "fit":
        model = EarthCAREReflectivityTask(config)
        trainer = build_trainer(args, config, output_dir)
        trainer.fit(
            model,
            datamodule=datamodule,
            ckpt_path=config.MODEL.RESUME or None,
            weights_only=False,
        )
        return

    checkpoint = config.MODEL.RESUME
    if not checkpoint:
        raise ValueError(f"--checkpoint is required for mode={args.mode}.")
    model = load_model(config, checkpoint)
    if args.mode == "validate":
        trainer = build_trainer(
            args, config, output_dir, checkpointing=False, log_name="validation_metrics"
        )
        trainer.validate(model, datamodule=datamodule)
    elif args.mode == "test":
        trainer = build_trainer(
            args, config, output_dir, checkpointing=False, log_name="test_metrics"
        )
        trainer.test(model, datamodule=datamodule)
    else:
        datamodule.setup("predict")
        model.to(torch.device("cuda" if accelerator(args, config) == "gpu" else "cpu"))
        save_inference(
            model,
            datamodule.predict_dataloader(),
            output_dir / "inference",
            full_image=args.full_image or config.REFLECTIVITY.SAVE_FULL_IMAGE,
        )


if __name__ == "__main__":
    main()
