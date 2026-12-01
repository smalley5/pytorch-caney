"""Lightning task for sparse EarthCARE reflectivity likelihood training."""

from typing import Dict

import lightning.pytorch as pl
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchmetrics.classification import BinaryF1Score, BinaryPrecision, BinaryRecall

from pytorch_caney.losses.zero_inflated_beta_mixture import (
    mixture_prediction_summaries,
    zero_inflated_beta_mixture_nll,
)
from pytorch_caney.models import ModelFactory
from pytorch_caney.optimizers.build import build_optimizer


class EarthCAREReflectivityTask(pl.LightningModule):
    """Predict independent ZI-beta mixtures conditional on shared image features."""

    def __init__(self, config=None, config_schema="yacs-v1"):
        super().__init__()
        if config is None:
            raise ValueError("A config or checkpoint-embedded config is required.")
        self.save_hyperparameters(
            {"config": config.clone(), "config_schema": "yacs-v1"}
        )
        self.config = config
        self.output_bins = int(config.MODEL.OUTPUT_BINS)
        self.num_components = int(config.MODEL.MIXTURE_COMPONENTS)
        self.min_concentration = float(config.REFLECTIVITY.MIN_CONCENTRATION)
        self.floor_dbz = float(config.REFLECTIVITY.FLOOR_DBZ)
        self.ceiling_dbz = float(config.REFLECTIVITY.CEILING_DBZ)
        self.inference_chunk_size = int(config.MODEL.INFERENCE_CHUNK_SIZE)

        factory = ModelFactory()
        encoder = factory.get_component(
            "encoder", config.MODEL.ENCODER, config=config
        )
        decoder = factory.get_component(
            "decoder",
            config.MODEL.DECODER,
            num_features=encoder.num_features,
            output_size=(config.DATA.IMG_SIZE, config.DATA.IMG_SIZE),
        )
        head = factory.get_component(
            "head",
            config.MODEL.HEAD,
            decoder_channels=decoder.output_channels,
            output_bins=self.output_bins,
            num_components=self.num_components,
            head_dropout=config.MODEL.HEAD_DROPOUT,
        )
        self.model = nn.ModuleDict(
            {"encoder": encoder, "decoder": decoder, "head": head}
        )
        self.detection_metrics = nn.ModuleDict()
        for stage in ("train", "val", "test"):
            self.detection_metrics[f"{stage}_precision"] = BinaryPrecision()
            self.detection_metrics[f"{stage}_recall"] = BinaryRecall()
            self.detection_metrics[f"{stage}_f1"] = BinaryF1Score()

    @staticmethod
    def _scientific_signature(config):
        return {
            "img_size": config.DATA.IMG_SIZE,
            "input_channels": list(config.DATA.INPUT_CHANNELS),
            "encoder": config.MODEL.ENCODER,
            "decoder": config.MODEL.DECODER,
            "head": config.MODEL.HEAD,
            "output_bins": config.MODEL.OUTPUT_BINS,
            "mixture_components": config.MODEL.MIXTURE_COMPONENTS,
            "reflectivity": config.REFLECTIVITY.dump(),
        }

    def on_load_checkpoint(self, checkpoint):
        saved = checkpoint.get("hyper_parameters", {}).get("config")
        if saved is None:
            raise ValueError("Reflectivity checkpoint is missing its scientific config.")
        if self._scientific_signature(saved) != self._scientific_signature(self.config):
            raise ValueError(
                "Checkpoint scientific configuration does not match the current "
                "reflectivity model configuration."
            )

    @property
    def encoder(self):
        return self.model["encoder"]

    @property
    def decoder(self):
        return self.model["decoder"]

    @property
    def head(self):
        return self.model["head"]

    def decode_features(self, images: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(images))

    def forward(
        self,
        images: torch.Tensor,
        batch_index: torch.Tensor,
        rows: torch.Tensor,
        cols: torch.Tensor,
    ) -> torch.Tensor:
        features = self.decode_features(images)
        gathered = features[batch_index.long(), :, rows.long(), cols.long()]
        return self.head(gathered)

    def predict_track(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        raw_parameters = self(
            batch["image"], batch["batch_index"], batch["rows"], batch["cols"]
        )
        summaries = mixture_prediction_summaries(
            raw_parameters,
            self.num_components,
            self.floor_dbz,
            self.ceiling_dbz,
            self.min_concentration,
        )
        return {"raw_parameters": raw_parameters, **summaries}

    def predict_full_image(
        self, images: torch.Tensor, chunk_size: int = 0
    ) -> Dict[str, torch.Tensor]:
        """Compute memory-bounded full-image distribution summaries."""

        features = self.decode_features(images)
        batch_size, channels, height, width = features.shape
        flat = features.permute(0, 2, 3, 1).reshape(-1, channels)
        chunk_size = chunk_size or self.inference_chunk_size
        if chunk_size < 1:
            raise ValueError("chunk_size must be positive.")
        output = {
            "pi0": [],
            "detection_probability": [],
            "conditional_mean_y": [],
            "conditional_mean_dbz": [],
            "unconditional_mean_dbz": [],
        }
        for start in range(0, flat.shape[0], chunk_size):
            raw = self.head(flat[start : start + chunk_size])
            summaries = mixture_prediction_summaries(
                raw,
                self.num_components,
                self.floor_dbz,
                self.ceiling_dbz,
                self.min_concentration,
            )
            for key in output:
                output[key].append(summaries[key])
        for key, chunks in output.items():
            values = torch.cat(chunks, dim=0)
            output[key] = values.reshape(
                batch_size, height, width, self.output_bins
            ).permute(0, 3, 1, 2)
        return output

    def _shared_step(self, batch: Dict[str, torch.Tensor], stage: str):
        raw_parameters = self(
            batch["image"], batch["batch_index"], batch["rows"], batch["cols"]
        )
        loss, loss_weight = zero_inflated_beta_mixture_nll(
            raw_parameters,
            batch["normalized"],
            batch["zero_event"],
            batch["valid"],
            self.num_components,
            self.min_concentration,
            sample_weight=batch["sample_weight"],
        )
        valid_count = batch["valid"].sum().to(torch.float32)
        if loss_weight.item() > 0:
            epoch_weight = max(int(round(loss_weight.detach().item())), 1)
            self.log(
                f"{stage}_nll",
                loss,
                on_step=False,
                on_epoch=True,
                prog_bar=True,
                sync_dist=True,
                batch_size=epoch_weight,
            )
        self.log(
            f"{stage}_valid_bins",
            valid_count,
            on_step=False,
            on_epoch=True,
            reduce_fx="sum",
            sync_dist=True,
            batch_size=1,
        )

        valid = batch["valid"].bool()
        if torch.any(valid):
            summaries = mixture_prediction_summaries(
                raw_parameters.detach(),
                self.num_components,
                self.floor_dbz,
                self.ceiling_dbz,
                self.min_concentration,
            )
            detection_target = (~batch["zero_event"][valid]).float()
            detection_probability = summaries["detection_probability"][valid]
            metric_weight = batch["sample_weight"][valid].float()
            metric_weight_sum = metric_weight.sum().clamp_min(1.0)
            metric_epoch_weight = max(
                int(round(metric_weight_sum.detach().item())), 1
            )
            detection_bce = (
                F.binary_cross_entropy(
                    detection_probability, detection_target, reduction="none"
                )
                * metric_weight
            ).sum() / metric_weight_sum
            detection_brier = (
                (detection_probability - detection_target) ** 2 * metric_weight
            ).sum() / metric_weight_sum
            detection_accuracy = (
                ((detection_probability >= 0.5) == detection_target.bool()).float()
                * metric_weight
            ).sum() / metric_weight_sum
            zero_rate = (
                batch["zero_event"][valid].float() * metric_weight
            ).sum() / metric_weight_sum
            for name, value in {
                "detection_bce": detection_bce,
                "detection_brier": detection_brier,
                "detection_accuracy": detection_accuracy,
                "zero_event_rate": zero_rate,
            }.items():
                self.log(
                    f"{stage}_{name}",
                    value,
                    on_step=False,
                    on_epoch=True,
                    sync_dist=True,
                    batch_size=metric_epoch_weight,
                )
            if self.config.REFLECTIVITY.DUPLICATE_WEIGHTING == "profile":
                for name in ("precision", "recall", "f1"):
                    metric = self.detection_metrics[f"{stage}_{name}"]
                    metric.update(detection_probability, detection_target.long())
                    self.log(
                        f"{stage}_detection_{name}",
                        metric,
                        on_step=False,
                        on_epoch=True,
                        sync_dist=True,
                        batch_size=max(int(valid_count.detach().item()), 1),
                    )
        return loss

    def training_step(self, batch, batch_idx):
        return self._shared_step(batch, "train")

    def validation_step(self, batch, batch_idx):
        return self._shared_step(batch, "val")

    def test_step(self, batch, batch_idx):
        return self._shared_step(batch, "test")

    def predict_step(self, batch, batch_idx, dataloader_idx=0):
        return self.predict_track(batch)

    def configure_optimizers(self):
        return build_optimizer(self.config, self.model, is_pretrain=True)
