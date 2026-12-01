"""Lightning datamodule for sparse EarthCARE reflectivity tracks."""

from pathlib import Path

import lightning as L
from torch.utils.data import DataLoader

from pytorch_caney.datasets.abi_reflectivity_track_dataset import (
    AbiToaReflectivityTrackDataset,
    assert_disjoint_reflectivity_splits,
    collate_sparse_reflectivity,
)
from pytorch_caney.transforms.abi_toa import AbiToaTransform


class AbiToaReflectivityTrackDataModule(L.LightningDataModule):
    """Build independent train, validation, and test sparse datasets."""

    def __init__(self, config) -> None:
        super().__init__()
        self.config = config
        self.transform = AbiToaTransform(config.DATA.IMG_SIZE)
        self.batch_size = config.DATA.BATCH_SIZE
        self.num_workers = config.DATA.NUM_WORKERS
        self.pin_memory = config.DATA.PIN_MEMORY
        self.output_dir = Path(config.OUTPUT) / config.MODEL.NAME / config.TAG

    def setup(self, stage=None) -> None:
        requested = {
            "train": (
                self.config.DATA.DATA_PATHS,
                self.config.DATA.TRAIN_MANIFEST,
            ),
            "val": (
                self.config.DATA.VAL_DATA_PATHS,
                self.config.DATA.VAL_MANIFEST,
            ),
            "test": (
                self.config.DATA.TEST_DATA_PATHS,
                self.config.DATA.TEST_MANIFEST,
            ),
        }
        if stage in (None, "fit"):
            self.train_dataset = self._build_dataset("train", *requested["train"])
            self.val_dataset = self._build_dataset("val", *requested["val"])
        elif stage == "validate":
            self.val_dataset = self._build_dataset("val", *requested["val"])
        if stage in (None, "test", "predict"):
            self.test_dataset = self._build_dataset("test", *requested["test"])

        if self.config.DATA.CHECK_SPLIT_LEAKAGE:
            for name, (paths, manifest) in requested.items():
                attribute = f"{name}_dataset"
                if not hasattr(self, attribute):
                    setattr(self, attribute, self._build_dataset(name, paths, manifest))
            assert_disjoint_reflectivity_splits(
                {
                    name: getattr(self, f"{name}_dataset")
                    for name in requested
                }
            )

    def _build_dataset(self, split, paths, manifest):
        if not manifest and not any(paths):
            raise ValueError(
                f"Reflectivity {split} split requires a manifest or a non-empty path."
            )
        return AbiToaReflectivityTrackDataset(
            self.config,
            paths,
            transform=self.transform,
            split=split,
            manifest=manifest,
            audit_dir=self.output_dir,
        )

    def _loader(self, dataset, shuffle=False):
        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=shuffle,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            collate_fn=collate_sparse_reflectivity,
        )

    def train_dataloader(self):
        return self._loader(self.train_dataset, shuffle=True)

    def val_dataloader(self):
        return self._loader(self.val_dataset)

    def test_dataloader(self):
        return self._loader(self.test_dataset)

    def predict_dataloader(self):
        return self.test_dataloader()
