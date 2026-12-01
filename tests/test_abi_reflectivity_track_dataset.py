from pathlib import Path

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from pytorch_caney.configs.config import _C
from pytorch_caney.datasets.abi_reflectivity_track_dataset import (
    AbiToaReflectivityTrackDataset,
    assert_disjoint_reflectivity_splits,
    collate_sparse_reflectivity,
)
from pytorch_caney.datamodules.abi_reflectivity_track_datamodule import (
    AbiToaReflectivityTrackDataModule,
)


def make_config(img_size=8, output_bins=7):
    config = _C.clone()
    config.defrost()
    config.DATA.IMG_SIZE = img_size
    config.DATA.INPUT_CHANNELS = [2, 3, 1, 5, 6, 7, 4, 9, 10, 11, 12, 14, 15, 16]
    config.DATA.SPLIT_GROUP_KEY = "requested_scan_time"
    config.DATA.SPLIT_GROUP_GRANULARITY = "date"
    config.MODEL.IN_CHANS = 14
    config.MODEL.OUTPUT_BINS = output_bins
    config.REFLECTIVITY.HEIGHT_SPACING_METERS = 100.0
    config.freeze()
    return config


def write_sample(
    path: Path, reflectivity, rows, cols, date="2025-09-01", heights=None, **metadata
):
    chip = np.zeros((8, 8, 22), dtype=np.float32)
    for channel in range(22):
        chip[..., channel] = channel + 1
    if heights is None:
        heights = np.tile(
            np.arange(reflectivity.shape[1], dtype=np.float32) * -100.0 + 20000.0,
            (reflectivity.shape[0], 1),
        )
    payload = {
        "cloud_radar_reflectivity_1km": np.asarray(reflectivity, dtype=np.float64),
        "chip_row_idx": np.asarray(rows),
        "chip_col_idx": np.asarray(cols),
        "height": heights,
    }
    np.savez(
        path,
        chip=chip,
        data=np.array(payload, dtype=object),
        requested_scan_time=np.array(f"{date}T00:00:00"),
        **{key: np.array(value) for key, value in metadata.items()},
    )


def test_sparse_dataset_preserves_coordinates_duplicates_and_raw_targets(tmp_path):
    raw = np.array(
        [
            [np.nan, -70, -60, -35, 0, 20, 40],
            [-60, -50, -40, -30, -20, -10, 0],
            [0, 0, 0, 0, 0, 0, 0],
            [1, 2, 3, 4, 5, 6, 7],
        ]
    )
    write_sample(tmp_path / "sample.npz", raw, [1, 1, -1, 7], [2, 2, 2, 7])
    dataset = AbiToaReflectivityTrackDataset(
        make_config(), [str(tmp_path)], transform=None
    )
    sample = dataset[0]

    assert sample["image"].shape == (14, 8, 8)
    assert sample["image"][:, 0, 0].tolist() == [2, 3, 1, 5, 6, 7, 4, 9, 10, 11, 12, 14, 15, 16]
    assert sample["raw_dbz"].shape == (3, 7)
    assert torch.isnan(sample["raw_dbz"][0, 0])
    assert sample["rows"].tolist() == [1, 1, 7]
    assert sample["cols"].tolist() == [2, 2, 7]
    assert sample["counts"]["duplicate_profiles"] == 1
    assert sample["counts"]["out_of_bounds_profiles"] == 1
    assert sample["zero_event"][0, :3].tolist() == [True, True, True]
    assert not sample["zero_event"][0, 4]
    assert sample["valid"].all()


def test_pixel_duplicate_weighting_preserves_profiles_but_balances_bins(tmp_path):
    raw = np.array([[-60, 0], [-60, 10], [-60, 20]], dtype=float)
    write_sample(tmp_path / "sample.npz", raw, [2, 2, 3], [4, 4, 5])
    config = make_config(output_bins=2)
    config.defrost()
    config.REFLECTIVITY.DUPLICATE_WEIGHTING = "pixel"
    config.freeze()
    sample = AbiToaReflectivityTrackDataset(config, [str(tmp_path)])[0]
    np.testing.assert_allclose(
        sample["sample_weight"].numpy(), [[0.5, 0.5], [0.5, 0.5], [1.0, 1.0]]
    )


def test_custom_collation_packs_variable_tracks(tmp_path):
    write_sample(tmp_path / "a.npz", np.zeros((2, 3)), [0, 1], [0, 1], "2025-09-01")
    write_sample(tmp_path / "b.npz", np.zeros((3, 3)), [2, 3, 4], [2, 3, 4], "2025-09-01")
    dataset = AbiToaReflectivityTrackDataset(make_config(output_bins=3), [str(tmp_path)])
    batch = next(
        iter(DataLoader(dataset, batch_size=2, collate_fn=collate_sparse_reflectivity))
    )
    assert batch["image"].shape == (2, 14, 8, 8)
    assert batch["normalized"].shape == (5, 3)
    assert batch["profile_ptr"].tolist() == [0, 2, 5]
    assert batch["batch_index"].tolist() == [0, 0, 1, 1, 1]


def test_out_of_bounds_profiles_do_not_become_floor_supervision(tmp_path):
    write_sample(tmp_path / "sample.npz", np.full((1, 3), np.nan), [-1], [0])
    sample = AbiToaReflectivityTrackDataset(
        make_config(output_bins=3), [str(tmp_path)]
    )[0]
    assert sample["valid"].shape == (0, 3)
    assert sample["counts"]["valid"] == 0


def test_split_leakage_check_uses_observation_date(tmp_path):
    train_dir = tmp_path / "train"
    val_dir = tmp_path / "val"
    train_dir.mkdir()
    val_dir.mkdir()
    write_sample(train_dir / "train.npz", np.zeros((1, 2)), [0], [0], "2025-09-01")
    write_sample(val_dir / "val.npz", np.zeros((1, 2)), [1], [1], "2025-09-01")
    config = make_config(output_bins=2)
    train = AbiToaReflectivityTrackDataset(config, [str(train_dir)])
    val = AbiToaReflectivityTrackDataset(config, [str(val_dir)])
    with pytest.raises(ValueError, match="split groups"):
        assert_disjoint_reflectivity_splits({"train": train, "val": val})


def test_dataset_rejects_values_above_ceiling(tmp_path):
    write_sample(tmp_path / "sample.npz", np.array([[40.1, 0.0]]), [0], [0])
    dataset = AbiToaReflectivityTrackDataset(make_config(output_bins=2), [str(tmp_path)])
    with pytest.raises(ValueError, match="above the configured ceiling"):
        dataset[0]


def test_invalid_height_masks_before_ceiling_rejection(tmp_path):
    heights = np.array([[np.nan, 19900.0]], dtype=np.float32)
    write_sample(
        tmp_path / "sample.npz",
        np.array([[100.0, 0.0]]),
        [0],
        [0],
        heights=heights,
    )
    sample = AbiToaReflectivityTrackDataset(
        make_config(output_bins=2), [str(tmp_path)]
    )[0]
    assert sample["valid"].tolist() == [[False, True]]


def test_custom_orbit_split_group_reads_arbitrary_npz_metadata(tmp_path):
    write_sample(
        tmp_path / "sample.npz",
        np.zeros((1, 2)),
        [0],
        [0],
        orbit_id="orbit-123",
    )
    config = make_config(output_bins=2)
    config.defrost()
    config.DATA.SPLIT_GROUP_KEY = "orbit_id"
    config.DATA.SPLIT_GROUP_GRANULARITY = "exact"
    config.freeze()
    dataset = AbiToaReflectivityTrackDataset(config, [str(tmp_path)])
    assert dataset.records[0]["split_group"] == "orbit-123"


def test_datamodule_uses_three_disjoint_splits(tmp_path):
    paths = {}
    for index, split in enumerate(("train", "val", "test"), start=1):
        split_dir = tmp_path / split
        split_dir.mkdir()
        write_sample(
            split_dir / f"{split}.npz",
            np.zeros((index, 2)),
            np.arange(index),
            np.arange(index),
            f"2025-09-0{index}",
        )
        paths[split] = str(split_dir)
    config = make_config(output_bins=2)
    config.defrost()
    config.DATA.DATA_PATHS = [paths["train"]]
    config.DATA.VAL_DATA_PATHS = [paths["val"]]
    config.DATA.TEST_DATA_PATHS = [paths["test"]]
    config.DATA.BATCH_SIZE = 2
    config.DATA.NUM_WORKERS = 0
    config.OUTPUT = str(tmp_path / "output")
    config.freeze()

    datamodule = AbiToaReflectivityTrackDataModule(config)
    datamodule.transform = None
    datamodule.setup("fit")

    assert len(datamodule.train_dataset) == 1
    assert len(datamodule.val_dataset) == 1
    assert len(datamodule.test_dataset) == 1
    assert next(iter(datamodule.train_dataloader()))["profile_ptr"].tolist() == [0, 1]
