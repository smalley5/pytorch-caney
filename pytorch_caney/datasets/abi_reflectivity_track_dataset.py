"""Sparse EarthCARE reflectivity tracks collocated with GOES ABI chips."""

import json
from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset

from pytorch_caney.losses.zero_inflated_beta_mixture import (
    transform_reflectivity_dbz,
)
from pytorch_caney.three_d_cloud_track_utils import (
    apply_track_pixel_offsets,
    channel_numbers_to_indices,
)


def _read_manifest(path: str) -> list[str]:
    manifest = Path(path).expanduser().resolve()
    if not manifest.is_file():
        raise FileNotFoundError(f"Split manifest does not exist: {manifest}")
    files = []
    for line in manifest.read_text().splitlines():
        entry = line.strip()
        if not entry or entry.startswith("#"):
            continue
        candidate = Path(entry).expanduser()
        if not candidate.is_absolute():
            candidate = manifest.parent / candidate
        files.append(str(candidate.resolve()))
    return files


def _collect_npz_files(data_paths: Sequence[str], manifest: str = "") -> list[str]:
    if manifest:
        files = _read_manifest(manifest)
    else:
        files = []
        for raw_path in data_paths:
            if not raw_path:
                continue
            path = Path(raw_path).expanduser()
            if path.is_file():
                files.append(str(path.resolve()))
            elif path.is_dir():
                files.extend(str(item.resolve()) for item in sorted(path.glob("*.npz")))
            else:
                raise FileNotFoundError(f"Reflectivity data path does not exist: {path}")
    if any(Path(path).suffix.lower() != ".npz" for path in files):
        raise ValueError("The sparse reflectivity dataset accepts only .npz files.")
    if len(files) != len(set(files)):
        raise ValueError("A reflectivity split contains duplicate resolved file paths.")
    return files


class AbiToaReflectivityTrackDataset(Dataset):
    """Return every in-bounds EarthCARE profile without spatial aggregation."""

    def __init__(
        self,
        config,
        data_paths: Sequence[str],
        transform=None,
        split: str = "train",
        manifest: str = "",
        audit_dir: Optional[Path] = None,
    ) -> None:
        self.config = config
        self.transform = transform
        self.split = split
        self.img_size = int(config.DATA.IMG_SIZE)
        self.output_bins = int(config.MODEL.OUTPUT_BINS)
        self.channel_numbers = list(config.DATA.INPUT_CHANNELS)
        self.channel_indices = channel_numbers_to_indices(self.channel_numbers)
        self.audit_dir = Path(audit_dir) if audit_dir is not None else None

        if config.REFLECTIVITY.DUPLICATE_POLICY != "preserve":
            raise ValueError(
                "The reflectivity experiment supports DUPLICATE_POLICY='preserve'; "
                "continuous dBZ profiles are not rasterized or majority-voted."
            )
        if config.REFLECTIVITY.DUPLICATE_WEIGHTING not in {"profile", "pixel"}:
            raise ValueError("DUPLICATE_WEIGHTING must be 'profile' or 'pixel'.")
        if len(self.channel_indices) != config.MODEL.IN_CHANS:
            raise ValueError(
                "MODEL.IN_CHANS must match DATA.INPUT_CHANNELS. "
                f"Got {config.MODEL.IN_CHANS} and {len(self.channel_indices)}."
            )

        candidates = _collect_npz_files(data_paths, manifest)
        self.num_candidate_files = len(candidates)
        self.all_records = []
        self.records = []
        self.skipped_nonfinite_files = []
        for path in candidates:
            record = self._inspect_file(path)
            self.all_records.append(record)
            if record["input_finite"]:
                self.records.append(record)
            else:
                self.skipped_nonfinite_files.append(record)
        self.image_list = [record["sample_path"] for record in self.records]
        self._write_input_audit()

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        path = self.records[index]["sample_path"]
        with np.load(path, allow_pickle=True) as npz_array:
            payload = npz_array["data"].item()
            raw_chip = np.array(npz_array["chip"], copy=True)
            provenance = self._read_provenance(npz_array, path)

        self._assert_chip(raw_chip, path)
        selected_chip = raw_chip[..., self.channel_indices].copy()
        image = self.transform(selected_chip.copy()) if self.transform else torch.from_numpy(
            np.ascontiguousarray(selected_chip.transpose(2, 0, 1))
        ).float()
        if not torch.is_tensor(image):
            image = torch.as_tensor(image)
        if not torch.isfinite(image).all():
            raise ValueError(f"AbiToaTransform produced non-finite values for {path}.")

        target_key = self.config.REFLECTIVITY.TARGET_KEY
        raw_dbz = np.asarray(payload[target_key])
        if raw_dbz.ndim != 2 or raw_dbz.shape[1] != self.output_bins:
            raise ValueError(
                f"{target_key} must have shape (track, {self.output_bins}), got "
                f"{raw_dbz.shape} for {path}."
            )
        track_length = raw_dbz.shape[0]
        rows_raw = np.asarray(payload[self.config.REFLECTIVITY.TRACK_ROW_KEY])
        cols_raw = np.asarray(payload[self.config.REFLECTIVITY.TRACK_COL_KEY])
        if rows_raw.shape != (track_length,) or cols_raw.shape != (track_length,):
            raise ValueError("Track row/column arrays must have one value per profile.")

        coordinate_finite = np.isfinite(rows_raw) & np.isfinite(cols_raw)
        rows = np.zeros(track_length, dtype=np.int64)
        cols = np.zeros(track_length, dtype=np.int64)
        rows[coordinate_finite] = np.rint(rows_raw[coordinate_finite]).astype(np.int64)
        cols[coordinate_finite] = np.rint(cols_raw[coordinate_finite]).astype(np.int64)
        rows, cols = apply_track_pixel_offsets(rows, cols, payload, self.config)
        in_bounds = (
            coordinate_finite
            & (rows >= 0)
            & (rows < self.img_size)
            & (cols >= 0)
            & (cols < self.img_size)
        )

        heights = np.asarray(
            payload[self.config.REFLECTIVITY.HEIGHT_KEY], dtype=np.float32
        )
        if heights.shape != raw_dbz.shape:
            raise ValueError(
                "Reflectivity height grid must match the target shape. "
                f"Got {heights.shape} and {raw_dbz.shape}."
            )
        self._validate_height_order(heights[in_bounds], path)

        quality_valid = self._quality_valid(payload, raw_dbz.shape)
        kept_quality_valid = (
            quality_valid[in_bounds]
            if quality_valid is not None
            else np.ones(raw_dbz[in_bounds].shape, dtype=bool)
        )
        height_valid = np.isfinite(heights[in_bounds])
        transformed = transform_reflectivity_dbz(
            raw_dbz[in_bounds],
            floor_dbz=self.config.REFLECTIVITY.FLOOR_DBZ,
            ceiling_dbz=self.config.REFLECTIVITY.CEILING_DBZ,
            epsilon=self.config.REFLECTIVITY.EPSILON,
            nan_to_floor=self.config.REFLECTIVITY.NAN_TO_FLOOR,
            fill_values=self.config.REFLECTIVITY.FILL_VALUES,
            quality_valid=kept_quality_valid & height_valid,
            reject_above_ceiling=self.config.REFLECTIVITY.REJECT_ABOVE_CEILING,
        )
        kept_heights = heights[in_bounds]

        kept_rows = rows[in_bounds]
        kept_cols = cols[in_bounds]
        sample_weight = self._build_sample_weight(
            kept_rows, kept_cols, transformed["valid"]
        )
        coordinate_pairs = np.stack((kept_rows, kept_cols), axis=1)
        duplicate_profiles = (
            len(coordinate_pairs) - len(np.unique(coordinate_pairs, axis=0))
            if len(coordinate_pairs)
            else 0
        )
        counts = {key: int(value) for key, value in transformed["counts"].items()}
        counts["valid"] = int(transformed["valid"].sum())
        counts["zero_event"] = int(transformed["zero_event"].sum())
        counts["detected"] = int(transformed["detected"].sum())
        counts["invalid"] = int(transformed["valid"].size - transformed["valid"].sum())
        counts["quality_invalid"] = int((~kept_quality_valid).sum())
        counts.update(
            {
                "raw_profiles": int(track_length),
                "in_bounds_profiles": int(in_bounds.sum()),
                "out_of_bounds_profiles": int((coordinate_finite & ~in_bounds).sum()),
                "invalid_coordinate_profiles": int((~coordinate_finite).sum()),
                "duplicate_profiles": int(duplicate_profiles),
                "invalid_height_bins": int((~np.isfinite(kept_heights)).sum()),
            }
        )

        return {
            "image": image.float(),
            "raw_dbz": torch.from_numpy(raw_dbz[in_bounds].astype(np.float32)),
            "capped_dbz": torch.from_numpy(transformed["capped_dbz"]),
            "normalized": torch.from_numpy(transformed["normalized"]),
            "zero_event": torch.from_numpy(transformed["zero_event"]),
            "valid": torch.from_numpy(transformed["valid"]),
            "sample_weight": torch.from_numpy(sample_weight),
            "rows": torch.from_numpy(kept_rows.astype(np.int64)),
            "cols": torch.from_numpy(kept_cols.astype(np.int64)),
            "heights": torch.from_numpy(kept_heights),
            "counts": counts,
            "metadata": provenance,
        }

    def _inspect_file(self, path: str) -> Dict[str, Any]:
        with np.load(path, allow_pickle=True) as npz_array:
            chip = np.asarray(npz_array["chip"])
            self._assert_chip(chip, path)
            selected = chip[..., self.channel_indices]
            finite = np.isfinite(selected)
            provenance = self._read_provenance(npz_array, path)
        return {
            **provenance,
            "input_finite": bool(finite.all()),
            "input_nonfinite_count": int((~finite).sum()),
        }

    def _read_provenance(self, npz_array, path: str) -> Dict[str, Any]:
        metadata = {
            "sample_path": str(Path(path).resolve()),
            "sample_id": Path(path).name,
        }
        group_key = self.config.DATA.SPLIT_GROUP_KEY
        metadata_keys = {
            "requested_scan_time",
            "goes_scan_start",
            "pairing_format_version",
            "stencil_sha256",
        }
        if self.config.DATA.CHECK_SPLIT_LEAKAGE and group_key:
            metadata_keys.add(group_key)
        for key in metadata_keys:
            if key in npz_array:
                metadata[key] = np.asarray(npz_array[key]).item()
        if (
            self.config.DATA.CHECK_SPLIT_LEAKAGE
            and group_key
            and group_key not in metadata
            and "data" in npz_array
        ):
            payload = npz_array["data"].item()
            if group_key in payload:
                value = np.asarray(payload[group_key])
                metadata[group_key] = value.item() if value.ndim == 0 else str(value[0])
        if self.config.DATA.CHECK_SPLIT_LEAKAGE and group_key and group_key not in metadata:
            raise ValueError(
                f"Configured split group key {group_key!r} is missing from {path}."
            )
        group = metadata.get(group_key, metadata["sample_id"])
        if self.config.DATA.SPLIT_GROUP_GRANULARITY == "date":
            group = str(group)[:10]
        metadata["split_group"] = str(group)
        return metadata

    def _assert_chip(self, chip: np.ndarray, path: str) -> None:
        if chip.ndim != 3 or chip.shape[:2] != (self.img_size, self.img_size):
            raise ValueError(
                f"Expected chip shape ({self.img_size}, {self.img_size}, channels), "
                f"got {chip.shape} for {path}."
            )
        if not self.channel_indices or max(self.channel_indices) >= chip.shape[-1]:
            raise ValueError(f"Configured ABI channels are unavailable in {path}.")

    def _quality_valid(self, payload: dict, shape: tuple) -> Optional[np.ndarray]:
        key = self.config.REFLECTIVITY.QUALITY_MASK_KEY
        if not key:
            return None
        source = np.asarray(payload[key])
        if source.shape != shape:
            raise ValueError(f"Quality mask {key} must match reflectivity shape.")
        if source.dtype == np.bool_:
            return source
        accepted = list(self.config.REFLECTIVITY.QUALITY_VALID_VALUES)
        if not accepted:
            raise ValueError(
                "Numeric quality masks require REFLECTIVITY.QUALITY_VALID_VALUES."
            )
        return np.isin(source, accepted)

    def _validate_height_order(self, heights: np.ndarray, path: str) -> None:
        if not self.config.REFLECTIVITY.EXPECT_DESCENDING_HEIGHTS or heights.size == 0:
            return
        differences = np.diff(heights, axis=1)
        finite = np.isfinite(differences)
        expected = -float(self.config.REFLECTIVITY.HEIGHT_SPACING_METERS)
        tolerance = float(self.config.REFLECTIVITY.HEIGHT_TOLERANCE_METERS)
        if np.any(finite & (np.abs(differences - expected) > tolerance)):
            raise ValueError(
                f"Height grid is not descending at the configured spacing in {path}."
            )

    def _build_sample_weight(
        self, rows: np.ndarray, cols: np.ndarray, valid: np.ndarray
    ) -> np.ndarray:
        weights = valid.astype(np.float32)
        if self.config.REFLECTIVITY.DUPLICATE_WEIGHTING == "profile" or len(rows) == 0:
            return weights
        for coordinate in set(zip(rows.tolist(), cols.tolist())):
            profile_mask = (rows == coordinate[0]) & (cols == coordinate[1])
            contributors = valid[profile_mask].sum(axis=0)
            coordinate_weights = weights[profile_mask]
            coordinate_weights[:, contributors > 0] /= contributors[contributors > 0]
            weights[profile_mask] = coordinate_weights
        return weights

    def _write_input_audit(self) -> None:
        if self.audit_dir is None:
            return
        self.audit_dir.mkdir(parents=True, exist_ok=True)
        audit = {
            "split": self.split,
            "candidate_files": self.num_candidate_files,
            "accepted_files": len(self.records),
            "skipped_nonfinite_files": self.skipped_nonfinite_files,
        }
        path = self.audit_dir / f"reflectivity_input_audit.{self.split}.json"
        path.write_text(json.dumps(audit, indent=2, default=str) + "\n")


def collate_sparse_reflectivity(samples: Iterable[Dict[str, Any]]) -> Dict[str, Any]:
    """Pack variable track lengths into one profile dimension."""

    samples = list(samples)
    if not samples:
        raise ValueError("Cannot collate an empty sample list.")
    lengths = [sample["rows"].numel() for sample in samples]
    profile_ptr = torch.tensor([0] + list(np.cumsum(lengths)), dtype=torch.long)
    total_profiles = int(profile_ptr[-1])
    output_bins = samples[0]["normalized"].shape[1]

    def concatenate(key, dtype):
        if total_profiles:
            return torch.cat([sample[key] for sample in samples], dim=0).to(dtype=dtype)
        tail = samples[0][key].shape[1:]
        return torch.empty((0, *tail), dtype=dtype)

    return {
        "image": torch.stack([sample["image"] for sample in samples]),
        "raw_dbz": concatenate("raw_dbz", torch.float32),
        "capped_dbz": concatenate("capped_dbz", torch.float32),
        "normalized": concatenate("normalized", torch.float32),
        "zero_event": concatenate("zero_event", torch.bool),
        "valid": concatenate("valid", torch.bool),
        "sample_weight": concatenate("sample_weight", torch.float32),
        "heights": concatenate("heights", torch.float32),
        "rows": concatenate("rows", torch.long),
        "cols": concatenate("cols", torch.long),
        "batch_index": torch.repeat_interleave(
            torch.arange(len(samples), dtype=torch.long), torch.tensor(lengths)
        ),
        "profile_ptr": profile_ptr,
        "counts": [sample["counts"] for sample in samples],
        "metadata": [sample["metadata"] for sample in samples],
        "output_bins": output_bins,
    }


def assert_disjoint_reflectivity_splits(datasets: Dict[str, AbiToaReflectivityTrackDataset]):
    """Reject file, sample-id, or observation-group overlap across splits."""

    names = list(datasets)
    for index, left_name in enumerate(names):
        left = datasets[left_name]
        left_paths = {record["sample_path"] for record in left.all_records}
        left_ids = {record["sample_id"] for record in left.all_records}
        left_groups = {record["split_group"] for record in left.all_records}
        for right_name in names[index + 1 :]:
            right = datasets[right_name]
            checks = {
                "resolved files": left_paths
                & {record["sample_path"] for record in right.all_records},
                "sample ids": left_ids
                & {record["sample_id"] for record in right.all_records},
                "split groups": left_groups
                & {record["split_group"] for record in right.all_records},
            }
            for label, overlap in checks.items():
                if overlap:
                    examples = sorted(overlap)[:3]
                    raise ValueError(
                        f"Reflectivity split leakage between {left_name} and "
                        f"{right_name}: overlapping {label} {examples}."
                    )
