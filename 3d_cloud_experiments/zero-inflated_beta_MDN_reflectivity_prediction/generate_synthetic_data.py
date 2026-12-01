"""Generate small schema-realistic software-only EarthCARE NPZ fixtures."""

import argparse
from pathlib import Path

import numpy as np


def write_sample(path: Path, seed: int, date: str, track_length: int) -> None:
    rng = np.random.default_rng(seed)
    chip = rng.uniform(1.0, 20.0, size=(128, 128, 22)).astype(np.float32)
    rows = np.linspace(10, 117, track_length).round().astype(np.int32)
    cols = np.linspace(20, 107, track_length).round().astype(np.int32)
    heights = np.tile(
        np.arange(20000.0, -501.0, -100.0, dtype=np.float64),
        (track_length, 1),
    )
    reflectivity = rng.uniform(-45.0, 25.0, size=(track_length, 206))
    clear = rng.random(reflectivity.shape) < 0.75
    reflectivity[clear] = np.nan
    reflectivity[0, :7] = [np.nan, -70.0, -60.0, -35.0, 0.0, 20.0, 40.0]
    payload = {
        "cloud_radar_reflectivity_1km": reflectivity,
        "chip_row_idx": rows,
        "chip_col_idx": cols,
        "height": heights,
    }
    np.savez(
        path,
        chip=chip,
        data=np.array(payload, dtype=object),
        requested_scan_time=np.array(f"{date}T12:00:00"),
        goes_scan_start=np.array(f"{date}T12:00:20"),
        pairing_format_version=np.array(4, dtype=np.int16),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--samples-per-split", type=int, default=2)
    args = parser.parse_args()
    dates = {"train": "2025-09-01", "val": "2025-09-02", "test": "2025-09-03"}
    for split_index, (split, date) in enumerate(dates.items()):
        split_dir = args.output_dir / split
        split_dir.mkdir(parents=True, exist_ok=True)
        for sample_index in range(args.samples_per_split):
            write_sample(
                split_dir / f"synthetic_{split}_{sample_index:02d}.npz",
                seed=42 + split_index * 10 + sample_index,
                date=date,
                track_length=4 + sample_index,
            )
    print(f"Wrote software-only fixtures to {args.output_dir}")


if __name__ == "__main__":
    main()
