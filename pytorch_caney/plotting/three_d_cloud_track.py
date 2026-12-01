import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

from pytorch_caney.three_d_cloud_track_utils import extract_curtain_from_dense
from pytorch_caney.transforms.abi_radiance_conversion import ConvertABIToReflectanceBT


RAW_LATITUDE_CHANNEL_INDEX = 16
RAW_LONGITUDE_CHANNEL_INDEX = 17


def create_true_color(chip, rgb_indices):
    red = np.clip(chip[..., rgb_indices[0]] / 100.0, 0, 1)
    green_veggie = np.clip(chip[..., rgb_indices[1]] / 100.0, 0, 1)
    blue = np.clip(chip[..., rgb_indices[2]] / 100.0, 0, 1)

    gamma = 2.2
    red_gamma = np.power(red, 1 / gamma)
    green_gamma = np.power(green_veggie, 1 / gamma)
    blue_gamma = np.power(blue, 1 / gamma)
    green_true = np.clip(
        (0.45 * red_gamma) + (0.1 * green_gamma) + (0.45 * blue_gamma), 0, 1
    )
    return np.stack([red_gamma, green_true, blue_gamma], axis=-1)


def normalize_ir(channel):
    channel = np.asarray(channel)
    finite = np.isfinite(channel)
    if not finite.any():
        return np.zeros(channel.shape, dtype=np.float32)
    channel_min = channel[finite].min()
    channel_max = channel[finite].max()
    if channel_max == channel_min:
        normalized = np.zeros_like(channel, dtype=np.float32)
        normalized[finite] = 1.0
        return normalized
    normalized = np.zeros_like(channel, dtype=np.float32)
    normalized[finite] = (channel[finite] - channel_min) / (channel_max - channel_min)
    return normalized


def render_chip_for_plotting(selected_chip, config, mean_sza):
    chip = ConvertABIToReflectanceBT()(selected_chip.copy())
    channel_lookup = {
        channel_number: index
        for index, channel_number in enumerate(config.DATA.INPUT_CHANNELS)
    }
    rgb_indices = [
        channel_lookup[channel] for channel in config.PLOTTING.TRUE_COLOR_CHANNELS
    ]
    if mean_sza < config.PLOTTING.DAY_NIGHT_SZA_THRESHOLD:
        return create_true_color(chip, rgb_indices), "True color"

    night_index = channel_lookup[config.PLOTTING.NIGHT_IR_CHANNEL]
    return normalize_ir(
        chip[..., night_index]
    ), f"ABI ch {config.PLOTTING.NIGHT_IR_CHANNEL}"


def format_geographic_coordinate(value, positive_direction, negative_direction):
    if not np.isfinite(value):
        return ""
    if np.isclose(value, 0.0):
        return f"0.0\N{DEGREE SIGN}"
    direction = positive_direction if value > 0 else negative_direction
    return f"{abs(value):.1f}\N{DEGREE SIGN}{direction}"


def add_geographic_ticks(axis, raw_chip, num_ticks=5):
    raw_chip = np.asarray(raw_chip)
    if raw_chip.ndim != 3 or raw_chip.shape[-1] <= RAW_LONGITUDE_CHANNEL_INDEX:
        raise ValueError(
            "Expected raw_chip with latitude and longitude in channels 17 and 18. "
            f"Got shape {raw_chip.shape}."
        )

    latitude = raw_chip[..., RAW_LATITUDE_CHANNEL_INDEX]
    longitude = raw_chip[..., RAW_LONGITUDE_CHANNEL_INDEX]
    height, width = latitude.shape
    x_positions = np.rint(np.linspace(0, width - 1, num=min(num_ticks, width))).astype(
        int
    )
    y_positions = np.rint(
        np.linspace(0, height - 1, num=min(num_ticks, height))
    ).astype(int)
    center_row = height // 2
    center_col = width // 2

    axis.set_xticks(x_positions)
    axis.set_xticklabels(
        [
            format_geographic_coordinate(longitude[center_row, col], "E", "W")
            for col in x_positions
        ]
    )
    axis.set_yticks(y_positions)
    axis.set_yticklabels(
        [
            format_geographic_coordinate(latitude[row, center_col], "N", "S")
            for row in y_positions
        ]
    )
    axis.set_xlabel("Longitude")
    axis.set_ylabel("Latitude")


def add_curtain_ticks(axis, raw_chip, track_rows, track_cols, heights, num_ticks=5):
    raw_chip = np.asarray(raw_chip)
    track_rows = np.asarray(track_rows)
    track_cols = np.asarray(track_cols)
    heights = np.asarray(heights)
    if raw_chip.ndim != 3 or raw_chip.shape[-1] <= RAW_LATITUDE_CHANNEL_INDEX:
        raise ValueError(
            "Expected raw_chip with latitude in channel 17. "
            f"Got shape {raw_chip.shape}."
        )
    if track_rows.shape != track_cols.shape:
        raise ValueError(
            "Track row and column arrays must have matching shapes. "
            f"Got {track_rows.shape} and {track_cols.shape}."
        )
    if track_rows.ndim != 1 or track_rows.size == 0:
        raise ValueError("Curtain plotting requires at least one track coordinate.")
    if heights.ndim != 1 or heights.size == 0:
        raise ValueError("Curtain plotting requires a one-dimensional height grid.")

    x_positions = np.rint(
        np.linspace(0, track_rows.size - 1, num=min(num_ticks, track_rows.size))
    ).astype(int)
    y_positions = np.rint(
        np.linspace(0, heights.size - 1, num=min(num_ticks, heights.size))
    ).astype(int)
    along_track_latitude = raw_chip[
        track_rows[x_positions],
        track_cols[x_positions],
        RAW_LATITUDE_CHANNEL_INDEX,
    ]

    axis.set_xticks(x_positions)
    axis.set_xticklabels(
        [
            format_geographic_coordinate(latitude, "N", "S")
            for latitude in along_track_latitude
        ]
    )
    axis.set_yticks(y_positions)
    axis.set_yticklabels([f"{heights[index] / 1000.0:.1f}" for index in y_positions])
    axis.set_xlabel("Along-track latitude")
    axis.set_ylabel("Height (km)")


def build_track_prediction_figure(sample, prediction, config):
    rows = sample["track_rows"]
    cols = sample["track_cols"]
    curtain_truth = sample["curtain"].T
    curtain_valid = sample["curtain_valid"].T
    curtain_pred = extract_curtain_from_dense(prediction, rows, cols)
    curtain_pred = 1.0 / (1.0 + np.exp(-np.asarray(curtain_pred)))

    # curtain_pred[curtain_pred <= 0.5] = 0
    # curtain_pred[curtain_pred > 0.5] = 1

    # predicted_binary = logits.clone()
    # print(torch.unique(predicted_binary))
    # exit()
    # predicted_binary[logits <= 0.5] = 0
    # predicted_binary[logits > 0.5] = 1

    curtain_diff = np.where(curtain_valid, curtain_pred - curtain_truth, np.nan)
    chip_display, chip_title = render_chip_for_plotting(
        sample["selected_chip"],
        config,
        sample["mean_sza"],
    )

    fig, axes = plt.subplots(1, 3, figsize=(16, 4))
    ax_chip, ax_truth, ax_pred = axes.flatten()

    if chip_display.ndim == 3:
        ax_chip.imshow(chip_display)
    else:
        ax_chip.imshow(chip_display, cmap="inferno")
    ax_chip.scatter(cols, rows, c="cyan", s=8)
    ax_chip.set_title(f"{chip_title} with EarthCARE track")
    add_geographic_ticks(ax_chip, sample["raw_chip"])

    ax_truth.imshow(curtain_truth, aspect="auto", cmap="viridis", vmin=0, vmax=1)
    ax_truth.set_title("EarthCARE curtain Cloud Mask")

    pred_image = ax_pred.imshow(
        curtain_pred, aspect="auto", cmap="viridis", vmin=0, vmax=1
    )
    ax_pred.set_title("Predicted curtain Cloud Probability")

    fig.colorbar(pred_image, ax=ax_pred, fraction=0.046, pad=0.04, label="P(Cloud)")

    # diff_image = ax_diff.imshow(
    #    curtain_diff,
    #    aspect="auto",
    #    cmap="coolwarm",
    #    vmin=-1,
    #    vmax=1,
    # )
    # ax_diff.set_title("Prediction - truth")
    # fig.colorbar(diff_image, ax=ax_diff, fraction=0.046, pad=0.04)

    for axis in (ax_truth, ax_pred):
        add_curtain_ticks(
            axis,
            sample["raw_chip"],
            rows,
            cols,
            sample["heights"],
        )

    # fig.tight_layout()
    return fig


def save_track_prediction_png(path, sample, prediction, config, dpi=150):
    fig = build_track_prediction_figure(sample, prediction, config)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_track_predictions(path, samples, predictions, config):
    pdf_plot_obj = PdfPages(path)

    for sample, prediction in zip(samples, predictions):
        fig = build_track_prediction_figure(sample, prediction, config)
        pdf_plot_obj.savefig(fig)
        plt.close(fig)

    pdf_plot_obj.close()
