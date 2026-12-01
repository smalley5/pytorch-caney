"""
ADD DOCSTRING
"""

from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt


def main():
    metrics_file = Path(
        "../3dcloud-fcn-baseline/3dcloud_task_fcn_baseline_128_scaled_bt_minmax_LOCAL_TEST_KEVIN/metrics/metrics.csv"
    )

    metrics_df = pd.read_csv(metrics_file)
    # print(metrics_df)
    # return

    train_df = metrics_df[
        [
            "epoch",
            "train_f1",
            "train_iou",
            "train_loss",
            "train_precision",
            "train_recall",
        ]
    ].dropna()
    val_df = metrics_df[
        [
            "epoch",
            "val_f1",
            "val_iou",
            "val_loss",
            "val_precision",
            "val_recall",
        ]
    ].dropna()

    fig, axs = plt.subplots(2, 3, figsize=(10, 8), layout="constrained")

    axs = axs.flatten()

    axs[0].plot(
        train_df["epoch"],
        train_df["train_loss"],
        color="red",
        label="Training",
    )
    axs[1].plot(train_df["epoch"], train_df["train_f1"], color="red")
    axs[2].plot(train_df["epoch"], train_df["train_iou"], color="red")
    axs[3].plot(train_df["epoch"], train_df["train_precision"], color="red")
    axs[4].plot(train_df["epoch"], train_df["train_recall"], color="red")

    axs[0].plot(val_df["epoch"], val_df["val_loss"], color="blue", label="Validation")
    axs[1].plot(val_df["epoch"], val_df["val_f1"], color="blue")
    axs[2].plot(val_df["epoch"], val_df["val_iou"], color="blue")
    axs[3].plot(val_df["epoch"], val_df["val_precision"], color="blue")
    axs[4].plot(val_df["epoch"], val_df["val_recall"], color="blue")

    axs[0].legend(loc="best")

    axs[0].set_ylabel("Loss")
    axs[1].set_ylabel("F1 Score")
    axs[2].set_ylabel("IOU")
    axs[3].set_ylabel("Precision")
    axs[4].set_ylabel("Recall")

    axs[0].set_xlabel("Epoch")
    axs[1].set_xlabel("Epoch")
    axs[2].set_xlabel("Epoch")
    axs[3].set_xlabel("Epoch")
    axs[4].set_xlabel("Epoch")

    fig.savefig(
        "metric_figs/training_and_validation_metrics.png", dpi=300, bbox_inches="tight"
    )

    plt.show()


if __name__ == "__main__":
    main()
