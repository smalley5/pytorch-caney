"""
ADD DOCSTRING
"""

from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt


def main():
    metrics_file = Path(
        "../3d_cloud_experiments/zero-inflated_beta_MDN_reflectivity_prediction/outputs/earthcare-reflectivity-fcn-zibm/earthcareReflectivity/metrics/metrics.csv"
    )

    metrics_df = pd.read_csv(metrics_file)

    train_df = metrics_df[
        [
            "epoch",
            "train_nll",
        ]
    ].dropna()
    val_df = metrics_df[
        [
            "epoch",
            "val_nll",
        ]
    ].dropna()

    fig, axs = plt.subplots(1, 1, figsize=(4, 4), layout="constrained")

    axs.plot(
        train_df["epoch"],
        train_df["train_nll"],
        color="red",
        label="Training",
    )
    axs.plot(val_df["epoch"], val_df["val_nll"], color="blue", label="Validation")

    axs.legend(loc="best")

    axs.set_ylabel("Non-Negative Log Loss")
    axs.set_xlabel("Epoch")

    plt.show()

    return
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
