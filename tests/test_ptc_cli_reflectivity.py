import csv
import importlib.util
from pathlib import Path


SCRIPT_PATH = (
    Path(__file__).resolve().parents[1]
    / "3d_cloud_experiments"
    / "zero-inflated_beta_MDN_reflectivity_prediction"
    / "ptc_cli_reflectivity.py"
)
SPEC = importlib.util.spec_from_file_location("ptc_cli_reflectivity", SCRIPT_PATH)
cli = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(cli)


def test_cumulative_csv_logger_appends_to_existing_metrics(tmp_path):
    log_dir = tmp_path / "metrics"
    log_dir.mkdir()
    metrics_path = log_dir / "metrics.csv"
    metrics_path.write_text("epoch,step,train_nll\n0,10,0.5\n")
    logger = cli.CumulativeCSVLogger(
        save_dir=tmp_path,
        name="metrics",
        version="",
        flush_logs_every_n_steps=1,
    )

    logger.log_metrics({"epoch": 1, "train_nll": 0.4}, step=20)
    logger.finalize("success")

    with metrics_path.open(newline="") as file_obj:
        rows = list(csv.DictReader(file_obj))
    assert rows == [
        {"epoch": "0", "step": "10", "train_nll": "0.5"},
        {"epoch": "1", "step": "20", "train_nll": "0.4"},
    ]
