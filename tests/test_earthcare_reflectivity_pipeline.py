import torch
from lightning.pytorch import Trainer

from pytorch_caney.configs.config import _C
from pytorch_caney.models import ModelFactory
from pytorch_caney.pipelines.earthcare_reflectivity_pipeline import (
    EarthCAREReflectivityTask,
)


def make_config(num_components=3):
    config = _C.clone()
    config.defrost()
    config.DATA.IMG_SIZE = 16
    config.MODEL.IN_CHANS = 2
    config.MODEL.ENCODER = "fcn"
    config.MODEL.DECODER = "denseprofiledecoder"
    config.MODEL.HEAD = "sparse_reflectivity_mixture_head"
    config.MODEL.OUTPUT_BINS = 4
    config.MODEL.MIXTURE_COMPONENTS = num_components
    config.MODEL.INFERENCE_CHUNK_SIZE = 7
    config.TRAIN.OPTIMIZER.NAME = "adamw"
    config.freeze()
    return config


def make_batch():
    return {
        "image": torch.randn((2, 2, 16, 16)),
        "rows": torch.tensor([0, 5, 15]),
        "cols": torch.tensor([1, 6, 14]),
        "batch_index": torch.tensor([0, 0, 1]),
        "normalized": torch.tensor(
            [[0.0, 0.25, 0.5, 0.75], [0.0, 0.2, 0.4, 0.6], [0.0, 0.1, 0.8, 0.9]]
        ),
        "zero_event": torch.tensor(
            [[True, False, False, False]] * 3
        ),
        "valid": torch.ones((3, 4), dtype=torch.bool),
        "sample_weight": torch.ones((3, 4)),
    }


def test_sparse_head_is_registered_and_supports_k1_k3():
    assert "sparse_reflectivity_mixture_head" in ModelFactory.heads
    for components, expected in ((1, 4), (3, 10)):
        model = EarthCAREReflectivityTask(make_config(components))
        output = model(
            make_batch()["image"],
            make_batch()["batch_index"],
            make_batch()["rows"],
            make_batch()["cols"],
        )
        assert output.shape == (3, 4, expected)


def test_pipeline_loss_backward_and_track_summaries_are_finite():
    model = EarthCAREReflectivityTask(make_config())
    batch = make_batch()
    raw = model(batch["image"], batch["batch_index"], batch["rows"], batch["cols"])
    from pytorch_caney.losses import zero_inflated_beta_mixture_nll

    loss, count = zero_inflated_beta_mixture_nll(
        raw,
        batch["normalized"],
        batch["zero_event"],
        batch["valid"],
        num_components=3,
    )
    loss.backward()
    prediction = model.predict_track(batch)

    assert count.item() == 12
    assert torch.isfinite(loss)
    assert all(
        torch.isfinite(value).all()
        for key, value in prediction.items()
        if key
        in {
            "pi0",
            "detection_probability",
            "conditional_mean_dbz",
            "unconditional_mean_dbz",
        }
    )


def test_full_image_inference_is_chunked_and_has_dense_summary_shapes():
    model = EarthCAREReflectivityTask(make_config(num_components=1))
    summaries = model.predict_full_image(torch.randn((1, 2, 16, 16)), chunk_size=5)
    assert summaries["pi0"].shape == (1, 4, 16, 16)
    assert summaries["detection_probability"].shape == (1, 4, 16, 16)
    assert torch.isfinite(summaries["unconditional_mean_dbz"]).all()


def test_checkpoint_contains_and_reloads_scientific_config(tmp_path):
    config = make_config(num_components=1)
    model = EarthCAREReflectivityTask(config)
    trainer = Trainer(
        accelerator="cpu",
        devices=1,
        logger=False,
        enable_checkpointing=False,
        enable_model_summary=False,
    )
    checkpoint = tmp_path / "model.ckpt"
    trainer.strategy.connect(model)
    trainer.save_checkpoint(checkpoint)

    reloaded = EarthCAREReflectivityTask.load_from_checkpoint(
        checkpoint, map_location="cpu", weights_only=False
    )
    assert reloaded.config.MODEL.MIXTURE_COMPONENTS == 1
    assert reloaded.config.REFLECTIVITY.FLOOR_DBZ == -60.0
