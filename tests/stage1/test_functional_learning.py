import pytest

from ai_extract.training.stage1_trainer import CenterSupervisedDataset, Stage1Config, Stage1Trainer


@pytest.mark.slow
def test_overfit_micro(tmp_path_factory):
    """Learning must reduce training loss; checkpoint selection uses held-out learned error."""
    import os

    from ai_extract.batch_generate_spectra import run_batch

    root = tmp_path_factory.mktemp("overfit")
    run_batch(n=10, output_dir=str(root), seed=123)
    cfg = Stage1Config(
        root=str(root),
        epochs=5,
        batch_size=2,
        val_ratio=0.2,
        max_samples=10,
        checkpoint="overfit.pt",
        device="cpu",
    )
    result = Stage1Trainer(cfg).fit()
    assert result.history[-1]["train_center_loss"] < result.history[0]["train_center_loss"]
    assert result.best_mae == min(r["p90_max_err"] for r in result.history)


def test_load_generated_dataset(synthetic_dataset):
    ds = CenterSupervisedDataset(str(synthetic_dataset / "input_params.csv"), str(synthetic_dataset))
    assert len(ds) == 6
