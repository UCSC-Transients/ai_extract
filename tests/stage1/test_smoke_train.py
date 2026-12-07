import os

import pytest

from ai_extract.training.stage1_trainer import Stage1Config, Stage1Trainer


def test_one_epoch_smoke(synthetic_dataset):
    cfg = Stage1Config(
        root=str(synthetic_dataset),
        csv="input_params.csv",
        epochs=1,
        batch_size=1,
        max_samples=0,
        val_ratio=0.0,
        checkpoint="stage1_smoke.pt",
        plot_dir="stage1_smoke_plots",
        run_dir="stage1_smoke_runs",
        device="cpu",
    )
    result = Stage1Trainer(cfg).fit()
    assert os.path.isfile(result.checkpoint_path)
    assert result.best_mae < 50.0
