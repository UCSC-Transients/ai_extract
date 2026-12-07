"""Canonical Stage 3: direct center/trace supervision with shared preprocessing."""
from __future__ import annotations
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path
import json
import numpy as np
import torch
from torch.utils.data import DataLoader
from ai_extract.models.stage3_spectrum_model import Stage3SpectrumViT
from ai_extract.models.checkpoint_bridge import load_stage3_init
from ai_extract.training.checkpoints import save_checkpoint, load_checkpoint
from ai_extract.training.provenance import dataset_splits
from ai_extract.training.paths import artificial_data_root, stage_checkpoint, stage_run_dir
from ai_extract.training.geometry_metrics import label_geometry_loss
from ai_extract.training.stage1_trainer import CenterSupervisedDataset, collate_extraction_batch, prepare_inputs, pick_device

@dataclass
class Stage3Config:
    root: str = ""
    epochs: int = 20
    batch_size: int = 1
    val_ratio: float = .2
    lr: float = 2e-4
    seed: int = 42
    device: str = "auto"
    max_samples: int = 0
    init_checkpoint: str = ""
    checkpoint: str = "stage3_center_trace.pt"

@dataclass
class Stage3RunResult:
    best_score: float
    history: list
    checkpoint_path: str
    run_dir: str

class Stage3Trainer:
    def __init__(self, cfg: Stage3Config):
        if cfg.epochs < 1 or cfg.batch_size < 1:
            raise ValueError("epochs and batch_size must be positive")
        self.cfg = cfg
        self.data_root = Path(cfg.root) if cfg.root else artificial_data_root()
        self.device = pick_device(cfg.device)
        self.run_dir = stage_run_dir(3, datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f"))
        self.run_dir.mkdir(parents=True)
        (self.run_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2))

    def fit(self):
        cfg = self.cfg
        torch.manual_seed(cfg.seed)
        ds = CenterSupervisedDataset(str(self.data_root / "input_params.csv"), str(self.data_root),
                                     labels_csv=str(self.data_root / "spectra/labels.csv"))
        if cfg.max_samples:
            ds.valid_indices = ds.valid_indices[:cfg.max_samples]
        train, val, _ = dataset_splits(ds, self.data_root, seed=cfg.seed, val_ratio=cfg.val_ratio)
        loaders = [DataLoader(sub, batch_size=cfg.batch_size, shuffle=i==0,
                              collate_fn=collate_extraction_batch) for i, sub in enumerate((train,val))]
        model = Stage3SpectrumViT().to(self.device)
        if cfg.init_checkpoint:
            load_stage3_init(model, cfg.init_checkpoint, self.device)
        # Train only the image-to-center/trace path; unrelated heads have no supervision.
        for name, parameter in model.named_parameters():
            if any(token in name for token in ("width_head", "bsample", "ap_low_head", "ap_high_head")):
                parameter.requires_grad = False
        optimizer = torch.optim.Adam((p for p in model.parameters() if p.requires_grad), lr=cfg.lr)
        huber = torch.nn.SmoothL1Loss()
        best = float("inf")
        history = []
        checkpoint = stage_checkpoint(3, cfg.checkpoint)
        for epoch in range(cfg.epochs):
            row = {"epoch": epoch+1}
            for name, loader in zip(("train", "validation"), loaders):
                training = name == "train"
                model.train(training)
                values = []
                with torch.set_grad_enabled(training):
                    for blue, red, target in loader:
                        if not target.has_trace.all():
                            raise ValueError("Stage 3 requires trace labels for every sample")
                        out = model(prepare_inputs(blue, red, False).to(self.device))
                        cb, cr, tb, tr = out[:4]
                        loss = label_geometry_loss(cb=cb, cr=cr, tb=tb, tr=tr,
                            center_t=target.center_y.to(self.device), trace_bt=target.trace_blue.to(self.device),
                            trace_rt=target.trace_red.to(self.device), huber=huber, w_center=1., w_trace=1.,
                            freeze_centers=False, freeze_trace=False)
                        if not torch.isfinite(loss):
                            raise ValueError("Nonfinite geometry loss")
                        if training:
                            optimizer.zero_grad()
                            loss.backward()
                            optimizer.step()
                        values.append(float(loss.detach()))
                row[name+"_loss"] = float(np.mean(values))
            history.append(row)
            if row["validation_loss"] < best:
                best = row["validation_loss"]
                save_checkpoint(model, checkpoint, root=self.data_root, config=cfg, mode="geometry-only")
            (self.run_dir / "history.json").write_text(json.dumps(history, indent=2))
            print(row, flush=True)
        load_checkpoint(model, checkpoint, self.device, root=self.data_root)
        return Stage3RunResult(best, history, str(checkpoint), str(self.run_dir))
