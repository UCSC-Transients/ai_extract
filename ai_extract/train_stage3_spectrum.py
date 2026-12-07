"""Compatibility entry point; the duplicated trainer is retired."""
from ai_extract.training.geometry_metrics import (label_geometry_loss, trace_curve_chi2, spine_residual_stats, stage3_checkpoint_score)
from ai_extract.train_stage3 import main
if __name__ == "__main__":
    main()
