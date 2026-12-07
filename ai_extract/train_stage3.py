"""Train the canonical direct center/trace model."""
import argparse
from ai_extract.training.stage3_trainer import Stage3Config, Stage3Trainer

def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name, default in (("root", ""), ("device", "auto"), ("init-checkpoint", ""), ("checkpoint", "stage3_center_trace.pt")):
        p.add_argument("--"+name, default=default)
    for name, default in (("epochs",20),("batch-size",1),("seed",42),("max-samples",0)):
        p.add_argument("--"+name, type=int, default=default)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--val-ratio", type=float, default=.2)
    result = Stage3Trainer(Stage3Config(**vars(p.parse_args()))).fit()
    print(f"best validation geometry loss={result.best_score}; checkpoint={result.checkpoint_path}")

if __name__ == "__main__":
    main()
