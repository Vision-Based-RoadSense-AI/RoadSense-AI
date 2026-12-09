# training/train.py
"""
YOLOv11 Transfer Learning Training Script
==========================================
Usage:
    python training/train.py --data training/dataset.yaml --epochs 100
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
from ultralytics import YOLO
from config import (TRAIN_EPOCHS, TRAIN_BATCH, TRAIN_IMGSZ,
                    TRAIN_LR0, TRAIN_OPTIMIZER, TRAIN_WORKERS,
                    PRETRAINED_WEIGHTS, MODEL_PATH)

def parse_args():
    p = argparse.ArgumentParser(description="Train YOLOv11 on RoadSense dataset")
    p.add_argument("--data",    default="training/dataset.yaml")
    p.add_argument("--epochs",  type=int,   default=TRAIN_EPOCHS)
    p.add_argument("--batch",   type=int,   default=TRAIN_BATCH)
    p.add_argument("--imgsz",   type=int,   default=TRAIN_IMGSZ)
    p.add_argument("--lr0",     type=float, default=TRAIN_LR0)
    p.add_argument("--device",  default="0",  help="cuda device or 'cpu'")
    p.add_argument("--workers", type=int,   default=TRAIN_WORKERS)
    p.add_argument("--weights", default=PRETRAINED_WEIGHTS)
    p.add_argument("--project", default="runs/train")
    p.add_argument("--name",    default="roadsense")
    return p.parse_args()

def train(args):
    print(f"\n{'='*60}")
    print("  RoadSense AI — YOLOv11 Training")
    print(f"{'='*60}")
    print(f"  Weights  : {args.weights}")
    print(f"  Data     : {args.data}")
    print(f"  Epochs   : {args.epochs}")
    print(f"  Batch    : {args.batch}")
    print(f"  ImgSz    : {args.imgsz}")
    print(f"  Device   : {args.device}")
    print(f"{'='*60}\n")

    model = YOLO(args.weights)   # load pretrained YOLOv11

    results = model.train(
        data      = args.data,
        epochs    = args.epochs,
        batch     = args.batch,
        imgsz     = args.imgsz,
        lr0       = args.lr0,
        optimizer = TRAIN_OPTIMIZER,
        device    = args.device,
        workers   = args.workers,
        project   = args.project,
        name      = args.name,
        exist_ok  = True,
        patience  = 20,          # early stopping
        amp       = True,        # mixed precision
        plots     = True,        # auto-generate loss/metric curves
        save      = True,
        val       = True,
    )

    best = os.path.join(args.project, args.name, "weights", "best.pt")
    if os.path.exists(best):
        import shutil
        os.makedirs("models", exist_ok=True)
        shutil.copy(best, MODEL_PATH)
        print(f"\n✅ best.pt copied to {MODEL_PATH}")
    else:
        print(f"\n⚠️  best.pt not found at {best}")

    print("\nTraining complete.")
    return results

if __name__ == "__main__":
    train(parse_args())
